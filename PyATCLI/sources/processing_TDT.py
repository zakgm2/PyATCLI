"""
sources/processing_TDT.py
-------------------------
Signal processing pipeline for TDT (Tucker-Davis Technologies) fibre photometry data.

Handles loading, bleaching correction, denoising, and event marker extraction. The choices in it — the window the motion-correction regression is fitted over,
what the dF/F is divided by, the low-pass filter — are options of the pipeline (pipeline.py), declared below next to the code that obeys them; their defaults are what
this module did before they were options, bit for bit.
Depends on the `tdt` Python SDK for reading tank files: an optional extra (`pip install "PyATCLI[tdt]"`), imported when a recording is first read.
"""

import os

import warnings

import numpy as np
from scipy.optimize import curve_fit
from scipy.signal import butter, filtfilt, sosfiltfilt

from .. import _optional, pipeline
from ..models import double_exponential_model as double_exponential
from ..models import single_exponential_model as single_exponential
from ..numeric import as_float64
from ..progress import Plan
from ..splice import replay_splices


def _tdt():
    """The `tdt` package, imported the first time a recording is read (an optional extra: pip install "PyATCLI[tdt]")."""
    return _optional.require("tdt")


def _linear_model():
    """sklearn.linear_model, imported the first time a Huber or RANSAC fit is asked for (it belongs to the same extra: pip install "PyATCLI[tdt]")."""
    return _optional.require("tdt", "sklearn.linear_model")

REGRESSION_METHODS = ("ransac", "huber", "ols")

# The low-pass filter every dF/F ends with (compute_dff, and denoise_signal's defaults). Named so the
# provenance record (provenance.pipeline_parameters) reports what ran rather than a copy of it.
DENOISE_CUTOFF_HZ = 5
DENOISE_ORDER = 2

F0_METHODS = ("double_exponential", "single_exponential", "linear", "fitted_isosbestic", "running_mean", "running_median", "running_percentile", "section_mean")
MIN_FIT_SAMPLES = 100                    # a baseline or a regression is not fitted to fewer samples than this


def _check_fit_window(values):
    start, end = values["motion.fit_start_s"], values["motion.fit_end_s"]
    if start is not None and end is not None and not start < end:
        raise ValueError(f"motion.fit_start_s ({start:g}) must be before motion.fit_end_s ({end:g})")
    first, last = values["motion.exclude_start_s"], values["motion.exclude_end_s"]
    if (first is None) != (last is None):
        raise ValueError("motion.exclude_start_s and motion.exclude_end_s are given together, or not at all")
    if first is not None and not first < last:
        raise ValueError(f"motion.exclude_start_s ({first:g}) must be before motion.exclude_end_s ({last:g})")


pipeline.register_step("motion", "Motion correction", 10, [
    pipeline.Option("motion", "fit_start_s", "seconds_or_none", None, "Fit from", "Fit the regression of the 415 stream onto the 465 stream only on the samples "
                    "from this time (seconds on the recording's time axis); the fitted line is still applied to every sample. None: from the start.", minimum=0.0, unit="s"),
    pipeline.Option("motion", "fit_end_s", "seconds_or_none", None, "Fit until", "Fit the regression only on the samples up to this time. None: to the end.",
                    minimum=0.0, unit="s"),
    pipeline.Option("motion", "exclude_start_s", "seconds_or_none", None, "Leave out from", "Leave the samples from this time to 'Leave out until' out of the "
                    "regression (an artifact, a stretch of movement); the fitted line is still applied to them.", minimum=0.0, unit="s"),
    pipeline.Option("motion", "exclude_end_s", "seconds_or_none", None, "Leave out until", "The end of the stretch left out of the regression.", minimum=0.0, unit="s"),
], check=_check_fit_window, sources=("TDT",))

def _check_f0_section(values):
    first, last = values["dff.f0_start_s"], values["dff.f0_end_s"]
    if first is not None and last is not None and not first < last:
        raise ValueError(f"dff.f0_start_s ({first:g}) must be before dff.f0_end_s ({last:g})")


pipeline.register_step("dff", "dF/F baseline (F0)", 20, [
    pipeline.Option("dff", "f0_method", "choice", "double_exponential", "Baseline F0", "What the motion-corrected signal is divided by to make dF/F: a double or a "
                    "single exponential or a straight line fitted to the 465 stream (photobleaching), the 415 stream as fitted to the 465 (dF/F = (465 - fitted 415) / "
                    "fitted 415, as GuPPy does), a running mean (a moving average over the whole recording), median or percentile of the 465 stream, or the mean of one section of "
                    "the 465 stream (section_mean: a single flat F0, which does not follow photobleaching).", choices=F0_METHODS),
    pipeline.Option("dff", "f0_window_s", "float", 60.0, "Running window", "The width of the window a running mean, median or percentile is taken over.", minimum=1.0, unit="s"),
    pipeline.Option("dff", "f0_percentile", "float", 10.0, "Running percentile", "Which percentile of the window a running percentile baseline takes (the median is 50).",
                    minimum=0.0, maximum=100.0, unit="%"),
    pipeline.Option("dff", "f0_start_s", "seconds_or_none", None, "F0 section from", "section_mean only: F0 is the mean of the 465 stream from this time (seconds on "
                    "the recording's time axis). None: from the start.", minimum=0.0, unit="s"),
    pipeline.Option("dff", "f0_end_s", "seconds_or_none", None, "F0 section until", "section_mean only: where that section ends. None: to the end.", minimum=0.0, unit="s"),
], check=_check_f0_section, sources=("TDT",))

pipeline.register_step("denoise", "Low-pass filter", 30, [
    pipeline.Option("denoise", "enabled", "bool", True, "Low-pass filter the dF/F", "Filter the dF/F with a zero-phase Butterworth low-pass filter."),
    pipeline.Option("denoise", "cutoff_hz", "float", float(DENOISE_CUTOFF_HZ), "Cutoff", "The filter's cutoff frequency (below half the sampling rate).",
                    minimum=0.001, unit="Hz"),
    pipeline.Option("denoise", "order", "int", DENOISE_ORDER, "Order", "The filter's order.", minimum=1, maximum=8),
], sources=("TDT",))


_REGRESSION_NAMES = {"ols": "OLS regression", "huber": "Huber (robust) regression", "ransac": "RANSAC (robust) regression"}
_F0_NAMES = {"double_exponential": "a double-exponential photobleaching baseline", "single_exponential": "a single-exponential photobleaching baseline",
             "linear": "a linear baseline"}


def _has_reference(state):
    """Whether the recording has a 415 nm reference stream, as far as `state` knows (it does unless its signals are known and have none)."""
    labels = state.get("signal_labels")
    return "isosbestic" in labels if labels else state.get("has_reference", True)


@pipeline.sentence("motion", clause=True)
def _motion_sentence(options, state):
    if state.get("source_type") not in (None, "TDT"):
        return None
    if not _has_reference(state):
        return "dF/F was computed from the 465 nm channel alone (the recording has no 415 nm reference stream)"
    start, end, first, last = (options[f"motion.{k}"] for k in ("fit_start_s", "fit_end_s", "exclude_start_s", "exclude_end_s"))
    window = ""
    if start is not None or end is not None or first is not None:
        parts = []
        if start is not None or end is not None:
            parts.append(f"fitted on the samples from {'the start' if start is None else f'{start:g} s'} to {'the end' if end is None else f'{end:g} s'}")
        if first is not None:
            parts.append(f"leaving out {first:g}-{last:g} s")
        window = " (" + ", ".join(parts) + "; the fitted line was applied to every sample)"
    method = _REGRESSION_NAMES.get(state.get("regression_method") or "ols", "regression")
    return f"dF/F was computed by {method} of the 415 nm channel onto the 465 nm channel{window}, with the fitted 415 subtracted"


def _f0_section_words(options):
    """"from 60 s to 120 s", "from the start to 120 s", "over the whole recording": the section a section_mean F0 is taken over."""
    first, last = options["dff.f0_start_s"], options["dff.f0_end_s"]
    if first is None and last is None:
        return "over the whole recording"
    return f"from {'the start' if first is None else f'{first:g} s'} to {'the end' if last is None else f'{last:g} s'}"


@pipeline.sentence("dff", clause=True)
def _dff_sentence(options, state):
    if state.get("source_type") not in (None, "TDT"):
        return None
    method, reference = options["dff.f0_method"], _has_reference(state)
    window = f"{options['dff.f0_window_s']:g} s"
    if method == "fitted_isosbestic" and reference:
        return "then divided by the fitted 415 nm channel (dF/F = (465 - fitted 415) / fitted 415)"
    if method == "fitted_isosbestic":
        method = "double_exponential"                       # (what the pipeline does when there is no 415 nm stream to fit)
    if method == "section_mean":
        baseline = f"the mean of the 465 nm channel {_f0_section_words(options)} (one constant F0)"
    elif method == "running_mean":
        baseline = f"a moving average of the 465 nm channel ({window} window)"
    elif method == "running_median":
        baseline = f"a running median of the 465 nm channel ({window} window)"
    elif method == "running_percentile":
        baseline = f"a running {pipeline.ordinal(round(options['dff.f0_percentile']))} percentile of the 465 nm channel ({window} window)"
    else:
        baseline = _F0_NAMES[method] + " fitted to the 465 nm channel"
    return f"then divided by {baseline}" if reference else f"as (F - F0) / F0, F0 being {baseline}"


@pipeline.sentence("denoise", clause=True)
def _denoise_sentence(options, state):
    if state.get("source_type") not in (None, "TDT"):
        return None
    if not options["denoise.enabled"]:
        return "and was not low-pass filtered"
    return f"then low-pass filtered (Butterworth, {pipeline.ordinal(options['denoise.order'])} order, {options['denoise.cutoff_hz']:g} Hz, zero-phase)"


def _robust_linear_fit(x, y, method="ols"):
    """
    Motion correction regresses the isosbestic (415 nm) stream onto the
    signal (465 nm) stream. An ordinary least-squares fit (np.polyfit) lets
    the exact kind of thing this regression is meant to remove (a burst of
    motion artifact, a fiber-cord twist) drag the fitted line toward
    itself, corrupting the motion-free prediction everywhere else in the
    recording — RANSAC and Huber are two different ways of resisting that.

    method : {"ransac", "huber", "ols"}
        "ols" (default): plain np.polyfit — no robustness at all. Chosen
        as the default over RANSAC/Huber because it never actively
        discards or downweights a sample: RANSAC in particular treats
        whatever it excludes as "not part of the fit" and then still
        applies the fit there, which means a point it misjudges (a real,
        large biological transient that merely looks unusual relative to
        the rest of the recording, not an artifact) gets a distorted
        correction rather than a merely-imperfect one. OLS's own
        weakness — the fit line itself gets dragged toward severe
        artifacts — is a known, predictable trade-off; it doesn't risk
        silently mis-classifying real signal as noise. RANSAC or Huber
        are still worth trying on a given recording (see the Options
        dialog's regression picker) when artifacts are severe and
        occasional enough that this trade-off clearly favors excluding
        them.

        "ransac": repeatedly fits a line to small random
        subsets, keeps whichever subset gets the most other points within
        residual_threshold of it (the inliers), and does one final fit on
        just those inliers. Points that never look like they belong to the
        same line (i.e., artifacts) are excluded from the fit entirely
        rather than merely downweighted — the right choice when artifacts
        are occasional and severe (a fiber-cord twist, a brief motion
        burst) rather than spread continuously through the recording.

        residual_threshold is set explicitly to 3x a robust noise
        estimate. sklearn's own default (the MAD of y around its median)
        is calibrated for roughly-flat data and comes out far too loose
        here, since y's spread is dominated by the real 415-vs-465 trend
        rather than noise; left at the default, RANSAC would accept every
        point as an inlier and silently degrade to an ordinary
        least-squares fit.

        The noise estimate itself comes from the MAD of an initial
        ordinary least-squares fit's residuals (not from
        consecutive-sample differences, tried previously) — diff-based
        noise estimation measures noise at the timescale of one sample,
        which at TDT's sampling rates (~1 kHz, adjacent samples ~1ms
        apart) is dominated by ADC/thermal noise far smaller than the
        residual scale a real 415-vs-465 regression actually produces once
        genuine biological signal (the very thing this correction is
        meant to preserve, not remove) is accounted for. Confirmed on a
        real recording: diff-based noise estimation set a threshold ~350x
        tighter than the fit's actual residual scale, rejecting 98% of
        samples as "outliers". MAD of the OLS fit's own residuals is on
        the right scale by construction, and stays robust to the
        artifacts it's meant to exclude — they're exactly the kind of
        minority-of-points deviation MAD is insensitive to, same reasoning
        as using MAD over standard deviation anywhere else here.

        "huber": every point stays in the fit, but points far from the
        line (beyond `epsilon` times the residual scale, sklearn's
        default epsilon=1.35) get down-weighted rather than excluded —
        gentler than RANSAC's hard in/out cut, better suited to noise
        that's elevated throughout rather than concentrated in a few bad
        stretches.

    Returns
    -------
    (a, b, inlier_fraction) : float
        Slope, intercept, and the fraction of points kept as inliers for
        the final fit (1.0 = every point used). RANSAC's is a real
        exclusion fraction; OLS always reports 1.0 (never excludes
        anything); Huber's is 1 - the fraction its own `outliers_` mask
        flags as beyond epsilon, so it stays informative despite Huber
        never truly dropping a point from the fit.
    """
    if method not in REGRESSION_METHODS:
        raise ValueError(f"Unknown regression method {method!r}; expected one of {REGRESSION_METHODS}")

    # TDT streams arrive as float32, and np.polyfit on float32 data silently
    # drops the slope term once the recording is long: it discards singular
    # values below n * float32-eps, so as soon as n * 1.2e-7 exceeds the ratio
    # of the 415 channel's spread to its mean (~200,000 samples for a channel
    # of 25 +/- 1, i.e. ~3 minutes at 1 kHz) it returns a line at roughly half
    # the true slope with a large intercept, with only a RankWarning. Fit in
    # float64.
    x = as_float64(x)
    y = as_float64(y)

    if method == "ols":
        a, b = np.polyfit(x, y, 1)
        return float(a), float(b), 1.0

    if method == "huber":
        # Fit on standardised data and map the line back: sklearn's optimiser
        # starts from a fixed unit scale and its L2 penalty is not scale-free,
        # so on data much larger than ~1 it stops after a few iterations with
        # a poor line and a meaningless inlier fraction (0.2% on data x1000).
        mx, my = np.median(x), np.median(y)
        sx = 1.4826 * np.median(np.abs(x - mx)) or 1.0
        sy = 1.4826 * np.median(np.abs(y - my)) or 1.0
        model = _linear_model().HuberRegressor()
        model.fit(((x - mx) / sx).reshape(-1, 1), (y - my) / sy)
        a = float(model.coef_[0]) * sy / sx
        b = my + sy * float(model.intercept_) - a * mx
        inlier_fraction = float(np.mean(~model.outliers_))
        return a, b, inlier_fraction

    ols_coeffs = np.polyfit(x, y, 1)
    ols_resid = y - np.polyval(ols_coeffs, x)
    # 0.6745 maps MAD to a Gaussian standard deviation.
    noise_est = np.median(np.abs(ols_resid - np.median(ols_resid))) / 0.6745

    # Set the threshold to 3x the robust noise estimate (equivalent to a 3-sigma bound)
    model = _linear_model().RANSACRegressor(residual_threshold=3 * noise_est, random_state=0)
    model.fit(x.reshape(-1, 1), y)

    # Coerce to float to unpack single-element arrays safely
    a = float(model.estimator_.coef_[0])
    b = float(model.estimator_.intercept_)
    inlier_fraction = float(np.mean(model.inlier_mask_))

    return a, b, inlier_fraction


def validate_tdt_folder(path):
    """
    Validate whether a directory contains a TDT recording block.

    Parameters
    ----------
    path : str
        Path to the TDT data folder.

    Returns
    -------
    tuple
        (bool, str)
        - True + folder name if valid
        - False + error message if invalid
    """
    if not path:
        return False, "No folder selected."

    has_tbk = any(fname.endswith('.Tbk') for fname in os.listdir(path))

    if has_tbk:
        return True, os.path.basename(path)
    else:
        return False, "Invalid Folder: No TDT block files (.Tbk) found."


def _fit_samples(y, x, fs, options):
    """The samples the regression is fitted on, as a boolean mask, or None for all of them (the default: nothing about the window is set).
    ValueError if the window leaves fewer than MIN_FIT_SAMPLES."""
    start, end = options["motion.fit_start_s"], options["motion.fit_end_s"]
    first, last = options["motion.exclude_start_s"], options["motion.exclude_end_s"]
    if start is None and end is None and first is None:
        return None
    t = as_float64(x) if x is not None else np.arange(len(y)) / fs
    keep = np.ones(len(y), dtype=bool)
    if start is not None:
        keep &= t >= start
    if end is not None:
        keep &= t <= end
    if first is not None:
        keep &= ~((t >= first) & (t <= last))
    if int(keep.sum()) < MIN_FIT_SAMPLES:
        raise ValueError(f"the regression's fit window leaves {int(keep.sum())} samples; it needs at least {MIN_FIT_SAMPLES}")
    return keep


def _masked_samples(y, fs):
    """(time, signal) of the samples above the stream's median — what the bleaching baselines are fitted to, so a dip is not fitted — or None if there are
    fewer than MIN_FIT_SAMPLES of them."""
    y = as_float64(y)
    x = np.arange(len(y)) / fs
    mask = y > np.median(y)
    return (x, x[mask], y[mask]) if int(mask.sum()) >= MIN_FIT_SAMPLES else None


def single_exponential_baseline(y, fs):
    """The photobleaching trend of `y` as a single exponential, a * exp(-b t) + c, fitted as correct_bleaching fits the double: on the samples above the median, in
    units of the signal's own size, with the log-linear trend as the fallback if the fit fails. All zeros if there are too few samples to fit."""
    found = _masked_samples(y, fs)
    if found is None:
        return np.zeros(len(y))
    x, x_fit, y_fit = found
    scale = np.max(np.abs(y_fit))
    if not np.isfinite(scale) or scale <= 0:
        scale = 1.0
    y_fit = y_fit / scale
    k_guess = np.percentile(y_fit, 10)
    p0 = [np.max(y_fit) - k_guess, 0.05, k_guess]
    try:
        popt, _ = curve_fit(single_exponential, x_fit, y_fit, p0=p0, bounds=([0, 0, k_guess * 0.8], [np.inf, 1, np.max(y_fit)]), maxfev=10000)
        return scale * single_exponential(x, *popt)
    except Exception:
        warnings.warn("single_exponential_baseline: the fit failed; falling back to a log-linear trend.", RuntimeWarning, stacklevel=2)
        coeffs = np.polyfit(x_fit, np.log(np.maximum(y_fit, 1e-6)), 1)
        return scale * np.exp(np.polyval(coeffs, x))


def linear_baseline(y, fs):
    """The trend of `y` as a straight line fitted to the samples above its median. All zeros if there are too few samples to fit."""
    found = _masked_samples(y, fs)
    if found is None:
        return np.zeros(len(y))
    x, x_fit, y_fit = found
    return np.polyval(np.polyfit(x_fit, y_fit, 1), x)


def running_mean_baseline(y, fs, window_s):
    """A moving average of `y` over a window of `window_s` seconds centred on each sample — a window cut short at the ends of the recording, and the mean of
    the whole recording where the window is longer than it. Worked out for every sample from running sums, so its cost does not grow with the window.
    Samples that are not finite are left out of the average."""
    y = as_float64(y)
    n = len(y)
    if n == 0:
        return y.copy()
    half = max(1, int(round(window_s * fs / 2)))
    finite = np.isfinite(y)
    offset = float(y[finite].mean()) if finite.any() else 0.0             # taken off first, so the running sums stay small and exact
    total = np.concatenate(([0.0], np.cumsum(np.where(finite, y - offset, 0.0))))
    count = np.concatenate(([0], np.cumsum(finite)))
    first = np.maximum(np.arange(n) - half, 0)
    last = np.minimum(np.arange(n) + half + 1, n)
    used = count[last] - count[first]
    with np.errstate(invalid="ignore", divide="ignore"):
        return offset + (total[last] - total[first]) / used


def running_percentile_baseline(y, fs, window_s, percentile):
    """A running percentile of `y` (the median at 50) over a window of `window_s` seconds centred on each sample — a window cut short at the ends of the
    recording. It is worked out every window/10 seconds and joined by straight lines, so a long recording costs about ten windows' worth of samples per window of
    time instead of one for every sample."""
    y = as_float64(y)
    n = len(y)
    if n == 0:
        return y.copy()
    half = max(1, int(round(window_s * fs / 2)))
    centres = np.unique(np.append(np.arange(0, n, max(1, half // 5)), n - 1))
    values = np.array([np.percentile(y[max(0, c - half):min(n, c + half + 1)], percentile) for c in centres])
    return np.interp(np.arange(n), centres, values)


def section_mean_baseline(y, fs, start_s=None, end_s=None, x=None):
    """F0 as one number for every sample: the mean of `y` over the samples from `start_s` to `end_s` (both inclusive; None: the start, the end) on the time axis
    `x` (None: seconds from the first sample at `fs`). Samples that are not finite are left out. ValueError if the section holds fewer than MIN_FIT_SAMPLES."""
    y = as_float64(y)
    t = as_float64(x) if x is not None else np.arange(len(y)) / fs
    inside = np.isfinite(y)
    if start_s is not None:
        inside &= t >= start_s
    if end_s is not None:
        inside &= t <= end_s
    if int(inside.sum()) < MIN_FIT_SAMPLES:
        section = f"{'the start' if start_s is None else f'{start_s:g} s'} to {'the end' if end_s is None else f'{end_s:g} s'}"
        span = f"it runs from {t[0]:g} to {t[-1]:g} s" if len(t) else "it is empty"
        raise ValueError(f"the F0 section from {section} holds {int(inside.sum())} samples of the recording ({span}); it needs at least {MIN_FIT_SAMPLES}")
    return np.full(len(y), y[inside].mean())


def f0_trend(y, fs, options, x=None):
    """The baseline fluorescence F0 of `y` (the 465 stream) by the options' method: the double exponential the pipeline has always used by default, a single
    exponential, a line, a running mean (moving average), median or percentile, or the mean of one section (on the time axis `x`, needed only for that one).
    ('fitted_isosbestic' is the 415 stream as fitted to the 465, not a trend of the 465: compute_dff takes that one itself; asked of a recording with no 415
    stream it falls back to the double exponential, with a warning.)"""
    method = options["dff.f0_method"]
    if method == "fitted_isosbestic":
        warnings.warn("dff.f0_method fitted_isosbestic needs a 415 reference stream, which this recording has not; the double exponential baseline was used.",
                      RuntimeWarning, stacklevel=2)
    if method in ("double_exponential", "fitted_isosbestic"):
        return correct_bleaching(y, fs)[1]
    if method == "single_exponential":
        return single_exponential_baseline(y, fs)
    if method == "linear":
        return linear_baseline(y, fs)
    if method == "section_mean":
        return section_mean_baseline(y, fs, options["dff.f0_start_s"], options["dff.f0_end_s"], x=x)
    if method == "running_mean":
        return running_mean_baseline(y, fs, options["dff.f0_window_s"])
    percentile = 50.0 if method == "running_median" else options["dff.f0_percentile"]
    return running_percentile_baseline(y, fs, options["dff.f0_window_s"], percentile)


def compute_dff(y_465, y_415, fs, regression_method="ols", progress=None, options=None, x=None):
    """
    The actual motion-correction + bleaching-correction + ΔF/F + denoise
    pipeline (steps 3-6 of process_tdt_folder's docstring), factored out
    so it can be re-run on a signal that isn't a fresh TDT load — namely
    Splice's "Cut out this range": removing an artifact and re-running
    this on the stitched remainder can give a genuinely better motion
    correction (the artifact is gone from what the regression fits
    against), not just a shorter view of the original fit. See
    physicsanalysis_qt's analysis/splice.py for that caller.

    Parameters
    ----------
    y_465 : array
        Main driver (signal) fluorescence.
    y_415 : array or None
        Isosbestic (control) fluorescence, same length as y_465. None
        skips motion correction entirely (single-channel recording).
    fs : float
        Sampling rate, for correct_bleaching/denoise_signal.
    regression_method : {"ransac", "huber", "ols"}
        See _robust_linear_fit.
    progress : None, True or callable(fraction, message)
        Progress reporting; see PyATCLI.progress. The photobleaching
        fit dominates the run time (a single scipy call with no steps to
        tick), so it shows as one long stage.
    options : PipelineOptions, dict or None
        The pipeline's options (pipeline.py): the window the regression is fitted
        over, what the dF/F is divided by, the low-pass filter. None: the defaults,
        which are what this function did before they were options.
    x : array or None
        The time axis of the samples, for the regression's fit window and a
        section_mean F0 (seconds); None counts from the first sample at `fs`.

    Returns
    -------
    dict with raw (motion-corrected fluorescence: with a 415 stream, the 465
    minus its isosbestic-predicted motion component, i.e. ΔF in the
    recording's own units), corr/dff (denoised ΔF/F), f0 (baseline
    fluorescence, the photobleaching trend of the 465 stream — the
    denominator of ΔF/F), motion_correction_inlier_fraction (None if y_415
    is None) — the same subset of process_tdt_folder's own return dict that
    actually depends on this computation.
    """
    # ΔF/F is (F - F0) / F0 with F0 the baseline FLUORESCENCE. With a 415
    # stream, the motion-corrected residual (465 minus its isosbestic-
    # predicted motion component) already IS F - F0, so it is divided by the
    # 465's own bleaching baseline. (Running correct_bleaching on the
    # residual itself and normalising by that, as this function used to,
    # divides by a near-zero number and gives a value that isn't a ΔF/F —
    # its scale and offset changed by orders of magnitude with the choice of
    # regression method.) Without a 415 stream there is no motion term to
    # remove, so the trace's own trend is F0.
    #
    # Everything is done in float64: TDT hands over float32, and the fit (see
    # _robust_linear_fit) is not safe in single precision.
    y_465 = as_float64(y_465)
    options = pipeline.PipelineOptions.from_dict(options)
    # Weights are roughly the measured share of the run time: on a 17-minute
    # 1 kHz recording the bleaching fit is ~70-90% of it, the regression 2-20%
    # depending on the method, the filtering almost nothing.
    stages = [("Fitting motion correction", 10)] if y_415 is not None else []
    plan = Plan(progress, stages + [("Fitting photobleaching baseline", 83),
                                    ("Normalising and filtering", 7)])
    if y_415 is not None:
        y_415 = as_float64(y_415)
        plan.begin("Fitting motion correction")
        fit_on = _fit_samples(y_465, x, fs, options)
        if fit_on is None:
            a, b, inlier_fraction = _robust_linear_fit(y_415, y_465, method=regression_method)
        else:
            a, b, inlier_fraction = _robust_linear_fit(y_415[fit_on], y_465[fit_on], method=regression_method)
        y_fit = a * y_415 + b
        y_final = y_465 - y_fit
        plan.begin("Fitting photobleaching baseline")
        if options["dff.f0_method"] == "fitted_isosbestic":
            f0  = np.maximum(y_fit, 1e-6)                    # GuPPy's: (465 - fitted 415) / fitted 415
        elif options["dff.f0_method"] == "double_exponential":
            _, trend = correct_bleaching(y_465, fs)
            f0  = np.maximum(trend, 1e-6)
        else:
            f0  = np.maximum(f0_trend(y_465, fs, options, x=x), 1e-6)
        plan.begin("Normalising and filtering")
        dff = y_final / f0
    else:
        y_final = y_465
        inlier_fraction = None
        plan.begin("Fitting photobleaching baseline")
        trend = correct_bleaching(y_final, fs)[1] if options["dff.f0_method"] == "double_exponential" else f0_trend(y_final, fs, options, x=x)
        f0  = np.maximum(trend, 1e-6)
        plan.begin("Normalising and filtering")
        dff = (y_final - f0) / f0

    if options["denoise.enabled"]:
        dff = denoise_signal(dff, fs, cutoff=options["denoise.cutoff_hz"], order=options["denoise.order"])
    plan.done()

    return {
        "raw": y_final,
        "corr": dff,
        "dff": dff,
        "f0": f0,
        "motion_correction_inlier_fraction": inlier_fraction,
    }


def process_tdt_folder(folder_path, regression_method="ols", progress=None, options=None):
    """
    Full photometry processing pipeline for a TDT recording.

    Steps:
    1. Load TDT block
    2. Extract 465 nm (signal) and optional 415 nm (reference)
    3. Perform regression-based motion correction
    4. Correct photobleaching trend
    5. Compute ΔF/F
    6. Denoise signal
    7. Extract event markers

    Parameters
    ----------
    folder_path : str
        Path to TDT recording folder.
    regression_method : {"ransac", "huber", "ols"}
        Which linear regression the isosbestic-onto-signal motion
        correction (step 3) uses — see _robust_linear_fit's own docstring
        for what each one actually does. Defaults to "ols", the plain
        non-robust baseline — see _robust_linear_fit for why that's the
        safer default over RANSAC/Huber despite being the least
        artifact-resistant of the three.
    progress : None, True or callable(fraction, message)
        Progress reporting (see PyATCLI.progress): True draws a tqdm
        bar on the console; a callable receives (fraction 0-1, message) as
        the recording is read, motion/bleaching-corrected and its markers
        extracted.
    options : PipelineOptions, dict or None
        The pipeline's options (pipeline.py); None is the defaults, which is what
        this function did before the options existed.

    Returns
    -------
    dict
        Processed signals and metadata:
        - x: time vector
        - raw: corrected fluorescence signal
        - corr: final ΔF/F (denoised)
        - dff: same as corr (alias)
        - f0: bleaching baseline
        - fs: sampling frequency
        - store: signal label
        - markers: behavioral event markers
        - channels: list of {"key", "label", "y"} for each raw
          per-wavelength stream found (always "main_driver"; "isosbestic"
          too if a 415 reference stream exists) — the un-motion-corrected,
          un-normalized traces, for a caller that wants to plot/analyze
          one of them directly instead of only "raw"/"corr" above
        - motion_correction_inlier_fraction: fraction (0-1) of samples
          kept as inliers during motion correction (see
          _robust_linear_fit for what this means per regression_method),
          or None if there was no 415 reference stream to correct against
    """
    # Weights follow where the time goes (measured on a 17-minute, 1 kHz recording:
    # ~35% reading the block, ~64% fitting/normalising, the marker extraction ~0).
    plan = Plan(progress, [("Reading recording", 35), ("Computing dF/F", 64), ("Extracting markers", 1)])
    data_struct = get_tdt_struct(folder_path, progress=plan.sub("Reading recording"))
    streams = data_struct.streams.keys()

    name_465 = next((s for s in streams if '465' in s), None)
    name_415 = next((s for s in streams if '415' in s), None)

    if not name_465:
        raise ValueError("No 465 signal found")

    x, y_465, fs = get_plot_data(data_struct, name_465)

    y_415 = None
    if name_415:
        _, y_415, _ = get_plot_data(data_struct, name_415)
    display_name = (f"Corrected {name_465} (via {name_415})" if name_415
                     else f"{name_465} (Uncorrected)")

    computed = compute_dff(y_465, y_415, fs, regression_method=regression_method,
                           progress=plan.sub("Computing dF/F"), options=options, x=x)
    y_final = computed["raw"]
    dff = computed["corr"]
    f0 = computed["f0"]
    inlier_fraction = computed["motion_correction_inlier_fraction"]

    # Raw per-wavelength channels, for callers that want to plot/analyze
    # the main driver (probe) or isosbestic (control) trace on its own
    # instead of only the motion-corrected/normalized result above.
    # Nothing about stream naming or count is hardcoded beyond the 465/415
    # detection already done above — a block with no 415 reference simply
    # has no 'isosbestic' entry, so this works for any experimental setup
    # this function already supports.
    channels = [
        {"key": "main_driver", "label": f"Main Driver ({name_465})", "y": y_465},
    ]
    if name_415:
        channels.append({"key": "isosbestic", "label": f"Isosbestic ({name_415})", "y": y_415})

    plan.begin("Extracting markers")
    markers = get_event_markers(data_struct)
    plan.done()

    return {
        "x":        x,
        "raw":      y_final,
        "corr":     dff,
        "dff":      dff,
        "f0":       f0,
        "fs":       fs,
        "store":    display_name,
        "markers":  markers,
        "channels": channels,
        "motion_correction_inlier_fraction": inlier_fraction,
    }


def get_tdt_struct(path, progress=None, read_streams=True):
    """
    Load a Tucker-Davis Technologies (TDT) recording block.

    Streams and scalars are read in a single call (unaffected by the issue
    below). Epoc stores are auto-discovered from the block's own headers
    and then read ONE STORE AT A TIME, each with its own fresh
    tdt.read_block() call:

    - The `tdt` SDK has a bug where reading multiple epoc stores together
      breaks if any store has a mismatched onset/offset count (e.g. a
      strobe/epoch that was still active when the recording was stopped —
      a completely normal way for a session to end). Reading one store per
      call sidesteps it; a store that still fails to a genuine data issue
      is skipped with a warning rather than crashing the entire load.
    - Store names must come from each store's own `.name` attribute, not
      the header dict's key — TDT sanitizes store codes containing `/`
      into a trailing-underscore Python attribute name (e.g. dict key
      "EE1_" but the real store code passed to `store=` is "EE1/").
    - Epoc reads must NOT reuse the cached `headers=` object from the
      initial header scan — doing so carries over the same mismatched
      onset/offset state that causes the crash in the first place. Only
      the streams/scalars read benefits from header reuse.

    This entirely auto-discovers whatever stores a given recording
    contains — nothing about store names/types is hardcoded, so it works
    for any TDT block regardless of how it was configured in Synapse.

    Parameters
    ----------
    path : str
        Folder containing TDT data.
    progress : None, True or callable(fraction, message)
        Progress reporting (see PyATCLI.progress). Reading the
        streams is one opaque SDK call; each epoc store read after it ticks
        the bar.
    read_streams : bool
        False skips the streams (the slow part of the read, and not needed
        just to list a block's event markers — see scan_tdt_markers): the
        block's info, scalars and epoc stores are still read, and
        data.streams is empty.

    Returns
    -------
    object
        Parsed TDT data structure (data.streams, data.epocs, data.scalars).
    """
    import warnings

    plan = Plan(progress, [("Reading streams" if read_streams else "Reading block header", 55),
                           ("Reading event stores", 45)])   # ~0.3 s vs ~0.25 s measured
    plan.begin("Reading streams" if read_streams else "Reading block header")
    heads = _tdt().read_block(path, headers=1)
    if heads is None:
        raise Exception("TDT returned an empty object.")

    data = _tdt().read_block(path, headers=heads, evtype=['streams', 'scalars'] if read_streams else ['scalars'],
                             verbose=0)
    if data is None:
        raise Exception("TDT returned an empty object.")

    epoc_stores = [(key, s.name) for key, s in heads.stores.items()
                   if getattr(s, 'type_str', None) == 'epocs']

    for key, real_name in plan.track("Reading event stores", epoc_stores):
        try:
            # No headers= reuse here — see docstring.
            ep = _tdt().read_block(path, store=real_name, evtype=['epocs'], verbose=0)
        except Exception as e:
            warnings.warn(
                f"Skipping epoc store '{key}' ({real_name}): {e}",
                RuntimeWarning, stacklevel=2,
            )
            continue
        if not ep.epocs:
            continue
        store_key = next(iter(ep.epocs.keys()))
        setattr(data.epocs, key, ep.epocs[store_key])

    # The SDK delivers float32; everything downstream (and any caller using the struct directly) gets
    # float64 — see numeric.py for why this is a rule and not an optimisation.
    for stream in getattr(data, 'streams', {}).values():
        stream.data = as_float64(stream.data)

    return data


def _block_duration(data):
    """Seconds between a block's start and stop time (what Synapse recorded), or None."""
    duration = getattr(getattr(data, "info", None), "duration", None)
    if duration is None:
        return None
    try:
        return float(duration.total_seconds())
    except AttributeError:
        try:
            return float(duration)
        except (TypeError, ValueError):
            return None


def scan_tdt_markers(folder_path, splices=None, progress=None):
    """
    List the event markers of a TDT block without processing the recording: no
    dF/F, and the streams are only read when `splices` need the recording's time
    axis. Group analysis uses it to find out which markers each recording has, and
    how many, before any signal work is done; reading the markers takes about a
    third of a second, processing the whole recording about two.

    Parameters
    ----------
    folder_path : str
        Folder containing the TDT block.
    splices : list of {"mode", "start", "end"}, optional
        The recording's saved splices (PyAT's splice.json), applied to the marker
        times and the recording's span in order, exactly as PyAT does when it
        restores them (see splice.replay_splices).
    progress : None, True or callable(fraction, message)
        Progress reporting (see PyATCLI.progress).

    Returns
    -------
    dict with
        markers : list of dict
            What get_event_markers returns (time, label, color, store and, for
            onset/offset markers, phase), after the splices if there are any.
        t_range : (first, last) sample time in seconds, or None if the block does
            not say how long it is. Exact when `splices` were given (the time axis
            was rebuilt); otherwise (0, the block's recorded duration), which can
            be a few hundredths of a second past the last sample.
        n_splices : how many of the given splices took effect.
        block_name : the block's name (Synapse's Subject-YYMMDD-HHMMSS), or None.
        start_time : ISO date-time the block started, or None.
    """
    splices = list(splices or [])
    data = get_tdt_struct(folder_path, progress=progress, read_streams=bool(splices))
    markers = get_event_markers(data)
    info = getattr(data, "info", None)

    n_applied = 0
    if splices:
        name_465 = next((s for s in data.streams.keys() if '465' in s), None)
        if not name_465:
            raise ValueError("No 465 signal found")
        x, _, _ = get_plot_data(data, name_465)
        replayed = replay_splices(x, splices, detected_markers=markers)
        x, markers, n_applied = replayed["x"], replayed["detected_markers"], replayed["applied"]
        t_range = (float(x[0]), float(x[-1]))
    else:
        duration = _block_duration(data)
        t_range = (0.0, duration) if duration is not None else None

    start = getattr(info, "start_date", None)
    return {
        "markers": markers,
        "t_range": t_range,
        "n_splices": n_applied,
        "block_name": getattr(info, "blockname", None),
        "start_time": start.isoformat() if hasattr(start, "isoformat") else None,
    }


def get_plot_data(data, store_name, channel=0, max_points=None):
    """
    Extract time-series data from a TDT stream.

    Parameters
    ----------
    data : object
        TDT data structure
    store_name : str
        Stream name (e.g., 'x465A')
    channel : int
        Channel index
    max_points : int or None
        Optional downsampling limit

    Returns
    -------
    tuple
        (time array, signal array, sampling frequency)
    """
    stream = data.streams[store_name]
    fs     = float(stream.fs)

    data_2d = np.atleast_2d(as_float64(stream.data))
    if channel >= data_2d.shape[0]:
        channel = 0

    y_full = data_2d[channel, :]

    if max_points:
        ds_factor = max(1, len(y_full) // max_points)
        y = y_full[::ds_factor]
        x = np.arange(len(y)) * (ds_factor / fs)
    else:
        y = y_full
        x = np.arange(len(y)) / fs

    return x, y, fs


def correct_bleaching(y, fs):
    """
    Estimate and correct photobleaching using masked curve fitting.

    Returns
    -------
    corrected : array
        Bleaching-corrected signal
    trend : array
        Estimated baseline trend
    """
    y = as_float64(y)
    x = np.arange(len(y)) / fs

    threshold = np.median(y)
    mask = y > threshold
    x_fit, y_fit = x[mask], y[mask]

    if len(y_fit) < 100:
        return y, np.zeros_like(y)

    # Fit in units of the signal's own size and scale the trend back
    # afterwards: curve_fit's optimiser isn't scale-free (it converged to a
    # baseline up to ~4.5% different for the same recording expressed x1000).
    scale = np.max(np.abs(y_fit))
    if not np.isfinite(scale) or scale <= 0:
        scale = 1.0
    y_fit = y_fit / scale

    k_guess   = np.percentile(y_fit, 10)
    total_amp = np.max(y_fit) - k_guess
    p0        = [total_amp * 0.6, 0.05, total_amp * 0.4, 0.0001, k_guess]
    lower     = [0, 0, 0, 0, k_guess * 0.8]
    upper     = [np.inf, 1, np.inf, 0.1, np.max(y_fit)]

    try:
        popt, _ = curve_fit(double_exponential, x_fit, y_fit, p0=p0,
                            bounds=(lower, upper), maxfev=10000)
        trend = scale * double_exponential(x, *popt)
    except Exception:
        # curve_fit failed — fall back to log-linear fit as a rough trend estimate
        import warnings
        warnings.warn(
            "correct_bleaching: double-exponential fit failed; falling back to log-linear trend.",
            RuntimeWarning, stacklevel=2,
        )
        coeffs = np.polyfit(x_fit, np.log(np.maximum(y_fit, 1e-6)), 1)
        trend  = scale * np.exp(np.polyval(coeffs, x))

    corrected = y - trend + trend[0]
    return corrected, trend


def get_event_markers(data):
    """
    Extract behavioral event markers from every populated TDT epoc store.

    A recording can easily have a dozen+ epoc stores (I/O strobes, Epoch
    Event Storage, free-text notes, ...) — every one of them becomes its
    own marker group here, tagged by store name via the 'store' key, so
    a caller (e.g. a GUI) can let the user toggle each store's markers
    independently instead of dumping every store onto the plot at once
    (which overlaps into an unreadable mess). The one exception is the
    'Tick' store — TDT's own 1-second heartbeat/reference signal, not a
    behavioral event — which is skipped entirely.

    Every epoc is a state that goes high (onset) and later low (offset) —
    for a lever press that's press/release, for a pump or light that's
    on/off. Both are emitted here, each tagged with a 'phase' key ('high'
    for onset, 'low' for offset), so a caller can decide per store whether
    it cares about both edges (e.g. how long the pump ran) or only one
    (e.g. just the press, not the release) instead of that decision being
    baked into the library.

    The 'Note' store keeps its original behaviour: each onset becomes a
    marker labeled with the actual note text (from Notes.txt), and has no
    offset/'low' marker — free-text annotations are instantaneous, not a
    state with a duration. Every other epoc store gets one 'high' marker
    per onset and one 'low' marker per offset, both labeled with the store
    name.

    Nothing about which stores exist is hardcoded — this walks whatever
    data.epocs actually contains, so it works for any TDT block.

    Returns
    -------
    list of dict
        Each dict contains:
        - time  : float
        - label : str
        - color : str
        - store : str   (source epoc store name, for grouping/toggling)
        - phase : str   ('high'=onset, 'low'=offset; omitted for Note markers)
    """
    if not hasattr(data, 'epocs'):
        return []

    # Experiment-specific label→colour mapping for Note text; every other
    # store cycles through a fixed palette so each store gets a distinct,
    # consistent colour across redraws.
    note_color_map = {'Clap': 'red', 'Sucrose': 'green', 'Stop': 'blue'}
    palette = ['black', 'purple', 'orange', 'saddlebrown', 'teal', 'magenta',
               'darkgreen', 'navy', 'gray', 'olive']

    markers = []
    store_keys = sorted(k for k in data.epocs.keys())

    for i, store_key in enumerate(store_keys):
        display_name = store_key.rstrip('_')  # cosmetic: TDT pads slash-containing codes with a trailing "_"
        if display_name.lower() == 'tick':
            # TDT's own 1-second heartbeat/reference signal, not a
            # behavioral event — every recording has it, it's never
            # something a caller wants to plot, analyze, or splice
            # against, and its sheer regularity would otherwise flood
            # every marker/event picker in the GUI.
            continue

        epoc = data.epocs[store_key]
        onsets = getattr(epoc, 'onset', [])
        if len(onsets) == 0:
            continue

        if store_key == 'Note':
            notes = getattr(epoc, 'notes', [])
            for n, t in zip(notes, onsets):
                note_str = n.decode() if isinstance(n, bytes) else str(n)
                note_str = note_str.strip()
                markers.append({
                    'time':  float(t),
                    'label': note_str,
                    'color': note_color_map.get(note_str, 'black'),
                    'store': display_name,
                })
        else:
            color = palette[i % len(palette)]
            for t in onsets:
                # A level-type epoc store (buffered, tracks a logic
                # signal's on/off state — common for some Synapse Gizmo
                # outputs) has no history before recording starts; if its
                # logic already happened to be high the instant recording
                # began, TDT inserts a synthetic onset at exactly t=0 to
                # represent that pre-existing state, not a real event.
                # Mirrors the offset=inf guard below for the same store
                # type's opposite edge case (still active at the end).
                if t == 0.0:
                    continue
                markers.append({
                    'time':  float(t),
                    'label': display_name,
                    'color': color,
                    'store': display_name,
                    'phase': 'high',
                })
            offsets = getattr(epoc, 'offset', [])
            for t in offsets:
                # TDT represents a strobe still active at recording end with
                # offset=inf — not a real timestamp, nothing to plot.
                if not np.isfinite(t):
                    continue
                markers.append({
                    'time':  float(t),
                    'label': display_name,
                    'color': color,
                    'store': display_name,
                    'phase': 'low',
                })

    return markers


def debounce_events(times, min_isi):
    """
    Collapse switch-bounce / double-tap duplicates out of a list of event
    timestamps (e.g. lever-press onsets), independent of any fixed-ratio
    schedule (FR1, FR3, ...).

    A real lever contact and a bounce/duplicate reading of the same
    physical press land within milliseconds of each other — far closer
    than an animal can genuinely press again. Sorting the timestamps and
    dropping anything within `min_isi` seconds of the last *kept* event
    removes those duplicates while leaving genuinely fast consecutive
    presses (e.g. during an FR3 burst) intact, as long as `min_isi` is
    below the animal's real max press rate.

    Parameters
    ----------
    times : sequence of float
        Raw event timestamps, in seconds. Need not be sorted.
    min_isi : float
        Minimum inter-event interval, in seconds. Any event whose gap from
        the previous kept event is smaller than this is dropped. The
        first press of a bounce cluster is always the one kept.

    Returns
    -------
    list of float
        Sorted timestamps with sub-`min_isi` duplicates removed.
    """
    sorted_times = sorted(float(t) for t in times)
    kept = []
    for t in sorted_times:
        if not kept or (t - kept[-1]) >= min_isi:
            kept.append(t)
    return kept


def denoise_signal(signal, fs, cutoff=DENOISE_CUTOFF_HZ, order=DENOISE_ORDER):
    """
    Low-pass Butterworth filter for ΔF/F signals.

    Parameters
    ----------
    cutoff : float
        Cutoff frequency in Hz (below half the sampling rate)
    order : int
        Filter order

    Returns
    -------
    array
        Filtered signal
    """
    signal        = as_float64(signal)
    nyquist       = fs / 2
    normal_cutoff = cutoff / nyquist
    if not 0 < normal_cutoff < 1:
        raise ValueError(f"the low-pass cutoff ({cutoff:g} Hz) must be above 0 and below half the sampling rate ({nyquist:g} Hz)")
    if cutoff == DENOISE_CUTOFF_HZ and order == DENOISE_ORDER:
        # The filter every recording has always been given, computed as it always was, so a recording processed before the filter was an option
        # replays to the same bits (the transfer-function form and the second-order-sections form differ in the last digits).
        b, a          = butter(order, normal_cutoff, btype='low', analog=False)
        return filtfilt(b, a, signal)
    # Any other cutoff or order: second-order sections, which stay accurate where the transfer-function form does not (a high order, a low cutoff).
    return sosfiltfilt(butter(order, normal_cutoff, btype='low', analog=False, output='sos'), signal)