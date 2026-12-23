"""
analysis
--------
Format-agnostic analysis routines for PyAT, one file per
tool (mirrors physicsanalysis_qt/analysis/'s own layout):

  shared.py       - estimate_sample_rate, mean_channels, smooth_signal
                    (used by more than one tool below)
  zscore_peth.py  - single-click Z-Score PETH (get_zscore_slice, bin_for_heatmap)
  event_peth.py   - stacked-heatmap + trial-average PETH: compute_event_zscore_peth,
                    compute_group_stats, compute_auc_matrix, compute_peri_event_*
  auc.py          - area under curve (compute_auc_from_trace, compute_auc_window)
  fft.py          - compute_fft_slice, find_fft_peaks (peak *drawing* is
                    physicsanalysis_qt's own concern, not this library's —
                    see that repo's analysis/fft.py)
  peak_finder.py  - find_significant_peaks, find_peak_near_events, peak_scan_summary, shuffle_null_near_events
  curve_fit.py    - compute_slope_segment, fit_model_to_segment
  intervals.py    - compute_marker_intervals
  timewise.py     - time-resolved tests: cluster-based permutation and bootstrap intervals (TimeTests, cluster_test,
                    bootstrap_interval, bootstrap_periods), for Event PETH and group analysis
  group/          - group analysis across recordings (a package):
    __init__.py   - GroupSpec (the settings), marker_index / common_markers / design_summary (what the recordings
                    share, trials per recording)
    design.py     - the design: subjects, named factors (cells) and sessions; read/write it as a CSV
    trials.py     - extract_group_trials: the window around each event of a marker, baseline-corrected,
                    reduced to AUC / peak / mean / latency / decay time
    stats.py      - fit_group_models: mixed-effects models and pairwise comparisons (GroupResults)
    report.py     - write_group_results, report_text: the tables as CSV and a text report
    scan.py       - scan_recording(s): what each recording of a group holds (markers, length), no signal work
    compare.py    - the levels of a factor and the sessions of a design compared
    overlays.py   - what a design's figures are drawn from, and the traces as matrices
    timetests.py  - the time-resolved tests of a group (GroupSpec.time_tests)
    run.py        - run_group_analysis: the whole headless run (load, trials, models, tables); and
                    read/write_group_settings, the analysis_settings.json that makes a run repeatable

This __init__ just re-exports every public name under the same
`PyATCLI.analysis` namespace the single-file version used to
provide, so PyATCLI/__init__.py's own `from .analysis import ...`
line — and every external caller — didn't need to change.
"""

from .shared import (
    estimate_sample_rate,
    mean_channels,
    smooth_signal,
)
from .zscore_peth import (
    get_zscore_slice,
    bin_for_heatmap,
    check_event_baseline,
    NoBaselineRegion,
    region_reference,
    uses_region,
    zscore_options,
    zscore_baseline_window,
)
from .event_peth import (
    bin_ranges,
    compute_group_stats,
    compute_event_zscore_peth,
    compute_auc_matrix,
    compute_peri_event_from_trace,
    compute_peri_event_matrix,
    event_time_tests,
)
from .auc import (
    compute_auc_from_trace,
    compute_auc_window,
)
from .fft import (
    compute_fft_slice,
    find_fft_peaks,
)
from .peak_finder import (
    DEFAULT_SHUFFLES,
    DEFAULT_START_BUFFER_S,
    find_significant_peaks,
    find_peak_near_events,
    peak_scan_summary,
    holm_adjust,
    shuffle_null_near_events,
)
from .curve_fit import (
    compute_slope_segment,
    fit_model_to_segment,
)
from .intervals import (
    compute_marker_intervals,
)
from .timewise import (
    TimeTests,
    auto_consecutive_s,
    bootstrap_interval,
    bootstrap_periods,
    cluster_test,
    least_units,
    periods_text,
)
from .group import (
    GroupSpec,
    marker_index,
    common_markers,
    design_summary,
    assign_sessions,
    ALL_ANIMALS,
    ALL_STRATUM,
    animal_matrix,
    comparison_plan,
    comparison_points,
    recording_matrix,
    cell_label,
    design_problems,
    design_table,
    factor_levels,
    factor_names,
    is_designed,
    match_design,
    read_design,
    recording_labels,
    write_design,
)
from .group.trials import extract_group_trials, measures_for_trial, decay_time
from .group.stats import fit_group_models, GroupResults
from .group.report import write_group_results, report_text as group_report_text
from .group.figure_stats import pooled_subject_values, summary_stats, normal_qq, significance_stars
from .group.scan import default_subject_names, scan_recording, scan_recordings
from .group.run import GROUP_SETTINGS_FILENAME, load_group_recording, recording_regions, run_group_analysis, with_regions, write_group_settings, read_group_settings
