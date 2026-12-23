"""
analysis/group/design.py
------------------------
The design of a group analysis: which animal (subject) each recording is of, what it was recorded under (any number of named factors, such as condition and
region) and which session of that animal under those conditions it is. A study can record the same animals under several conditions, several times each, in
several places:

    {"subject": "Rat1", "folder": ".../Rat1-260101", "factors": {"condition": "sucrose", "region": "NaC"}, "session": 1}

A combination of factor levels is a *cell* ("sucrose, NaC"). A group analysis analyses each cell on its own (run.py), so recordings of different conditions
are never pooled into one number. Recordings of one subject in one cell are its sessions. Without factors there is one cell, and every recording of a subject
is a session of it.

    factor_names(entries), factor_levels(entries)      in the order they first appear
    cell_label(entry, names)                           "sucrose, NaC"
    cells(entries)                                     {label: [entries]}
    is_designed(entries)                               factors, or an animal recorded more than once: what a plain one-recording-per-subject group is not
    recording_labels(entries)                          a name per recording that tells it apart: "Rat1", or "Rat1 (sucrose, NaC, session 2)"
    assign_sessions(entries, start_times=None)         numbers the recordings that have no session, in the order of their start times (else as listed)
    design_problems(entries)                           why a design cannot be used, in words
    read_design(path) / write_design(path, entries)    the design as a CSV: folder, subject, session, and a column per factor
    match_design(entries, folders)                     which line of a design is about which of some folders
    design_table(entries)                              the design as a DataFrame
"""

import csv
import os

import pandas as pd

# Names a factor cannot have: the columns the tables of a group analysis already use.
RESERVED = ("subject", "folder", "recording", "session", "cell", "factors", "marker", "group", "trial", "event_time", "valid", "reason", "measure",
            "auc", "peak", "mean", "latency", "decay", "baseline_mean", "baseline_sd", "n_samples", "overlap", "n", "time", "value", "basis",
            "stratum", "level_a", "level_b", "against", "procedure", "unit_kind")
CSV_FOLDER_NAMES = ("folder", "recording")


def factor_names(entries):
    """The factors the recordings have, in the order they first appear."""
    names = []
    for e in entries:
        for name in (e.get("factors") or {}):
            if name not in names:
                names.append(name)
    return names


def factor_levels(entries):
    """{factor: [its levels]}, both in the order they first appear."""
    out = {name: [] for name in factor_names(entries)}
    for e in entries:
        for name, level in (e.get("factors") or {}).items():
            if level not in out[name]:
                out[name].append(level)
    return out


def cell_label(entry, names=None):
    """The combination of factor levels a recording was made under, "sucrose, NaC" ("" without factors)."""
    factors = entry.get("factors") or {}
    return ", ".join(str(factors.get(n, "")) for n in (factor_names([entry]) if names is None else names))


def cells(entries):
    """{cell label: [the recordings in it]}, in the order the cells first appear."""
    names = factor_names(entries)
    out = {}
    for e in entries:
        out.setdefault(cell_label(e, names), []).append(e)
    return out


def is_designed(entries):
    """True if the recordings have factors, or a subject is recorded more than once. (A group of one recording per subject, without factors, is not: it is
    analysed and written exactly as a group always was.)"""
    subjects = [str(e.get("subject", "")) for e in entries]
    return bool(factor_names(entries)) or len(set(subjects)) < len(subjects)


def recording_labels(entries):
    """A name for each recording that tells it apart from the others: its subject if that is enough, else its subject with the cell and session it is, such as
    "Rat1 (sucrose, NaC, session 2)"; two that are still alike get " #2", " #3"."""
    subjects = [str(e.get("subject", "")) for e in entries]
    names = factor_names(entries)
    labels = []
    for e, subject in zip(entries, subjects):
        if subjects.count(subject) == 1:
            labels.append(subject)
            continue
        parts = [p for p in [cell_label(e, names)] if p]
        if e.get("session") not in (None, ""):
            parts.append(f"session {e['session']}")
        labels.append(f"{subject} ({', '.join(parts)})" if parts else subject)
    seen, out = {}, []
    for label in labels:
        seen[label] = seen.get(label, 0) + 1
        out.append(label if labels.count(label) == 1 else f"{label} #{seen[label]}")
    return out


def assign_sessions(entries, start_times=None):
    """Copies of the entries, each with a whole-number "session": the ones given are kept; the rest of a subject's recordings in a cell are numbered after
    them in the order of their start times (`start_times` is {folder: sortable start time}; a recording without one keeps the order listed)."""
    out = [dict(e, factors=dict(e.get("factors") or {})) for e in entries]
    names = factor_names(out)
    start_times = start_times or {}
    groups = {}
    for position, e in enumerate(out):
        groups.setdefault((e.get("subject"), cell_label(e, names)), []).append(position)
    for positions in groups.values():
        used = {int(out[p]["session"]) for p in positions if out[p].get("session") not in (None, "")}
        waiting = [p for p in positions if out[p].get("session") in (None, "")]
        waiting.sort(key=lambda p: (start_times.get(out[p].get("folder")) is None, str(start_times.get(out[p].get("folder")) or ""), p))
        number = 1
        for p in waiting:
            while number in used:
                number += 1
            out[p]["session"] = number
            used.add(number)
        for p in positions:
            out[p]["session"] = int(out[p]["session"])
    return out


def design_problems(entries):
    """Why these recordings cannot be one design, as plain sentences (empty list = fine)."""
    out = []
    subjects = [str(e.get("subject", "")) for e in entries]
    if any(not s.strip() for s in subjects):
        out.append("Every subject needs a name.")
    folders = [e.get("folder") for e in entries if e.get("folder")]
    twice = sorted({f for f in folders if folders.count(f) > 1})
    if twice:
        out.append("A recording can only be in the group once (repeated: " + ", ".join(os.path.basename(str(f)) for f in twice) + ").")
    names = factor_names(entries)
    for name in names:
        if not str(name).strip():
            out.append("Every factor needs a name.")
        elif str(name).strip().lower() in RESERVED:
            out.append(f"'{name}' cannot be a factor's name (it is a column of the results); call it something else, such as 'treatment'.")
    for e in entries:
        missing = [n for n in names if not str((e.get("factors") or {}).get(n, "")).strip()]
        if missing:
            out.append(f"'{e.get('subject', '?')}' ({os.path.basename(str(e.get('folder', '?')))}) has no {', '.join(missing)}: every recording needs a level "
                       "of every factor.")
    for e in entries:
        session = e.get("session")
        if session not in (None, ""):
            try:
                if int(session) != float(session) or int(session) < 1:
                    raise ValueError
            except (TypeError, ValueError):
                out.append(f"A session is a whole number from 1, not {session!r} ('{e.get('subject', '?')}').")
    if not out:
        repeated = sorted({s for s in subjects if subjects.count(s) > 1})
        if repeated and not names and any(e.get("session") in (None, "") for e in entries if str(e.get("subject")) in repeated):
            out.append("Subject names must be unique (repeated: " + ", ".join(repeated) + "), unless the recordings of one subject have session numbers or "
                       "factors that tell them apart.")
        seen = {}
        for e in entries:
            if e.get("session") in (None, ""):
                continue
            key = (str(e.get("subject")), cell_label(e, names), int(e["session"]))
            seen[key] = seen.get(key, 0) + 1
        for (subject, cell, session), n in seen.items():
            if n > 1:
                out.append(f"'{subject}' has {n} recordings numbered session {session}" + (f" under {cell}" if cell else "") + ".")
    return out


def _path_key(folder):
    return os.path.normcase(os.path.abspath(str(folder)))


def match_design(entries, folders):
    """Which line of a design (read_design) is about which of `folders`: the one naming the same folder, else, for a design made on another computer or
    after the data moved, the only one whose folder has the same name. Returns ({folder: entry}, [entries about none of them])."""
    by_path = {_path_key(e["folder"]): i for i, e in enumerate(entries)}
    names = [os.path.basename(str(e["folder"]).rstrip("/\\")).lower() for e in entries]
    folder_names = [os.path.basename(str(f).rstrip("/\\")).lower() for f in folders]
    matched, used = {}, set()
    for folder in folders:
        i = by_path.get(_path_key(folder))
        if i is not None and i not in used:
            matched[folder] = entries[i]
            used.add(i)
    for folder, name in zip(folders, folder_names):
        if folder in matched or folder_names.count(name) != 1:
            continue
        found = [i for i, n in enumerate(names) if n == name and i not in used]
        if len(found) == 1:
            matched[folder] = entries[found[0]]
            used.add(found[0])
    return matched, [e for i, e in enumerate(entries) if i not in used]


def design_table(entries):
    """The design as a table: folder, subject, session and a column per factor."""
    names = factor_names(entries)
    rows = [{"folder": e.get("folder", ""), "subject": e.get("subject", ""), "session": e.get("session"),
             **{n: (e.get("factors") or {}).get(n, "") for n in names}} for e in entries]
    return pd.DataFrame(rows, columns=["folder", "subject", "session", *names])


def write_design(path, entries):
    """Writes the design as a CSV (UTF-8 with a byte-order mark, for Excel). Returns the path."""
    design_table(entries).to_csv(path, index=False, encoding="utf-8-sig")
    return path


def read_design(path):
    """The recordings of a design CSV, [{"folder", "subject", "factors", "session"}]: a column `folder` (or `recording`; relative to the file's folder if it
    is not a full path), a column `subject`, optionally `session`, and every other column a factor. ValueError, in words, for a file that is not one."""
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"{os.path.basename(path)} lists no recordings")
    header = {str(h).strip().lower(): h for h in rows[0] if h is not None}
    folder_column = next((header[n] for n in CSV_FOLDER_NAMES if n in header), None)
    if folder_column is None or "subject" not in header:
        raise ValueError(f"{os.path.basename(path)} needs the columns folder and subject (found: {', '.join(str(h) for h in rows[0])})")
    special = {folder_column, header["subject"], header.get("session")}
    factor_columns = [h for h in rows[0] if h is not None and h not in special]
    base = os.path.dirname(os.path.abspath(path))
    out = []
    for number, row in enumerate(rows, start=2):
        values = {k: (str(v).strip() if v is not None else "") for k, v in row.items() if k is not None}
        if not any(values.values()):
            continue
        folder = values.get(folder_column, "")
        if not folder:
            raise ValueError(f"{os.path.basename(path)}, line {number}: no folder")
        folder = folder if os.path.isabs(folder) else os.path.normpath(os.path.join(base, folder))
        entry = {"folder": folder, "subject": values.get(header["subject"], ""),
                 "factors": {str(h).strip(): values.get(h, "") for h in factor_columns}, "session": None}
        if "session" in header and values.get(header["session"]):
            try:
                value = float(values[header["session"]])
                if not value.is_integer():                       # "1.5" is a mistake to be told of, not session 1
                    raise ValueError
            except ValueError:
                raise ValueError(f"{os.path.basename(path)}, line {number}: session {values[header['session']]!r} is not a whole number") from None
            entry["session"] = int(value)
        out.append(entry)
    return out
