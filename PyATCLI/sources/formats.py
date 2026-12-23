"""
sources/formats.py
------------------
The registry of data formats: one entry per format, saying how to recognise it and which reader opens it. A new format is one
`register_format(...)` call beside its reader, like a pipeline step (`pipeline.register_step`) or an analysis (`analyses.py`).

This file only routes (design rule 1): the detection tests below are the ones `dataset.detect_format` and `dataset.detect_format_file`
have always made, copied unchanged, and each entry's readers are the existing ones in `load.py`, called when needed (they are not imported
here, so loading this module never imports a reader or its optional package).

`dataset.detect_format` / `detect_format_file` and `load.load_dataset` / `load_dataset_file` read it. `tests/test_formats.py` checks that it recognises
exactly what the detection before it recognised.

    name        the format's name: the same string as `Dataset.source_format` and a recording's `cache["source"]` ("TDT", "Oxysoft"), so
                saved files and the engine contract do not change
    wire_kind   the string `files.inspect` answers with for it ("tdt", "oxysoft")
    priority    the lower number is tried first, which keeps a folder holding TDT and Oxysoft files a TDT folder
    detect_folder(path) -> bool         a quick look at a folder's entries; reads no signal
    detect_file(path) -> bool           the same for one file; None for a format that has no single-file form
    read_folder(path, name, **options)  a Dataset; `options` are the reader's own (TDT: regression_method) and `progress`
    read_file(path, **options)          a Dataset; None for a format that has no single-file form
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Callable, Optional

_TDT_EXTENSIONS = {'.tbk', '.tdx', '.tev', '.tsq', '.sev'}
_OXYSOFT_HEADER_MARKER = 'Datafile sample rate'


@dataclass(frozen=True)
class Format:
    name: str
    wire_kind: str
    priority: int
    detect_folder: Callable[[str], bool]
    detect_file: Optional[Callable[[str], bool]]
    read_folder: Callable
    read_file: Optional[Callable]


FORMATS: dict[str, Format] = {}


def register_format(name, wire_kind, priority, detect_folder, read_folder, detect_file=None, read_file=None) -> Format:
    """Declares a format. Declaring it again replaces it (a module can be imported twice in a test run)."""
    if (detect_file is None) != (read_file is None):
        raise ValueError(f"format {name!r}: detect_file and read_file are given together or not at all")
    FORMATS[name] = Format(name, wire_kind, priority, detect_folder, detect_file, read_folder, read_file)
    return FORMATS[name]


def registered() -> tuple[Format, ...]:
    """Every format, in the order detection tries them (priority, then the order they were declared)."""
    return tuple(sorted(FORMATS.values(), key=lambda f: f.priority))


def get(name: str) -> Format:
    try:
        return FORMATS[name]
    except KeyError:
        raise ValueError(f"Unknown data format {name!r}; expected one of {', '.join(FORMATS)}") from None


def detect_folder_format(folder_path: str) -> Optional[str]:
    """The name of the first registered format that recognises *folder_path*, or None."""
    for fmt in registered():
        if fmt.detect_folder(folder_path):
            return fmt.name
    return None


def detect_file_format(file_path: str) -> Optional[str]:
    """The name of the first registered format that recognises the single file *file_path*, or None."""
    for fmt in registered():
        if fmt.detect_file is not None and fmt.detect_file(file_path):
            return fmt.name
    return None


# ---------------------------------------------------------------------------
# TDT
# ---------------------------------------------------------------------------

def _is_tdt_folder(folder_path: str) -> bool:
    extensions = {os.path.splitext(e)[1].lower() for e in os.listdir(folder_path)}
    return bool(extensions & _TDT_EXTENSIONS)


def _read_tdt_folder(folder_path: str, folder_name: str, **options):
    from .load import load_tdt
    return load_tdt(folder_path, folder_name, **options)


register_format("TDT", "tdt", 10, _is_tdt_folder, _read_tdt_folder)


# ---------------------------------------------------------------------------
# Oxysoft
# ---------------------------------------------------------------------------

def _has_oxysoft_marker(file_path: str) -> bool:
    try:
        with open(file_path, 'r', encoding='utf-8', errors='replace') as fh:
            for _ in range(30):
                if _OXYSOFT_HEADER_MARKER in fh.readline():
                    return True
    except OSError:
        pass
    return False


def _is_oxysoft_folder(folder_path: str) -> bool:
    for entry in os.listdir(folder_path):
        if entry.lower().endswith('.txt') and _has_oxysoft_marker(os.path.join(folder_path, entry)):
            return True
    return False


def _is_oxysoft_file(file_path: str) -> bool:
    return file_path.lower().endswith('.txt') and _has_oxysoft_marker(file_path)


def _read_oxysoft_folder(folder_path: str, folder_name: str, progress=None, **_other_formats_options):
    # an option of another format (TDT's regression_method) is ignored, as load_dataset has always said
    from .load import load_oxysoft
    return load_oxysoft(folder_path, folder_name, progress=progress)


def _read_oxysoft_file(file_path: str, progress=None, **_other_formats_options):
    from .load import load_oxysoft_file
    return load_oxysoft_file(file_path, progress=progress)


register_format("Oxysoft", "oxysoft", 20, _is_oxysoft_folder, _read_oxysoft_folder, _is_oxysoft_file, _read_oxysoft_file)
