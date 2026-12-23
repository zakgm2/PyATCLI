"""
sources/dataset.py
------------------
The universal Dataset container returned by every loader, plus format
detection. No parsing logic lives here — that's in load.py and the readers beside it. No GUI
concerns either — folder/file selection is a caller responsibility.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional

import numpy as np

from ..numeric import as_float64
from . import formats


# ---------------------------------------------------------------------------
# Universal output struct
# ---------------------------------------------------------------------------

@dataclass
class Dataset:
    """Universal container returned by every loader."""

    source_format: str                          # 'TDT' | 'Oxysoft'
    folder_path:   str
    folder_name:   str

    # timing
    sample_rate: float = 0.0                    # Hz
    num_samples: int   = 0
    duration_s:  float = 0.0                    # seconds

    # signals – shape (num_channels, num_samples)
    signals: Optional[np.ndarray] = None

    # channel metadata
    channel_names: list[str] = field(default_factory=list)
    num_channels:  int       = 0

    # events – list of dicts with at least {'label': str, 'sample': int}
    events: list[dict] = field(default_factory=list)

    # raw header / metadata blob (format-specific)
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        # Whatever a loader read, the signals a Dataset holds are float64 (see numeric.py).
        if self.signals is not None:
            self.signals = as_float64(self.signals)


# ---------------------------------------------------------------------------
# Format detection
# ---------------------------------------------------------------------------

class DataFormat(Enum):
    """The formats the library has always named. Kept so existing scripts and tests keep working; the formats themselves are declared in
    formats.py, and a format added there is reached through `formats.detect_folder_format` / `detect_file_format` (it has no member here)."""
    TDT     = auto()
    OXYSOFT = auto()
    UNKNOWN = auto()


# the registry's names (formats.py) and the members that stand for them: the one place the two are tied together
ENUM_OF_NAME = {"TDT": DataFormat.TDT, "Oxysoft": DataFormat.OXYSOFT}
NAME_OF_ENUM = {member: name for name, member in ENUM_OF_NAME.items()}


def detect_format(folder_path: str) -> DataFormat:
    """
    Inspect the contents of *folder_path* and return the matching DataFormat.
    The formats are tried in the order formats.py gives them: TDT first (proprietary extensions), then Oxysoft (.txt marker).
    """
    return ENUM_OF_NAME.get(formats.detect_folder_format(folder_path), DataFormat.UNKNOWN)


def detect_format_file(file_path: str) -> DataFormat:
    """
    Detect the format of a single file (as opposed to a folder).
    Currently supports Oxysoft .txt exports.
    """
    return ENUM_OF_NAME.get(formats.detect_file_format(file_path), DataFormat.UNKNOWN)
