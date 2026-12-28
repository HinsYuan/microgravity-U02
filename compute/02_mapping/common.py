"""Shared paths and small helpers for the mapping comparison pre-experiment.

All model code and published inputs are read from the existing microgravity3
repository.  Nothing in that repository is modified by these scripts.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE
MODEL_SRC = HERE.parents[1] / "model"
MODEL_ROOT = MODEL_SRC.parent
CSV_DIR = ROOT / "CSV"
FIG_DIR = ROOT / "figures"
os.makedirs(CSV_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

# make sure the model package is importable before importing it
if str(MODEL_SRC) not in sys.path:
    sys.path.insert(0, str(MODEL_SRC))

# Do not let numba write cache files into the read-only source tree.
os.environ.setdefault("NUMBA_CACHE_DIR", str(ROOT / ".numba_cache"))
