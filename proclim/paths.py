"""Portable project paths for ProCLIM.

Set PROCLIM_ROOT to override the repository root. Individual data locations can
also be overridden with PROCLIM_RAW_DATA and PROCLIM_PROCESSED_DATA.
"""
from __future__ import annotations

import os
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = Path(os.getenv("PROCLIM_ROOT", PACKAGE_DIR.parent)).expanduser().resolve()
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = Path(os.getenv("PROCLIM_RAW_DATA", DATA_DIR / "raw")).expanduser().resolve()
PROCESSED_DATA_DIR = Path(
    os.getenv("PROCLIM_PROCESSED_DATA", DATA_DIR / "processed")
).expanduser().resolve()
CACHE_DIR = Path(os.getenv("PROCLIM_CACHE_DATA", DATA_DIR / "cache")).expanduser().resolve()
RESULTS_DIR = PROJECT_ROOT / "results"
RAW_RESULTS_DIR = RESULTS_DIR / "raw"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = PROJECT_ROOT / "figures"


def ensure_output_dirs() -> None:
    """Create standard generated-output directories when needed."""
    for path in (PROCESSED_DATA_DIR, CACHE_DIR, RAW_RESULTS_DIR, TABLES_DIR, FIGURES_DIR):
        path.mkdir(parents=True, exist_ok=True)
