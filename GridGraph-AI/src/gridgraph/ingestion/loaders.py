"""Format-aware loaders for the raw tables (CSV / Parquet)."""
from pathlib import Path
import pandas as pd
from .schema import TABLES_CSV, TABLES_PARQUET

class MissingDataError(FileNotFoundError):
    """Raised with an actionable message when raw data is absent."""

def load_table(raw_dir: Path, name: str) -> pd.DataFrame:
    raw_dir = Path(raw_dir)
    if name in TABLES_PARQUET:
        p = raw_dir / f"{name}.parquet"
        reader = pd.read_parquet
    elif name in TABLES_CSV:
        p = raw_dir / f"{name}.csv"
        reader = pd.read_csv
    else:
        raise KeyError(f"unknown table {name}")
    if not p.exists():
        raise MissingDataError(f"{p} not found. Run `python scripts/download_data.py` first.")
    return reader(p)

def load_all(raw_dir: Path) -> dict:
    return {n: load_table(raw_dir, n) for n in TABLES_CSV + TABLES_PARQUET}
