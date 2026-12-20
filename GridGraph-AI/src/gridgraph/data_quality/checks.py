"""Pandas data-quality checks (schema, nulls, duplicates, timestamps, ranges).
The Spark pipeline performs the equivalent checks at scale; these functions are
used by `scripts/validate_data.py` and unit tests."""
from __future__ import annotations
from typing import Dict, List
import pandas as pd
import numpy as np
from gridgraph.ingestion.schema import RAW_SCHEMAS, KEYS

_KIND = {"int": "iu", "float": "iuf", "str": "OUS", "timestamp": "M"}

def check_schema(df: pd.DataFrame, table: str) -> List[str]:
    """Return list of schema problems (empty list = OK). Timestamp columns read from CSV
    as strings are accepted if they parse."""
    issues = []
    for col, kind in RAW_SCHEMAS[table].items():
        if col not in df.columns:
            issues.append(f"{table}: missing column {col}"); continue
        k = df[col].dtype.kind
        if kind == "timestamp" and k == "O":
            try: pd.to_datetime(df[col])
            except Exception: issues.append(f"{table}.{col}: unparsable timestamps")
        elif k not in _KIND[kind] and not (kind == "int" and k == "f" and df[col].dropna().mod(1).eq(0).all()):
            issues.append(f"{table}.{col}: dtype {df[col].dtype} not compatible with {kind}")
    return issues

def null_report(df: pd.DataFrame) -> Dict[str, int]:
    return {c: int(v) for c, v in df.isna().sum().items() if v > 0}

def duplicate_count(df: pd.DataFrame, table: str) -> int:
    k = KEYS.get(table)
    return int(df.duplicated(k).sum()) if k else int(df.duplicated().sum())

def timestamp_issues(obs: pd.DataFrame) -> Dict[str, int]:
    """Timestamps must parse, and be strictly increasing with `step` inside each episode."""
    ts = pd.to_datetime(obs["timestamp"], errors="coerce")
    bad = int(ts.isna().sum())
    o = obs.assign(_ts=ts).sort_values(["episode_id", "step"])
    nonmono = int((o.groupby("episode_id")["_ts"].diff().dropna() <= pd.Timedelta(0)).sum())
    return {"unparsable": bad, "non_monotonic": nonmono}

def range_violations(line_obs: pd.DataFrame, lo: float, hi: float) -> int:
    return int(((line_obs["rho"] < lo) | (line_obs["rho"] > hi)).sum())

def referential_integrity(line_obs: pd.DataFrame, lines: pd.DataFrame, obs: pd.DataFrame) -> Dict[str, int]:
    return {"unknown_line_ids": int((~line_obs["line_id"].isin(lines["line_id"])).sum()),
            "unknown_obs_ids": int((~line_obs["obs_id"].isin(obs["obs_id"])).sum()),
            "lines_with_unknown_substation": int(lines[["sub_or", "sub_ex"]].isna().any(axis=1).sum())}

def validate_all(tables: Dict[str, pd.DataFrame], rho_range=(0.0, 50.0)) -> Dict:
    rep: Dict = {"schema_issues": [], "nulls": {}, "duplicates": {}, "rows": {}}
    for t, df in tables.items():
        rep["schema_issues"] += check_schema(df, t)
        rep["nulls"][t] = null_report(df); rep["duplicates"][t] = duplicate_count(df, t); rep["rows"][t] = len(df)
    rep["nulls"] = {k: v for k, v in rep["nulls"].items() if v}
    rep["timestamps"] = timestamp_issues(tables["observations"])
    rep["rho_range_violations"] = range_violations(tables["line_obs"], *rho_range)
    rep["referential_integrity"] = referential_integrity(tables["line_obs"], tables["static_lines"], tables["observations"])
    # expected game_over_step nulls are legitimate (censored episodes) -> not an error
    rep["nulls"].get("episodes", {}).pop("game_over_step", None)
    rep["nulls"] = {k: v for k, v in rep["nulls"].items() if v}
    rep["passed"] = (not rep["schema_issues"] and not rep["nulls"] and not any(rep["duplicates"].values())
                     and not any(rep["timestamps"].values()) and rep["rho_range_violations"] == 0
                     and not any(rep["referential_integrity"].values()))
    return rep
