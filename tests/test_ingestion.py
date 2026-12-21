import pandas as pd, pytest
from gridgraph.data_quality.checks import check_schema, null_report, duplicate_count, timestamp_issues, referential_integrity, range_violations
from gridgraph.ingestion.loaders import load_table, MissingDataError

def test_schema_ok(tiny_tables):
    assert check_schema(tiny_tables["line_obs"], "line_obs") == []

def test_schema_detects_missing_and_bad_dtype(tiny_tables):
    df = tiny_tables["line_obs"].drop(columns=["rho"]); assert any("missing column rho" in s for s in check_schema(df, "line_obs"))
    df = tiny_tables["line_obs"].assign(status="x"); assert any("status" in s for s in check_schema(df, "line_obs"))

def test_nulls_and_duplicates(tiny_tables):
    df = tiny_tables["line_obs"].copy(); df.loc[0, "rho"] = None
    assert null_report(df) == {"rho": 1}
    assert duplicate_count(pd.concat([df, df.iloc[[1]]]), "line_obs") == 1

def test_timestamp_issues(tiny_tables):
    o = tiny_tables["observations"].copy(); assert timestamp_issues(o) == {"unparsable": 0, "non_monotonic": 0}
    o.loc[2, "timestamp"] = o.loc[0, "timestamp"]; assert timestamp_issues(o)["non_monotonic"] == 1
    o.loc[1, "timestamp"] = "garbage"; assert timestamp_issues(o)["unparsable"] == 1

def test_integrity_and_range(tiny_tables):
    lo = tiny_tables["line_obs"].copy(); lo.loc[0, "line_id"] = 99; lo.loc[1, "rho"] = 500
    r = referential_integrity(lo, tiny_tables["static_lines"], tiny_tables["observations"])
    assert r["unknown_line_ids"] == 1 and range_violations(lo, 0, 50) == 1

def test_loader_missing_file_message(tmp_path):
    with pytest.raises(MissingDataError, match="download_data"):
        load_table(tmp_path, "line_obs")
