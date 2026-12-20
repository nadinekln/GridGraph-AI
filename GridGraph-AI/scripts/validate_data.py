#!/usr/bin/env python
"""Validate raw tables (schema, nulls, duplicates, timestamps, ranges, referential integrity)."""
import _bootstrap, json, sys
from gridgraph.utils.config import all_configs, path, get_logger
from gridgraph.ingestion.loaders import load_all, MissingDataError
from gridgraph.data_quality.checks import validate_all

log = get_logger("validate")
def main() -> int:
    c = all_configs()
    try:
        t = load_all(path(c["config"], "data_raw"))
    except MissingDataError as e:
        log.error(str(e)); return 2
    rep = validate_all(t, tuple(c["dataset"]["quality"]["rho_range"]))
    out = path(c["config"], "results") / "data_validation_raw.json"
    out.write_text(json.dumps(rep, indent=2)); log.info("passed=%s -> %s", rep["passed"], out)
    return 0 if rep["passed"] else 1
if __name__ == "__main__":
    sys.exit(main())
