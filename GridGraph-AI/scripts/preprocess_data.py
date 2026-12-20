#!/usr/bin/env python
"""Run the PySpark bronze -> silver -> gold pipeline."""
import _bootstrap, argparse, sys
from gridgraph.utils.config import all_configs, get_logger
log = get_logger("preprocess")
def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--stages", nargs="+", default=["bronze", "silver", "gold"])
    a = ap.parse_args(); c = all_configs()
    from gridgraph.preprocessing.spark_pipeline import run
    from gridgraph.ingestion.loaders import MissingDataError
    from gridgraph.utils.config import path
    if not (path(c["config"], "data_raw") / "observations.csv").exists():
        log.error("raw data missing: run `python scripts/download_data.py` first"); return 2
    m = run(c["config"], c["dataset"], tuple(a.stages))
    log.info("pipeline finished in %.1fs, silver quality passed: %s", m["total_seconds"], m.get("silver_quality_passed"))
    return 0
if __name__ == "__main__":
    sys.exit(main())
