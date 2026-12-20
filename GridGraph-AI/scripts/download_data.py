#!/usr/bin/env python
"""Obtain the data used by GridGraph AI.

  --source grid2op  (default) simulate raw tables from the official Grid2Op
                    `l2rpn_wcci_2022` environment (offline; bundled with the pip wheel).
  --source zenodo   download the L2RPN-WCCI-2022 Zenodo record (doi:10.5281/zenodo.13948340)
                    into data/raw/zenodo/ (requires access to zenodo.org) and write a
                    checksum manifest. NOTE: the Zenodo files are NOT consumed by the
                    default pipeline; see docs/dataset_documentation.md.
"""
import _bootstrap, argparse, hashlib, json, sys, urllib.request
from pathlib import Path
from gridgraph.utils.config import all_configs, path, get_logger, load_config

log = get_logger("download")

def md5(p: Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

def zenodo(dcfg) -> int:
    api = dcfg["source"]["zenodo_record_api"]
    out = Path(dcfg["source"]["zenodo_dir"]); out.mkdir(parents=True, exist_ok=True)
    try:
        meta = json.load(urllib.request.urlopen(api, timeout=30))
    except Exception as e:
        log.error("Cannot reach %s (%s).\nManual download: open https://doi.org/%s, download the files into %s, "
                  "then run `python scripts/validate_data.py --zenodo`.", api, e, dcfg["source"]["zenodo_doi"], out)
        return 2
    manifest = {"doi": dcfg["source"]["zenodo_doi"], "files": []}
    for f in meta.get("files", []):
        dst = out / f["key"]; url = f["links"]["self"]
        log.info("downloading %s (%.1f MB)", f["key"], f["size"] / 1e6)
        urllib.request.urlretrieve(url, dst)
        want = f.get("checksum", "").split(":")[-1]
        got = md5(dst)
        if want and want != got:
            log.error("checksum mismatch for %s", f["key"]); return 3
        manifest["files"].append({"name": f["key"], "size": f["size"], "md5": got})
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=2))
    log.info("done: %d files", len(manifest["files"])); return 0

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--source", choices=["grid2op", "zenodo"], default="grid2op")
    ap.add_argument("--mode", choices=["lite", "full"], default=None)
    a = ap.parse_args()
    cfgs = all_configs()
    if a.mode: cfgs["config"]["mode"] = a.mode
    if a.source == "zenodo":
        return zenodo(cfgs["dataset"])
    from gridgraph.ingestion.simulate import simulate
    s = simulate(cfgs["config"], cfgs["dataset"], path(cfgs["config"], "data_raw"), cfgs["config"]["seed"])
    log.info("simulation summary: %s", s); return 0

if __name__ == "__main__":
    sys.exit(main())
