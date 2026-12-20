"""Event producers that replay REAL observations (gold tables) as a stream.
KafkaEventProducer needs a running broker (optional); FileEventProducer is a broker-free development substitute."""
from __future__ import annotations
import json, time
from pathlib import Path
from typing import Iterator, Dict, Any
import pandas as pd
from gridgraph.utils.config import get_logger
log = get_logger("producer")
COLS = ["obs_id", "episode_id", "step", "timestamp", "g_rho_max", "g_rho_mean", "g_n_near_limit", "g_n_overload", "g_n_lines_out", "g_load_p", "g_gen_p"]

def iter_events(gold: Path, limit: int | None = None) -> Iterator[Dict[str, Any]]:
    """Observations ordered by event time. NOTE: no label is included in the stream (no leakage)."""
    lab = pd.read_parquet(gold / "obs_labels", columns=["obs_id", "episode_id", "step", "timestamp"]); gf = pd.read_parquet(gold / "global_features")
    df = lab.merge(gf, on="obs_id").sort_values(["timestamp", "episode_id"])[COLS]
    if limit: df = df.head(limit)
    for r in df.itertuples(index=False):
        d = r._asdict(); d["timestamp"] = pd.Timestamp(d["timestamp"]).isoformat(); yield {k: (float(v) if isinstance(v, float) else int(v) if hasattr(v, "item") and not isinstance(v, str) and k != "timestamp" else v) for k, v in d.items()}

class FileEventProducer:
    def __init__(self, out_dir: Path): self.out = Path(out_dir); self.out.mkdir(parents=True, exist_ok=True); self.n = 0
    def send_batch(self, events: list, corrupt_every: int = 0) -> Path:
        p = self.out / f"batch_{self.n:05d}.json"; self.n += 1
        with open(p.with_suffix(".tmp"), "w") as fh:
            for i, e in enumerate(events):
                fh.write(("{not-json" if corrupt_every and i % corrupt_every == corrupt_every - 1 else json.dumps(e)) + "\n")
        p.with_suffix(".tmp").rename(p); return p   # atomic rename: readers never see partial files

class KafkaEventProducer:
    """Fault handling: acks=all, bounded retries with exponential back-off, failures collected in `dead_letters`."""
    def __init__(self, bootstrap: str = "localhost:9092", topic: str = "gridgraph.observations", retries: int = 5):
        from kafka import KafkaProducer
        self.topic = topic; self.dead_letters: list = []
        self.p = KafkaProducer(bootstrap_servers=bootstrap, acks="all", retries=retries, linger_ms=20, value_serializer=lambda v: json.dumps(v).encode(), key_serializer=lambda k: str(k).encode())
    def send(self, e: Dict[str, Any], attempts: int = 4) -> bool:
        for a in range(attempts):
            try: self.p.send(self.topic, key=e["episode_id"], value=e).get(timeout=10); return True
            except Exception as ex:
                log.warning("send failed (%s), attempt %d/%d", ex, a + 1, attempts); time.sleep(0.2 * 2 ** a)
        self.dead_letters.append(e); return False
    def run(self, events, rate: float = 0.0):
        ok = 0
        for e in events:
            ok += self.send(e); time.sleep(1 / rate) if rate else None
        self.p.flush(); return ok, len(self.dead_letters)
