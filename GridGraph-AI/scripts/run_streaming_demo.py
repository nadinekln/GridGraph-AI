#!/usr/bin/env python
"""Streaming extension (OPTIONAL). Replays real gold observations as an event stream and aggregates them
with Spark Structured Streaming in 1-hour event-time windows.
  --source files  (default) broker-free: JSON micro-batches in a directory; fully runnable anywhere.
  --source kafka  needs a Kafka broker (docker compose up kafka) and the spark-sql-kafka package."""
import _bootstrap, argparse, json, shutil, sys, tempfile, time
from pathlib import Path
from gridgraph.utils.config import all_configs, path, get_logger
log = get_logger("streaming")

def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--source", choices=["files", "kafka"], default="files"); ap.add_argument("--n-events", type=int, default=3000)
    ap.add_argument("--bootstrap", default="localhost:9092"); a = ap.parse_args(); c = all_configs(); cfg = c["config"]; gold = path(cfg, "data_gold")
    from gridgraph.streaming.producer import iter_events, FileEventProducer, KafkaEventProducer
    from gridgraph.streaming.spark_stream import read_stream, transform
    from gridgraph.preprocessing.spark_pipeline import get_spark
    if not (gold / "obs_labels").exists(): log.error("gold data missing: run scripts/preprocess_data.py"); return 2
    events = list(iter_events(gold, a.n_events)); out = path(cfg, "results") / "streaming_demo"; shutil.rmtree(out, ignore_errors=True); out.mkdir(parents=True)
    spark = get_spark(cfg); spark.conf.set("spark.sql.streaming.schemaInference", "false")
    if a.source == "kafka":
        try: prod = KafkaEventProducer(a.bootstrap)
        except Exception as e: log.error("Kafka broker unreachable at %s (%s). Use --source files or start Kafka.", a.bootstrap, e); return 3
        ok, dead = prod.run(events); log.info("kafka produced %d, dead letters %d", ok, dead); loc = a.bootstrap
    else:
        tmp = Path(tempfile.mkdtemp()); prod = FileEventProducer(tmp / "in"); n = 4; k = len(events) // n
        for i in range(n): prod.send_batch(events[i * k:(i + 1) * k], corrupt_every=500 if i == 1 else 0)   # inject malformed lines in batch 1 (fault handling)
        loc = str(tmp / "in")
    t0 = time.perf_counter(); stream = read_stream(spark, a.source, loc); agg, bad = transform(stream)
    q = agg.writeStream.outputMode("append").format("parquet").option("path", str(out / "windows")).option("checkpointLocation", str(tmp / "ckpt")).trigger(availableNow=True).start()
    q2 = stream.filter("_corrupt_record is not null").writeStream.format("parquet").option("path", str(out / "dead_letter")).option("checkpointLocation", str(tmp / "ckpt2")).trigger(availableNow=True).start()
    q.awaitTermination(); q2.awaitTermination(); dt = time.perf_counter() - t0
    import pandas as pd
    w = pd.read_parquet(out / "windows"); dl = spark.read.parquet(str(out / "dead_letter")).count() if (out / "dead_letter").exists() else 0
    m = {"source": a.source, "events_sent": len(events), "window_rows": len(w), "malformed_routed_to_dead_letter": dl, "seconds": dt, "events_per_second": len(events) / dt}
    (path(cfg, "results") / "streaming_metrics.json").write_text(json.dumps(m, indent=1)); log.info("streaming result: %s", m); print(w.head()); spark.stop(); return 0
if __name__ == "__main__":
    sys.exit(main())
