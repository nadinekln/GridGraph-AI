import json, pytest
from gridgraph.streaming.producer import FileEventProducer

def test_file_producer_atomic_and_corruption(tmp_path):
    p = FileEventProducer(tmp_path); ev = [{"obs_id": i} for i in range(10)]; f = p.send_batch(ev, corrupt_every=5)
    lines = f.read_text().splitlines(); assert len(lines) == 10 and not list(tmp_path.glob("*.tmp"))
    bad = 0
    for l in lines:
        try: json.loads(l)
        except json.JSONDecodeError: bad += 1
    assert bad == 2

def test_spark_window_aggregation(tmp_path):
    pytest.importorskip("pyspark")
    from gridgraph.preprocessing.spark_pipeline import get_spark
    from gridgraph.streaming.spark_stream import read_stream, transform
    spark = get_spark({"spark": {"master": "local[1]", "driver_memory": "512m", "shuffle_partitions": 1}}); prod = FileEventProducer(tmp_path / "in")
    ev = [{"obs_id": i, "episode_id": 0, "step": i, "timestamp": f"2050-02-14T0{i // 12}:{(i % 12) * 5:02d}:00", "g_rho_max": 0.1 * i, "g_rho_mean": .1, "g_n_near_limit": 0, "g_n_overload": 0, "g_n_lines_out": 0, "g_load_p": 1.0, "g_gen_p": 1.0} for i in range(36)]
    prod.send_batch(ev, corrupt_every=10)
    agg, _ = transform(read_stream(spark, "files", str(tmp_path / "in")))
    q = agg.writeStream.outputMode("append").format("parquet").option("path", str(tmp_path / "o")).option("checkpointLocation", str(tmp_path / "c")).trigger(availableNow=True).start(); q.awaitTermination()
    import pandas as pd; d = pd.read_parquet(tmp_path / "o")
    # 3 malformed lines dropped (indices 9,19,29). In append mode with a watermark the LAST window (hour 2) stays open
    # until the watermark passes its end, so only the two closed windows are emitted: 11 + 11 valid events.
    assert len(d) == 2 and d.n_obs.sum() == 22
    spark.stop()
