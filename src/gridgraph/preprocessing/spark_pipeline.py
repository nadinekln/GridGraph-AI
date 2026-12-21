"""PySpark medallion pipeline: raw -> bronze -> silver -> gold (all Parquet).

bronze : raw tables ingested as-is + ingestion metadata (_ingest_ts, _source).
silver : typed, de-duplicated, validated tables; invalid rows go to quarantine; a
         data-quality report (JSON) is written.
gold   : model-ready tables: labelled observations with episode-grouped splits,
         per-substation node features (distributed joins + aggregations), per-line
         edge features, global features.
"""
from __future__ import annotations
import json, resource, time
from pathlib import Path
from typing import Dict, Any
import numpy as np, pandas as pd
from gridgraph.utils.config import get_logger, path
from gridgraph.ingestion.schema import TABLES_CSV, TABLES_PARQUET, KEYS

log = get_logger("spark")


def get_spark(cfg: Dict[str, Any]):
    from pyspark.sql import SparkSession
    s = cfg["spark"]
    spark = (SparkSession.builder.appName("GridGraphAI").master(s["master"])
             .config("spark.driver.memory", s["driver_memory"])
             .config("spark.sql.shuffle.partitions", s["shuffle_partitions"])
             .config("spark.ui.enabled", "false").config("spark.ui.showConsoleProgress", "false").config("spark.sql.session.timeZone", "UTC")
             .getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def _rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def bronze(spark, raw: Path, out: Path, metrics: Dict) -> None:
    from pyspark.sql import functions as F
    for t in TABLES_CSV + TABLES_PARQUET:
        s = time.perf_counter()
        if t in TABLES_CSV:
            df = spark.read.csv(str(raw / f"{t}.csv"), header=True, inferSchema=True)
        else:
            df = spark.read.parquet(str(raw / f"{t}.parquet"))
        df = df.withColumn("_ingest_ts", F.current_timestamp()).withColumn("_source", F.lit(f"{t}"))
        df.write.mode("overwrite").parquet(str(out / t))
        n = spark.read.parquet(str(out / t)).count(); dt = time.perf_counter() - s
        metrics["bronze"][t] = {"rows": n, "seconds": dt, "rows_per_sec": n / dt}
        log.info("bronze %-20s %9d rows %6.1fs", t, n, dt)


def silver(spark, bronze_dir: Path, out: Path, qcfg: Dict, metrics: Dict) -> Dict:
    from pyspark.sql import functions as F
    report: Dict[str, Any] = {"tables": {}}
    lo, hi = qcfg["rho_range"]
    for t in TABLES_CSV + TABLES_PARQUET:
        s = time.perf_counter()
        df = spark.read.parquet(str(bronze_dir / t)).drop("_ingest_ts", "_source")
        n_in = df.count()
        key = KEYS.get(t)
        keycols = key or []
        null_counts = df.select([F.sum(F.col(c).isNull().cast("int")).alias(c) for c in df.columns]).collect()[0].asDict()
        null_counts = {k: int(v or 0) for k, v in null_counts.items() if v}
        if t == "episodes":  # censored episodes legitimately have no game_over_step
            null_counts.pop("game_over_step", None)
        if t == "observations":
            df = df.withColumn("timestamp", F.to_timestamp("timestamp"))
        bad = F.lit(False)
        for c in keycols:
            bad = bad | F.col(c).isNull()
        if t == "line_obs":
            bad = bad | F.col("rho").isNull() | (F.col("rho") < lo) | (F.col("rho") > hi) | (~F.col("status").isin(0, 1))
        if t == "observations":
            bad = bad | F.col("timestamp").isNull()
        quarantine = df.filter(bad); good = df.filter(~bad)
        n_bad = quarantine.count()
        good = good.dropDuplicates(keycols) if keycols else good.dropDuplicates()
        good.write.mode("overwrite").parquet(str(out / t))
        if n_bad:
            quarantine.write.mode("overwrite").parquet(str(out / f"_quarantine_{t}"))
        n_out = spark.read.parquet(str(out / t)).count()
        report["tables"][t] = {"rows_in": n_in, "rows_out": n_out, "quarantined": n_bad,
                               "duplicates_removed": n_in - n_bad - n_out, "null_counts": null_counts}
        metrics["silver"][t] = {"seconds": time.perf_counter() - s}
        log.info("silver %-20s in=%d out=%d quarantined=%d", t, n_in, n_out, n_bad)
    # timestamp monotonicity per episode
    from pyspark.sql.window import Window
    o = spark.read.parquet(str(out / "observations"))
    w = Window.partitionBy("episode_id").orderBy("step")
    nonmono = o.withColumn("prev", F.lag("timestamp").over(w)).filter(F.col("prev").isNotNull() & (F.col("timestamp") <= F.col("prev"))).count()
    report["timestamp_non_monotonic"] = nonmono
    report["passed"] = all(v["quarantined"] == 0 and not v["null_counts"] and v["duplicates_removed"] == 0
                           for v in report["tables"].values()) and nonmono == 0
    return report


def _assign_splits(episodes: pd.DataFrame, events: pd.DataFrame, scfg: Dict, seed: int, held_frac: float = 0.3) -> pd.DataFrame:
    """Episode-grouped splits. `split`: random grouped split; `split_unseen`: unseen-contingency split."""
    rng = np.random.default_rng(seed)
    ids = episodes["episode_id"].to_numpy().copy(); rng.shuffle(ids)
    n = len(ids); ntr = int(scfg["train"] * n); nva = int(scfg["val"] * n)
    sp = {e: "train" for e in ids[:ntr]}; sp.update({e: "val" for e in ids[ntr:ntr + nva]}); sp.update({e: "test" for e in ids[ntr + nva:]})
    out = pd.DataFrame({"episode_id": episodes["episode_id"], "split": episodes["episode_id"].map(sp)})
    inj = events[events.event_type == "LINE_DISCONNECTION_INJECTED"].groupby("episode_id")["line_id"].apply(set)
    all_lines = sorted(set().union(*inj.values)) if len(inj) else []
    held = set(rng.choice(all_lines, size=int(held_frac * len(all_lines)), replace=False).tolist()) if all_lines else set()
    u = {}
    for e in episodes["episode_id"]:
        L = inj.get(e, set())
        if not L: u[e] = "train" if rng.random() < 0.75 else "val"
        elif L <= held: u[e] = "test"
        elif L & held: u[e] = "drop"
        else: u[e] = "train" if rng.random() < 0.75 else "val"
    out["split_unseen"] = out["episode_id"].map(u)
    return out


def gold(spark, silver_dir: Path, out: Path, dcfg: Dict, seed: int, metrics: Dict) -> None:
    from pyspark.sql import functions as F
    s0 = time.perf_counter()
    rd = lambda t: spark.read.parquet(str(silver_dir / t))
    H = dcfg["task"]["horizon_steps"]
    obs, ep, lines = rd("observations"), rd("episodes"), rd("static_lines")
    # ---- labels (time-to-failure) -------------------------------------------------
    lab = (obs.join(ep.select("episode_id", "game_over_step", "n_steps_played"), "episode_id")
           .withColumn("ttf", F.col("game_over_step") - F.col("step"))
           .withColumn("steps_left", F.col("n_steps_played") - F.col("step"))
           # censored: no game over and fewer than H steps left -> outcome unknown -> drop
           .filter(F.col("game_over_step").isNotNull() | (F.col("steps_left") >= H))
           .withColumn("y", F.when(F.col("ttf").isNotNull() & (F.col("ttf") <= H), 1).otherwise(0).cast("int")))
    spl = _assign_splits(ep.toPandas(), rd("events").toPandas(), dcfg["split"], seed)
    lab = lab.join(spark.createDataFrame(spl), "episode_id")
    lab.select("obs_id", "episode_id", "step", "timestamp", "ttf", "y", "split", "split_unseen") \
       .write.mode("overwrite").parquet(str(out / "obs_labels"))
    keep = spark.read.parquet(str(out / "obs_labels")).select("obs_id")
    # ---- line (edge) features -----------------------------------------------------
    lo = rd("line_obs").join(keep, "obs_id").join(lines.select("line_id", "sub_or", "sub_ex"), "line_id")
    lo.write.mode("overwrite").parquet(str(out / "line_features"))
    lo = spark.read.parquet(str(out / "line_features"))
    # ---- node (substation) features: distributed joins + aggregations ---------------
    ends = (lo.select("obs_id", F.col("sub_or").alias("sub_id"), "rho", "status", "p_or", "q_or", "a_or", "timestep_overflow", F.col("v_or").alias("v"))
            .unionByName(lo.select("obs_id", F.col("sub_ex").alias("sub_id"), "rho", "status", "p_or", "q_or", "a_or", "timestep_overflow", F.lit(None).cast("float").alias("v"))))
    la = ends.groupBy("obs_id", "sub_id").agg(
        F.sum("status").alias("n_lines_in_service"), (F.count("*") - F.sum("status")).alias("n_lines_out"),
        F.max("rho").alias("rho_max"), F.avg("rho").alias("rho_mean"),
        F.sum(F.abs("p_or")).alias("flow_p_abs"), F.sum(F.abs("q_or")).alias("flow_q_abs"),
        F.sum("a_or").alias("flow_a_sum"), F.sum((F.col("timestep_overflow") > 0).cast("int")).alias("n_overflow"),
        F.avg("v").alias("v_line_mean"), F.count("*").alias("n_lines"))
    ld = rd("load_obs").join(keep, "obs_id").join(rd("static_loads").select("load_id", "sub_id"), "load_id") \
        .groupBy("obs_id", "sub_id").agg(F.sum("p").alias("load_p"), F.sum("q").alias("load_q"), F.avg("v").alias("v_load"), F.count("*").alias("n_loads"))
    ge = rd("gen_obs").join(keep, "obs_id").join(rd("static_gens").select("gen_id", "sub_id"), "gen_id") \
        .groupBy("obs_id", "sub_id").agg(F.sum("p").alias("gen_p"), F.sum("q").alias("gen_q"), F.avg("v").alias("v_gen"), F.count("*").alias("n_gens"))
    st = rd("storage_obs").join(keep, "obs_id").join(rd("static_storage").select("storage_id", "sub_id"), "storage_id") \
        .groupBy("obs_id", "sub_id").agg(F.sum("p").alias("storage_p"))
    grid = keep.crossJoin(rd("static_substations").select("sub_id"))
    nf = grid
    for part in (la, ld, ge, st):
        nf = nf.join(part, ["obs_id", "sub_id"], "left")
    # v_mean: average of the available voltage readings (line origin / loads / generators)
    nf = nf.withColumn("v_mean", (F.coalesce("v_line_mean", F.lit(0.0)) + F.coalesce("v_load", F.lit(0.0)) + F.coalesce("v_gen", F.lit(0.0))) /
                       F.greatest(F.lit(1), F.col("v_line_mean").isNotNull().cast("int") + F.col("v_load").isNotNull().cast("int") + F.col("v_gen").isNotNull().cast("int")))
    nf = nf.drop("v_line_mean", "v_load", "v_gen").fillna(0)
    nf.write.mode("overwrite").parquet(str(out / "node_features"))
    # ---- global features ----------------------------------------------------------
    gf = lo.groupBy("obs_id").agg(F.sum(1 - F.col("status")).alias("g_n_lines_out"), F.max("rho").alias("g_rho_max"),
         F.avg("rho").alias("g_rho_mean"), F.sum((F.col("rho") >= 0.9).cast("int")).alias("g_n_near_limit"),
         F.sum((F.col("rho") >= 1.0).cast("int")).alias("g_n_overload"), F.sum(F.abs("p_or")).alias("g_flow_abs"))
    gen = rd("gen_obs").join(keep, "obs_id").groupBy("obs_id").agg(F.sum("p").alias("g_gen_p"))
    lod = rd("load_obs").join(keep, "obs_id").groupBy("obs_id").agg(F.sum("p").alias("g_load_p"))
    gf.join(gen, "obs_id").join(lod, "obs_id").write.mode("overwrite").parquet(str(out / "global_features"))
    metrics["gold"] = {"seconds": time.perf_counter() - s0}


def run(cfg: Dict, dcfg: Dict, stages=("bronze", "silver", "gold")) -> Dict:
    raw, b, s, g = (path(cfg, k) for k in ("data_raw", "data_bronze", "data_silver", "data_gold"))
    spark = get_spark(cfg)
    metrics: Dict[str, Any] = {"bronze": {}, "silver": {}, "spark_master": cfg["spark"]["master"]}
    t0 = time.perf_counter()
    if "bronze" in stages: bronze(spark, raw, b, metrics)
    if "silver" in stages:
        rep = silver(spark, b, s, dcfg["quality"], metrics)
        (path(cfg, "results") / "data_quality_silver.json").write_text(json.dumps(rep, indent=2))
        metrics["silver_quality_passed"] = rep["passed"]
    if "gold" in stages: gold(spark, s, g, dcfg, cfg["seed"], metrics)
    metrics["total_seconds"] = time.perf_counter() - t0
    metrics["python_peak_rss_mb"] = _rss_mb()
    tot = sum(v["rows"] for v in metrics["bronze"].values()) if metrics["bronze"] else 0
    metrics["ingest_total_rows"] = tot
    if tot and "bronze" in stages:
        metrics["ingest_rows_per_sec"] = tot / sum(v["seconds"] for v in metrics["bronze"].values())
    (path(cfg, "results") / "spark_pipeline_metrics.json").write_text(json.dumps(metrics, indent=2))
    spark.stop(); return metrics
