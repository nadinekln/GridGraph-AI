"""Spark Structured Streaming consumer: event-time windows + watermark over observation events.
The SAME transformation runs on a Kafka source (production) or a JSON-files source (broker-free dev/test)."""
from __future__ import annotations
from pathlib import Path
from typing import Dict, Any
from pyspark.sql import functions as F, types as T

SCHEMA = T.StructType([T.StructField("obs_id", T.LongType()), T.StructField("episode_id", T.LongType()), T.StructField("step", T.LongType()),
    T.StructField("timestamp", T.StringType()), T.StructField("g_rho_max", T.DoubleType()), T.StructField("g_rho_mean", T.DoubleType()),
    T.StructField("g_n_near_limit", T.LongType()), T.StructField("g_n_overload", T.LongType()), T.StructField("g_n_lines_out", T.LongType()),
    T.StructField("g_load_p", T.DoubleType()), T.StructField("g_gen_p", T.DoubleType()), T.StructField("_corrupt_record", T.StringType())])

def read_stream(spark, source: str, location: str, topic: str = "gridgraph.observations"):
    if source == "kafka":   # requires spark-sql-kafka package + broker
        raw = spark.readStream.format("kafka").option("kafka.bootstrap.servers", location).option("subscribe", topic).option("failOnDataLoss", "false").load()
        return raw.select(F.from_json(F.col("value").cast("string"), SCHEMA).alias("e"), F.col("value").cast("string").alias("_raw"))\
                  .select("e.*", "_raw")
    return spark.readStream.schema(SCHEMA).option("mode", "PERMISSIVE").option("columnNameOfCorruptRecord", "_corrupt_record").json(location)

def transform(events, window: str = "1 hour", watermark: str = "10 minutes"):
    """Returns (windowed aggregate DF, malformed-count DF)."""
    ok = events.filter(F.col("_corrupt_record").isNull() & F.col("obs_id").isNotNull()).withColumn("event_time", F.to_timestamp("timestamp")).filter(F.col("event_time").isNotNull())
    agg = (ok.withWatermark("event_time", watermark).groupBy(F.window("event_time", window), "episode_id")
           .agg(F.count("*").alias("n_obs"), F.max("g_rho_max").alias("max_rho"), F.avg("g_rho_mean").alias("mean_rho"),
                F.max("g_n_near_limit").alias("max_near_limit"), F.max("g_n_lines_out").alias("max_lines_out")))
    bad = events.filter(F.col("_corrupt_record").isNotNull()).groupBy().count().withColumnRenamed("count", "malformed")
    return agg, bad
