from pathlib import Path
import time
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
PQ_PATH = ROOT / "data/parquet/netlogs_zstd.parquet"
FEAT_PATH = ROOT / "data/parquet/netlogs_features.parquet"

t0 = time.perf_counter()
df = pl.read_parquet(PQ_PATH)
df = (
    df.sort(["src_ip", "ts"])
    .with_columns([
        (pl.col("ts") - pl.col("ts").shift(1).over("src_ip")).fill_null(0).alias("dt_ip"),
        pl.col("bytes_sent").mean().over("src_ip").alias("ip_mean_bytes"),
        pl.col("bytes_sent").std().over("src_ip").fill_null(0).alias("ip_std_bytes"),
        pl.col("dst_port").n_unique().over("src_ip").alias("ip_uniq_ports"),
    ])
    .with_columns([
        (pl.col("bytes_sent") / (pl.col("dt_ip") + 1)).alias("byte_rate"),
    ])
)
df.write_parquet(FEAT_PATH, compression="zstd", row_group_size=50_000)
elapsed = time.perf_counter() - t0
print(f"Saved: {FEAT_PATH} | shape={df.shape} | elapsed={elapsed:.3f}s")
