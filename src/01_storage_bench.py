import json, time
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
PQ_DIR = ROOT / "data/parquet"
OUT = ROOT / "outputs/metrics"
OUT.mkdir(parents=True, exist_ok=True)

N = 300_000
rng = np.random.default_rng(42)
base_ts = np.arange(N, dtype=np.int64) * 2 + 1_765_000_000

ip_pool = np.array([f"10.0.{i}.{j}" for i in range(10) for j in range(1, 254)])
src_ips = rng.choice(ip_pool, size=N)
dst_ports = rng.choice([22, 53, 80, 443, 8080, 3389], size=N, p=[0.05, 0.15, 0.25, 0.45, 0.08, 0.02])
bytes_sent = rng.lognormal(mean=7.2, sigma=0.9, size=N).round(0).astype(np.int64)
is_anom = np.zeros(N, dtype=np.int8)

anom_idx = rng.choice(N, size=3_000, replace=False)
bytes_sent[anom_idx] *= 25
dst_ports[anom_idx] = 4444
is_anom[anom_idx] = 1

df = pd.DataFrame({
    "ts": base_ts,
    "src_ip": src_ips,
    "dst_port": dst_ports,
    "bytes_sent": bytes_sent,
    "proto": rng.choice(["TCP", "UDP"], size=N, p=[0.75, 0.25]),
    "label": is_anom,
})

csv_path = RAW / "netlogs.csv"
jsonl_path = RAW / "netlogs.jsonl"

t0 = time.perf_counter()
df.to_csv(csv_path, index=False)
csv_write = time.perf_counter() - t0

t0 = time.perf_counter()
df.to_json(jsonl_path, orient="records", lines=True)
jsonl_write = time.perf_counter() - t0

table = pa.Table.from_pandas(df, preserve_index=False)
df_sorted = df.sort_values(["src_ip", "ts"]).reset_index(drop=True)
table_sorted = pa.Table.from_pandas(df_sorted, preserve_index=False)

REPEATS = 5
results = []

def stats_ms(vals):
    arr = np.array(vals, dtype=np.float64) * 1000.0
    med = float(np.median(arr))
    q75, q25 = np.percentile(arr, [75, 25])
    return round(med, 2), round(float(q75 - q25), 2)

def bench_file(name, path, write_s, codec=None):
    reads = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        if codec:
            _ = pq.read_table(path)
        elif name == "CSV":
            _ = pd.read_csv(path)
        else:
            _ = pd.read_json(path, lines=True)
        reads.append(time.perf_counter() - t0)
    med_read, iqr_read = stats_ms(reads)

    med_proj, iqr_proj = None, None
    if codec:
        projs = []
        for _ in range(REPEATS):
            t0 = time.perf_counter()
            _ = pq.read_table(path, columns=["ts", "src_ip", "dst_port", "bytes_sent"])
            projs.append(time.perf_counter() - t0)
        med_proj, iqr_proj = stats_ms(projs)

    results.append({
        "format": name,
        "size_mb": round(path.stat().st_size / (1024**2), 2),
        "write_s": round(write_s, 3),
        "full_read_median_ms": med_read,
        "full_read_iqr_ms": iqr_read,
        "proj_read_median_ms": med_proj,
        "proj_read_iqr_ms": iqr_proj,
    })

bench_file("CSV", csv_path, csv_write)
bench_file("JSONL", jsonl_path, jsonl_write)

for codec in ["snappy", "zstd"]:
    p = PQ_DIR / f"netlogs_{codec}.parquet"
    t0 = time.perf_counter()
    pq.write_table(table, p, compression=codec, row_group_size=50_000)
    w_s = time.perf_counter() - t0
    bench_file(f"Parquet-{codec.upper()}", p, w_s, codec=codec)

p_unsorted = PQ_DIR / "netlogs_zstd_unsorted.parquet"
t0 = time.perf_counter()
pq.write_table(table, p_unsorted, compression="zstd", row_group_size=50_000)
bench_file("Parquet-ZSTD-Unsorted", p_unsorted, time.perf_counter() - t0, codec="zstd")

p_sorted = PQ_DIR / "netlogs_zstd_sorted.parquet"
t0 = time.perf_counter()
pq.write_table(table_sorted, p_sorted, compression="zstd", row_group_size=50_000)
bench_file("Parquet-ZSTD-Sorted", p_sorted, time.perf_counter() - t0, codec="zstd")

(OUT / "storage_bench_v2.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
print(json.dumps(results, indent=2))
