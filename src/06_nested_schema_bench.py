import json, time
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
PQ_DIR = ROOT / "data/parquet"
OUT = ROOT / "outputs/metrics"
OUT.mkdir(parents=True, exist_ok=True)

FLAT_PATH = PQ_DIR / "netlogs_zstd_sorted.parquet"
NESTED_PATH = PQ_DIR / "netlogs_zstd_nested.parquet"

if not FLAT_PATH.exists():
    raise FileNotFoundError(f"Missing baseline file: {FLAT_PATH}. Run 01_storage_bench.py first.")

flat_tbl = pq.read_table(FLAT_PATH)
n = flat_tbl.num_rows
rng = np.random.default_rng(42)

tag_vocab = ["prod", "edge", "tls", "dns", "internal", "alert"]
flag_vocab = ["syn", "ack", "ecn", "frag", "retrans"]

tags_col = [
    [tag_vocab[i] for i in rng.choice(len(tag_vocab), size=int(rng.integers(1, 4)), replace=False)]
    for _ in range(n)
]
flags_col = [
    [flag_vocab[i] for i in rng.choice(len(flag_vocab), size=int(rng.integers(0, 3)), replace=False)]
    for _ in range(n)
]

nested_schema = flat_tbl.schema.append(pa.field("tags", pa.list_(pa.string()))).append(
    pa.field("flags", pa.list_(pa.string()))
)
nested_tbl = flat_tbl.append_column("tags", pa.array(tags_col, type=pa.list_(pa.string()))).append_column(
    "flags", pa.array(flags_col, type=pa.list_(pa.string()))
)
nested_tbl = nested_tbl.cast(nested_schema)

REPEATS = 5

def stats_ms(vals):
    arr = np.array(vals, dtype=np.float64) * 1000.0
    med = float(np.median(arr))
    q75, q25 = np.percentile(arr, [75, 25])
    return round(med, 2), round(float(q75 - q25), 2)

# Write nested Parquet-ZSTD (same row group size as v2)
write_runs = []
for _ in range(REPEATS):
    t0 = time.perf_counter()
    pq.write_table(nested_tbl, NESTED_PATH, compression="zstd", row_group_size=50_000)
    write_runs.append(time.perf_counter() - t0)

# Flat baseline read timings (5 runs)
flat_reads = []
for _ in range(REPEATS):
    t0 = time.perf_counter()
    _ = pq.read_table(FLAT_PATH)
    flat_reads.append(time.perf_counter() - t0)

# Nested read timings (5 runs)
nested_reads = []
for _ in range(REPEATS):
    t0 = time.perf_counter()
    _ = pq.read_table(NESTED_PATH)
    nested_reads.append(time.perf_counter() - t0)

# Nested projection (flat telemetry only, skipping list columns)
nested_proj_reads = []
for _ in range(REPEATS):
    t0 = time.perf_counter()
    _ = pq.read_table(NESTED_PATH, columns=flat_tbl.column_names)
    nested_proj_reads.append(time.perf_counter() - t0)

flat_mb = round(FLAT_PATH.stat().st_size / (1024**2), 2)
nested_mb = round(NESTED_PATH.stat().st_size / (1024**2), 2)

flat_med, flat_iqr = stats_ms(flat_reads)
nested_med, nested_iqr = stats_ms(nested_reads)
proj_med, proj_iqr = stats_ms(nested_proj_reads)
write_med, write_iqr = stats_ms(write_runs)

report = {
    "rows": n,
    "row_group_size": 50_000,
    "repeats": REPEATS,
    "flat_zstd_sorted": {
        "file": FLAT_PATH.name,
        "columns": len(flat_tbl.column_names),
        "size_mb": flat_mb,
        "full_read_median_ms": flat_med,
        "full_read_iqr_ms": flat_iqr,
    },
    "nested_zstd": {
        "file": NESTED_PATH.name,
        "columns": len(nested_tbl.column_names),
        "added_list_columns": ["tags", "flags"],
        "size_mb": nested_mb,
        "write_median_ms": write_med,
        "write_iqr_ms": write_iqr,
        "full_read_median_ms": nested_med,
        "full_read_iqr_ms": nested_iqr,
        "proj_flat_read_median_ms": proj_med,
        "proj_flat_read_iqr_ms": proj_iqr,
    },
    "deltas": {
        "size_diff_mb": round(nested_mb - flat_mb, 2),
        "size_change_pct": round(((nested_mb - flat_mb) / flat_mb) * 100.0, 2) if flat_mb else 0.0,
        "full_read_change_pct": round(((nested_med - flat_med) / flat_med) * 100.0, 2) if flat_med else 0.0,
    },
}

(OUT / "schema_sensitivity_nested.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps(report, indent=2))
