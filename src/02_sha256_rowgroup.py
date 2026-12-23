import hashlib, json, time
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pyarrow.compute as pc
from sklearn.ensemble import IsolationForest

ROOT = Path(__file__).resolve().parents[1]
PQ_PATH = ROOT / "data/parquet/netlogs_zstd_sorted.parquet"
TAMPERED_PATH = ROOT / "data/parquet/netlogs_zstd_tampered.parquet"
OUT = ROOT / "outputs/metrics"
OUT.mkdir(parents=True, exist_ok=True)

MONITORED_COLS = ["bytes_sent", "dst_port"]

def col_sha256(col_chunk) -> str:
    tbl = pa.table({"col": col_chunk})
    sink = pa.BufferOutputStream()
    with pa.ipc.new_stream(sink, tbl.schema) as writer:
        writer.write_table(tbl)
    return hashlib.sha256(sink.getvalue().to_pybytes()).hexdigest()

def table_sha256(tbl: pa.Table) -> str:
    sink = pa.BufferOutputStream()
    with pa.ipc.new_stream(sink, tbl.schema) as writer:
        writer.write_table(tbl)
    return hashlib.sha256(sink.getvalue().to_pybytes()).hexdigest()

def profile_row_groups(path: Path, rg_indices=None):
    pf = pq.ParquetFile(path)
    indices = list(range(pf.metadata.num_row_groups)) if rg_indices is None else list(rg_indices)
    entries = []
    read_ms = 0.0
    hash_ms = 0.0

    for i in indices:
        t0 = time.perf_counter()
        tbl = pf.read_row_group(i)
        t1 = time.perf_counter()

        col_hashes = {c: col_sha256(tbl[c]) for c in MONITORED_COLS if c in tbl.column_names}
        rg_digest = table_sha256(tbl)
        t2 = time.perf_counter()

        read_ms += (t1 - t0) * 1000.0
        hash_ms += (t2 - t1) * 1000.0

        entries.append({
            "rg": i,
            "rows": tbl.num_rows,
            "rg_sha256": rg_digest,
            "columns_sha256": col_hashes,
        })

    total_ms = read_ms + hash_ms
    return entries, {
        "row_groups_checked": len(indices),
        "read_decode_ms": round(read_ms, 2),
        "ipc_sha256_ms": round(hash_ms, 2),
        "total_ms": round(total_ms, 2),
        "crypto_share_pct": round((hash_ms / total_ms * 100.0) if total_ms > 0 else 0.0, 2),
    }

def detect_changes(entries, orig_by_rg):
    findings = []
    for t in entries:
        o = orig_by_rg[t["rg"]]
        rg_changed = o["rg_sha256"] != t["rg_sha256"]
        changed_cols = [
            c for c in MONITORED_COLS
            if o["columns_sha256"].get(c) != t["columns_sha256"].get(c)
        ]
        if rg_changed or changed_cols:
            findings.append({
                "rg": t["rg"],
                "rg_changed": rg_changed,
                "changed_columns": changed_cols,
            })
    return findings

# 1. Baseline manifest over sorted Parquet
orig_entries, orig_timing = profile_row_groups(PQ_PATH)
manifest = {
    "file": PQ_PATH.name,
    "monitored_columns": MONITORED_COLS,
    "timing_ms": orig_timing,
    "row_groups": orig_entries,
}
(OUT / "sha256_manifest_v4.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

# 2. Inject tamper into target_rg, bytes_sent column
pf = pq.ParquetFile(PQ_PATH)
target_rg = min(2, pf.metadata.num_row_groups - 1)
writer = pq.ParquetWriter(TAMPERED_PATH, pf.schema_arrow, compression="zstd")
for i in range(pf.metadata.num_row_groups):
    tbl = pf.read_row_group(i)
    if i == target_rg:
        arr = pc.add(tbl["bytes_sent"], 999_999)
        idx = tbl.schema.get_field_index("bytes_sent")
        tbl = tbl.set_column(idx, "bytes_sent", arr)
    writer.write_table(tbl)
writer.close()

# 3. Full verification (all row groups)
tampered_entries, full_verify_timing = profile_row_groups(TAMPERED_PATH)
orig_by_rg = {e["rg"]: e for e in orig_entries}
full_findings = detect_changes(tampered_entries, orig_by_rg)

# 4. Ablation A (v3): Per-RG IsolationForest fit_predict (fixed contamination=0.01)
pf_t = pq.ParquetFile(TAMPERED_PATH)
rg_anom_rates = []
for i in range(pf_t.metadata.num_row_groups):
    tbl = pf_t.read_row_group(i)
    X = np.column_stack([
        tbl["ts"].to_numpy(),
        tbl["dst_port"].to_numpy(),
        tbl["bytes_sent"].to_numpy(),
    ])
    clf = IsolationForest(n_estimators=100, contamination=0.01, random_state=42, n_jobs=-1)
    preds = (clf.fit_predict(X) == -1).astype(float)
    rg_anom_rates.append((i, float(preds.mean())))

rg_anom_rates_sorted = sorted(rg_anom_rates, key=lambda x: x[1], reverse=True)
top_k = max(1, min(2, pf_t.metadata.num_row_groups))
per_rg_rgs = sorted([rg for rg, _ in rg_anom_rates_sorted[:top_k]])

per_rg_entries, per_rg_timing = profile_row_groups(TAMPERED_PATH, rg_indices=per_rg_rgs)
per_rg_findings = detect_changes(per_rg_entries, orig_by_rg)

# 5. Ablation B (v4): Global IsolationForest decision_function score per RG
all_tbl = pq.read_table(TAMPERED_PATH, columns=["ts", "dst_port", "bytes_sent"])
X_all = np.column_stack([
    all_tbl["ts"].to_numpy(),
    all_tbl["dst_port"].to_numpy(),
    all_tbl["bytes_sent"].to_numpy(),
])
clf_global = IsolationForest(n_estimators=100, contamination=0.01, random_state=42, n_jobs=-1)
clf_global.fit(X_all)
anom_scores = -clf_global.decision_function(X_all)

offset = 0
rg_score_stats = []
for i in range(pf_t.metadata.num_row_groups):
    n_i = pf_t.metadata.row_group(i).num_rows
    seg = anom_scores[offset:offset + n_i]
    rg_score_stats.append({
        "rg": i,
        "mean_score": float(seg.mean()),
        "p99_score": float(np.percentile(seg, 99)),
    })
    offset += n_i

rg_score_stats_sorted = sorted(rg_score_stats, key=lambda x: x["mean_score"], reverse=True)
global_rgs = sorted([item["rg"] for item in rg_score_stats_sorted[:top_k]])

global_entries, global_timing = profile_row_groups(TAMPERED_PATH, rg_indices=global_rgs)
global_findings = detect_changes(global_entries, orig_by_rg)

full_ms = full_verify_timing["total_ms"]
per_rg_saved_pct = round(((full_ms - per_rg_timing["total_ms"]) / full_ms * 100.0) if full_ms > 0 else 0.0, 2)
global_saved_pct = round(((full_ms - global_timing["total_ms"]) / full_ms * 100.0) if full_ms > 0 else 0.0, 2)

report = {
    "manifest_timing_ms": orig_timing,
    "full_verify_timing_ms": full_verify_timing,
    "target_tampered_rg": target_rg,
    "target_tampered_col": "bytes_sent",
    "full_findings": full_findings,
    "full_detected": full_findings == [{"rg": target_rg, "rg_changed": True, "changed_columns": ["bytes_sent"]}],
    "selective_ablations": {
        "per_rg_fit_predict_v3": {
            "selected_row_groups": per_rg_rgs,
            "rg_anomaly_rates": [{"rg": rg, "anom_rate": round(rate, 4)} for rg, rate in rg_anom_rates],
            "timing_ms": per_rg_timing,
            "time_saved_pct": per_rg_saved_pct,
            "findings": per_rg_findings,
            "caught_target_rg": any(f["rg"] == target_rg for f in per_rg_findings),
        },
        "global_decision_function_v4": {
            "selected_row_groups": global_rgs,
            "rg_score_stats": [
                {
                    "rg": s["rg"],
                    "mean_score": round(s["mean_score"], 6),
                    "p99_score": round(s["p99_score"], 6),
                }
                for s in rg_score_stats
            ],
            "timing_ms": global_timing,
            "time_saved_pct": global_saved_pct,
            "findings": global_findings,
            "caught_target_rg": any(f["rg"] == target_rg for f in global_findings),
        },
    },
}
(OUT / "integrity_report_v4.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps(report, indent=2))
