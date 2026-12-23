import json, time
from pathlib import Path
import numpy as np
import polars as pl
from sklearn.ensemble import IsolationForest
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/metrics"
OUT.mkdir(parents=True, exist_ok=True)

raw_df = pl.read_parquet(ROOT / "data/parquet/netlogs_zstd.parquet")
feat_df = pl.read_parquet(ROOT / "data/parquet/netlogs_features.parquet")

y_raw = raw_df["label"].to_numpy()
X_raw = raw_df.select(["ts", "dst_port", "bytes_sent"]).to_numpy()

y_feat = feat_df["label"].to_numpy()
X_feat = feat_df.select([
    "dst_port", "bytes_sent", "dt_ip",
    "ip_mean_bytes", "ip_std_bytes", "ip_uniq_ports", "byte_rate"
]).to_numpy()

configs = [
    ("raw", X_raw, y_raw, 100, 0.01),
    ("enriched", X_feat, y_feat, 100, 0.01),
    ("enriched", X_feat, y_feat, 200, 0.01),
    ("enriched", X_feat, y_feat, 200, 0.05),
]

rows = []
for mode, X, y, n_est, cont in configs:
    t0 = time.perf_counter()
    clf = IsolationForest(n_estimators=n_est, contamination=cont, random_state=42, n_jobs=-1)
    preds = (clf.fit_predict(X) == -1).astype(int)
    scores = -clf.decision_function(X)
    elapsed = time.perf_counter() - t0
    rows.append({
        "mode": mode,
        "n_estimators": n_est,
        "contamination": cont,
        "runtime_s": round(elapsed, 3),
        "precision": round(precision_score(y, preds, zero_division=0), 4),
        "recall": round(recall_score(y, preds, zero_division=0), 4),
        "f1": round(f1_score(y, preds, zero_division=0), 4),
        "roc_auc": round(roc_auc_score(y, scores), 4),
    })

(OUT / "iforest_eval.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
print(json.dumps(rows, indent=2))
