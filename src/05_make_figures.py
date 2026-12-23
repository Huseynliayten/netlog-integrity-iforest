import json
from pathlib import Path
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
MET = ROOT / "outputs/metrics"
FIG = ROOT / "outputs/figures"
FIG.mkdir(parents=True, exist_ok=True)

storage = json.loads((MET / "storage_bench_v2.json").read_text(encoding="utf-8"))
formats = [r["format"] for r in storage]
sizes = [r["size_mb"] for r in storage]
medians = [r["full_read_median_ms"] for r in storage]
iqrs = [r["full_read_iqr_ms"] for r in storage]

fig, ax1 = plt.subplots(figsize=(8.5, 4.2))
ax1.bar(formats, sizes, width=0.5, label="Size (MB)")
ax1.set_ylabel("Size (MB)")
ax1.tick_params(axis="x", rotation=20)

ax2 = ax1.twinx()
ax2.errorbar(formats, medians, yerr=iqrs, fmt="o-", color="tab:red", capsize=4, label="Full Read Median ± IQR (ms)")
ax2.set_ylabel("Full Read Median ± IQR (ms)")

plt.title("Storage Footprint & Read Latency (5 runs, Median ± IQR)")
plt.tight_layout()
plt.savefig(FIG / "storage_vs_latency_v2.png", dpi=300)
plt.close()

eval_path = MET / "iforest_eval.json"
if eval_path.exists():
    evals = json.loads(eval_path.read_text(encoding="utf-8"))
    labels = [f"{r['mode']}\n(n={r['n_estimators']}, c={r['contamination']})" for r in evals]
    f1s = [r["f1"] for r in evals]
    plt.figure(figsize=(7, 4))
    plt.bar(labels, f1s, width=0.5)
    plt.ylabel("F1-score")
    plt.ylim(0, 1.0)
    plt.title("Isolation Forest: Raw vs. Enriched Features")
    plt.tight_layout()
    plt.savefig(FIG / "iforest_f1.png", dpi=300)
    plt.close()

print("Updated figures saved to", FIG)
