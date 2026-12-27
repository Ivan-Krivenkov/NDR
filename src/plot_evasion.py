from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt

metrics_path = Path("models/lgbm_evasion_metrics.json")
out_path = Path("reports/figures/evasion_stress_test.png")
out_path.parent.mkdir(parents=True, exist_ok=True)

data = json.loads(metrics_path.read_text(encoding="utf-8"))

labels = [d["scenario"].replace(" (", "\n(") for d in data]
roc_auc = [d["roc_auc"] for d in data]
tpr_1 = [d["tpr_at_fpr_1pct"] for d in data]
tpr_01 = [d["tpr_at_fpr_01pct"] for d in data]

x = np.arange(len(labels))
w = 0.27

plt.rcParams.update({"figure.dpi": 150, "font.size": 9.5})
fig, ax = plt.subplots(figsize=(12.5, 5.8))

b1 = ax.bar(x - w, roc_auc, w, label="ROC-AUC", color="#64748b")
b2 = ax.bar(x, tpr_1, w, label="TPR при FPR <= 1%", color="#2563eb")
b3 = ax.bar(x + w, tpr_01, w, label="TPR при FPR <= 0.1%", color="#dc2626")

for bars in (b1, b2, b3):
    for bar in bars:
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + 0.012,
            f"{h:.2f}",
            ha="center",
            va="bottom",
            fontsize=7.5,
            rotation=90,
        )

ax.set_title("Стресс-тест устойчивости строгой модели LightGBM (jitter и padding)", pad=14)
ax.set_ylabel("Значение метрики")
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=8.5)
ax.set_ylim(0, 1.16)
ax.grid(axis="y", alpha=0.3)
ax.legend(loc="upper right", ncol=3)

fig.tight_layout()
fig.savefig(out_path)
plt.close(fig)
print(f"График сохранён: {out_path}")
