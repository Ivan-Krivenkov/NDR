from pathlib import Path
import json
import time
import joblib
import numpy as np
import polars as pl
import polars.selectors as cs
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    roc_curve,
    precision_recall_curve,
    confusion_matrix,
    ConfusionMatrixDisplay,
)
import lightgbm as lgb

csv_path = Path("data/raw/mendeley/session_based_dataset.csv")
models_dir = Path("models")
figures_dir = Path("reports/figures")
models_dir.mkdir(parents=True, exist_ok=True)
figures_dir.mkdir(parents=True, exist_ok=True)

t0 = time.time()
print("Читаем полный датасет через Polars...")
df = pl.read_csv(csv_path, ignore_errors=True)
print(f"Строк: {df.height:,} | Колонок: {df.width} ({time.time() - t0:.1f} с)")

y = df["label"].to_numpy()
banned_keywords = ("ttl", "time_to_live", "tcp_window", "header")
dropped_by_rule = [
    c for c in df.columns
    if any(k in c.lower() for k in banned_keywords)
]
drop_cols = ["label", "unique_link_mark"] + dropped_by_rule
feature_cols = [c for c in df.columns if c not in drop_cols]

numeric_df = df.select(feature_cols).select(cs.numeric())
feature_names = numeric_df.columns
print(f"Признаков в строгой модели: {len(feature_names)}")

X = numeric_df.to_numpy().astype(np.float32)
X[~np.isfinite(X)] = np.nan

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = lgb.LGBMClassifier(
    n_estimators=200,
    learning_rate=0.05,
    num_leaves=31,
    random_state=42,
    n_jobs=-1,
    verbose=-1,
)

t1 = time.time()
print("Обучаем LightGBM...")
model.fit(X_train, y_train)
print(f"Готово за {time.time() - t1:.1f} с")

model_path = models_dir / "lgbm_strict.pkl"
features_path = models_dir / "lgbm_strict_features.json"
joblib.dump(model, model_path)
features_path.write_text(json.dumps(feature_names, indent=2, ensure_ascii=False))
print(f"Модель сохранена: {model_path}")
print(f"Список признаков сохранён: {features_path}")

y_prob = model.predict_proba(X_test)[:, 1]
y_pred = (y_prob >= 0.5).astype(int)

roc_auc = roc_auc_score(y_test, y_prob)
pr_auc = average_precision_score(y_test, y_prob)
fpr, tpr, _ = roc_curve(y_test, y_prob)
precision, recall, _ = precision_recall_curve(y_test, y_prob)

metrics = {
    "rows_total": int(df.height),
    "rows_test": int(len(y_test)),
    "n_features": int(len(feature_names)),
    "roc_auc": float(roc_auc),
    "pr_auc": float(pr_auc),
    "tpr_at_fpr_1pct": float(tpr[fpr <= 0.01].max()),
    "tpr_at_fpr_01pct": float(tpr[fpr <= 0.001].max()),
}
(models_dir / "lgbm_strict_metrics.json").write_text(json.dumps(metrics, indent=2))

plt.rcParams.update({"figure.dpi": 150, "font.size": 10})

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
axes[0].plot(fpr, tpr, linewidth=2, label=f"LightGBM (AUC = {roc_auc:.5f})")
axes[0].plot([0, 1], [0, 1], "--", color="gray", linewidth=1, label="Случайная модель")
axes[0].set_title("ROC-кривая")
axes[0].set_xlabel("False Positive Rate (FPR)")
axes[0].set_ylabel("True Positive Rate (TPR)")
axes[0].grid(alpha=0.3)
axes[0].legend(loc="lower right")

mask = fpr > 0
axes[1].plot(fpr[mask], tpr[mask], linewidth=2, color="#d97706")
axes[1].axvline(0.001, linestyle="--", color="red", linewidth=1, label="FPR = 0.1%")
axes[1].axvline(0.01, linestyle="--", color="green", linewidth=1, label="FPR = 1%")
axes[1].set_xscale("log")
axes[1].set_xlim(1e-5, 1)
axes[1].set_ylim(0.9, 1.002)
axes[1].set_title("ROC-кривая (логарифм по FPR)")
axes[1].set_xlabel("False Positive Rate (log scale)")
axes[1].set_ylabel("True Positive Rate (TPR)")
axes[1].grid(True, which="both", alpha=0.3)
axes[1].legend(loc="lower right")

fig.tight_layout()
fig.savefig(figures_dir / "roc_curve.png")
plt.close(fig)

fig, ax = plt.subplots(figsize=(6, 4.5))
ax.plot(recall, precision, linewidth=2, color="#2563eb", label=f"PR-AUC = {pr_auc:.5f}")
ax.set_title("Precision-Recall кривая")
ax.set_xlabel("Recall (Полнота)")
ax.set_ylabel("Precision (Точность)")
ax.set_ylim(0.95, 1.002)
ax.grid(alpha=0.3)
ax.legend(loc="lower left")
fig.tight_layout()
fig.savefig(figures_dir / "pr_curve.png")
plt.close(fig)

cm = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots(figsize=(5.5, 4.5))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Норма (0)", "Угроза (1)"])
disp.plot(ax=ax, cmap="Blues", values_format="d", colorbar=False)
ax.set_title("Матрица ошибок (тест: 122 132 сессии)")
fig.tight_layout()
fig.savefig(figures_dir / "confusion_matrix.png")
plt.close(fig)

importances = model.feature_importances_
top_idx = np.argsort(importances)[::-1][:15][::-1]
top_names = [feature_names[i] for i in top_idx]
top_vals = importances[top_idx]

fig, ax = plt.subplots(figsize=(9, 6))
ax.barh(top_names, top_vals, color="#059669")
ax.set_title("Топ-15 важных признаков (без TTL, TCP window и header)")
ax.set_xlabel("Важность (число разбиений в деревьях LightGBM)")
ax.grid(axis="x", alpha=0.3)
fig.tight_layout()
fig.savefig(figures_dir / "feature_importance_top15.png")
plt.close(fig)

print("\nГрафики сохранены в reports/figures/:")
for p in sorted(figures_dir.glob("*.png")):
    print(f"  - {p.name}")
