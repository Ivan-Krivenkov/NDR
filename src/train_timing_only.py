from pathlib import Path
import json
import time
import joblib
import numpy as np
import polars as pl
import polars.selectors as cs
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, classification_report
import lightgbm as lgb

csv_path = Path("data/raw/mendeley/session_based_dataset.csv")
models_dir = Path("models")
models_dir.mkdir(parents=True, exist_ok=True)

t0 = time.time()
df = pl.read_csv(csv_path, ignore_errors=True)
print(f"Строк: {df.height:,} | Колонок: {df.width} ({time.time() - t0:.1f} с)")

y = df["label"].to_numpy()
banned_env = ("ttl", "time_to_live", "tcp_window", "header")
banned_len = ("length", "size", "byte")

dropped_env = [c for c in df.columns if any(k in c.lower() for k in banned_env)]
dropped_len = [
    c for c in df.columns
    if c not in dropped_env
    and "ratio" not in c.lower()
    and any(k in c.lower() for k in banned_len)
]

drop_cols = ["label", "unique_link_mark"] + dropped_env + dropped_len
feature_cols = [c for c in df.columns if c not in drop_cols]

numeric_df = df.select(feature_cols).select(cs.numeric())
feature_names = numeric_df.columns
print(f"Выкинули заголовки/ОС: {len(dropped_env)} | абсолютные длины: {len(dropped_len)}")
print(f"Осталось признаков (тайминги + ratio): {len(feature_names)}")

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
model.fit(X_train, y_train)
print(f"Обучение завершено за {time.time() - t1:.1f} с\n")

joblib.dump(model, models_dir / "lgbm_timing_only.pkl")
(models_dir / "lgbm_timing_only_features.json").write_text(
    json.dumps(feature_names, indent=2, ensure_ascii=False)
)

time_idx = [
    i for i, name in enumerate(feature_names)
    if any(k in name.lower() for k in ("time", "interval", "duration", "arrival"))
    and "ratio" not in name.lower()
]

def evaluate(name, X_eval):
    y_prob = model.predict_proba(X_eval)[:, 1]
    roc_auc = float(roc_auc_score(y_test, y_prob))
    pr_auc = float(average_precision_score(y_test, y_prob))
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    tpr_1 = float(tpr[fpr <= 0.01].max())
    tpr_01 = float(tpr[fpr <= 0.001].max())
    print(f"{name:28s} | ROC-AUC={roc_auc:.5f} | PR-AUC={pr_auc:.5f} | TPR@1%={tpr_1:.5f} | TPR@0.1%={tpr_01:.5f}")
    return {
        "scenario": name,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "tpr_at_fpr_1pct": tpr_1,
        "tpr_at_fpr_01pct": tpr_01,
    }

rng = np.random.default_rng(42)
mal_mask = y_test == 1
results = [evaluate("Clean (без абсолютных длин)", X_test)]

for scale in (1.2, 1.5, 2.0):
    X_mod = X_test.copy()
    noise = rng.uniform(1.0, scale, size=(mal_mask.sum(), len(time_idx))).astype(np.float32)
    X_mod[np.ix_(mal_mask, time_idx)] *= noise
    results.append(evaluate(f"Jitter x[1.0, {scale}]", X_mod))

(models_dir / "lgbm_timing_only_metrics.json").write_text(
    json.dumps({"n_features": len(feature_names), "results": results}, indent=2, ensure_ascii=False)
)

y_pred = (model.predict_proba(X_test)[:, 1] >= 0.5).astype(int)
print("\nОтчёт классификации (порог 0.5):")
print(classification_report(y_test, y_pred, digits=4))

print("Топ-10 признаков:")
importances = model.feature_importances_
for rank, i in enumerate(np.argsort(importances)[::-1][:10], 1):
    print(f"{rank:2d}. {feature_names[i]:55s} | importance = {importances[i]}")
