from pathlib import Path
import json
import joblib
import numpy as np
import polars as pl
import polars.selectors as cs
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, roc_curve

csv_path = Path("data/raw/mendeley/session_based_dataset.csv")
model_path = Path("models/lgbm_strict.pkl")
features_path = Path("models/lgbm_strict_features.json")
out_path = Path("models/lgbm_evasion_metrics.json")

model = joblib.load(model_path)
feature_names = json.loads(features_path.read_text())

df = pl.read_csv(csv_path, ignore_errors=True)
y = df["label"].to_numpy()
X = df.select(feature_names).select(cs.numeric()).to_numpy().astype(np.float32)
X[~np.isfinite(X)] = np.nan

_, X_test, _, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

time_idx = [
    i for i, name in enumerate(feature_names)
    if any(k in name.lower() for k in ("time", "interval", "duration", "arrival"))
    and "ratio" not in name.lower()
]
len_idx = [
    i for i, name in enumerate(feature_names)
    if any(k in name.lower() for k in ("length", "size", "byte"))
    and "ratio" not in name.lower()
]

def evaluate(name, X_eval):
    y_prob = model.predict_proba(X_eval)[:, 1]
    roc_auc = float(roc_auc_score(y_test, y_prob))
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    tpr_1 = float(tpr[fpr <= 0.01].max())
    tpr_01 = float(tpr[fpr <= 0.001].max())
    print(f"{name:32s} | ROC-AUC={roc_auc:.5f} | TPR@1%={tpr_1:.5f} | TPR@0.1%={tpr_01:.5f}")
    return {
        "scenario": name,
        "roc_auc": roc_auc,
        "tpr_at_fpr_1pct": tpr_1,
        "tpr_at_fpr_01pct": tpr_01,
    }

rng = np.random.default_rng(42)
mal_mask = y_test == 1
results = []

results.append(evaluate("Clean (без искажений)", X_test))

for scale in (1.2, 1.5, 2.0):
    X_mod = X_test.copy()
    noise = rng.uniform(1.0, scale, size=(mal_mask.sum(), len(time_idx))).astype(np.float32)
    X_mod[np.ix_(mal_mask, time_idx)] *= noise
    results.append(evaluate(f"Jitter x[1.0, {scale}] (время)", X_mod))

for pad_bytes in (10, 50, 100):
    X_mod = X_test.copy()
    noise = rng.uniform(0, pad_bytes, size=(mal_mask.sum(), len(len_idx))).astype(np.float32)
    X_mod[np.ix_(mal_mask, len_idx)] += noise
    results.append(evaluate(f"Padding +[0, {pad_bytes}] Б (длины)", X_mod))

X_combo = X_test.copy()
X_combo[np.ix_(mal_mask, time_idx)] *= rng.uniform(1.0, 1.5, size=(mal_mask.sum(), len(time_idx))).astype(np.float32)
X_combo[np.ix_(mal_mask, len_idx)] += rng.uniform(0, 50, size=(mal_mask.sum(), len(len_idx))).astype(np.float32)
results.append(evaluate("Combo (jitter 1.5 + pad 50 Б)", X_combo))

out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False))
print(f"\nСохранено в {out_path}")
print(f"Затронуто временных признаков: {len(time_idx)} | размерных: {len(len_idx)}")
