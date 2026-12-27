from pathlib import Path
import time
import numpy as np
import polars as pl
import polars.selectors as cs
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    roc_curve,
    classification_report,
)
import lightgbm as lgb

# Путь к полному датасету Mendeley (610 656 строк)
csv_path = Path("data/raw/mendeley/session_based_dataset.csv")

t0 = time.time()
print("Читаем полный датасет через Polars...")
df = pl.read_csv(csv_path, ignore_errors=True)
print(f"Строк в работе: {df.height:,} | Всего колонок: {df.width} ({time.time() - t0:.1f} с)")

# Целевая переменная (0 — обычный трафик, 1 — вредоносный)
y = df["label"].to_numpy()

# Выкидываем не только TTL и TCP window, но и длины заголовков IP/TCP (header),
# потому что они тоже часто отражают ОС и опции сетевого стека
banned_keywords = ("ttl", "time_to_live", "tcp_window", "header")

dropped_by_rule = [
    c for c in df.columns
    if any(k in c.lower() for k in banned_keywords)
]
drop_cols = ["label", "unique_link_mark"] + dropped_by_rule
feature_cols = [c for c in df.columns if c not in drop_cols]

print(f"Выкинули колонок (TTL / TCP window / header): {len(dropped_by_rule)}")

# Берём только числовые признаки через polars.selectors
numeric_df = df.select(feature_cols).select(cs.numeric())
feature_names = numeric_df.columns
print(f"Осталось чисто поведенческих признаков: {len(feature_names)}")

# Переводим в float32 и чистим бесконечности (inf -> NaN)
X = numeric_df.to_numpy().astype(np.float32)
X[~np.isfinite(X)] = np.nan

# То же самое честное разбиение 80/20 с сохранением баланса классов
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Та же самая конфигурация LightGBM для корректного сравнения с прошлыми прогонами
model = lgb.LGBMClassifier(
    n_estimators=200,
    learning_rate=0.05,
    num_leaves=31,
    random_state=42,
    n_jobs=-1,
    verbose=-1,
)

t1 = time.time()
print("\nОбучаем LightGBM только на поведенческих признаках...")
model.fit(X_train, y_train)
print(f"Обучение завершено за {time.time() - t1:.1f} с")

# Вероятности класса 1 и бинарные метки по порогу 0.5
y_prob = model.predict_proba(X_test)[:, 1]
y_pred = (y_prob >= 0.5).astype(int)

# Считаем метрики
roc_auc = roc_auc_score(y_test, y_prob)
pr_auc = average_precision_score(y_test, y_prob)

fpr, tpr, _ = roc_curve(y_test, y_prob)
tpr_at_fpr_1pct = tpr[fpr <= 0.01].max()
tpr_at_fpr_01pct = tpr[fpr <= 0.001].max()

print("\nРезультаты без TTL, TCP window и длин заголовков:")
print(f"ROC-AUC            : {roc_auc:.5f}")
print(f"PR-AUC             : {pr_auc:.5f}")
print(f"TPR при FPR <= 1%  : {tpr_at_fpr_1pct:.5f}")
print(f"TPR при FPR <= 0.1%: {tpr_at_fpr_01pct:.5f}")

print("\nОтчёт классификации (порог 0.5):")
print(classification_report(y_test, y_pred, digits=4))

print("Топ-15 важных признаков:")
importances = model.feature_importances_
top_idx = np.argsort(importances)[::-1][:15]
for rank, i in enumerate(top_idx, 1):
    print(f"{rank:2d}. {feature_names[i]:55s} | importance = {importances[i]}")
