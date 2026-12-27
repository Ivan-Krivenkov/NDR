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

# Путь к датасету Mendeley
csv_path = Path("data/raw/mendeley/session_based_dataset.csv")

# None = берём все 610 656 строк (для быстрого теста можно вернуть 100_000)
SAMPLE_SIZE = None

t0 = time.time()
print("Читаем датасет через Polars...")
df = pl.read_csv(csv_path, ignore_errors=True)

if SAMPLE_SIZE is not None and SAMPLE_SIZE < df.height:
    df = df.sample(n=SAMPLE_SIZE, seed=42)
print(f"Строк в работе: {df.height:,} | Всего колонок: {df.width} ({time.time() - t0:.1f} с)")

# Правильные ответы (0 — норма, 1 — вредоносный трафик)
y = df["label"].to_numpy()

# Подстроки признаков стенда/ОС, которые хотим выкинуть
banned_keywords = ("ttl", "time_to_live", "tcp_window")

# Собираем список выкинутых колонок (ID сессии + ответы + TTL/TCP window)
dropped_by_rule = [
    c for c in df.columns
    if any(k in c.lower() for k in banned_keywords)
]
drop_cols = ["label", "unique_link_mark"] + dropped_by_rule
feature_cols = [c for c in df.columns if c not in drop_cols]

print(f"Выкинули TTL / TCP window колонок: {len(dropped_by_rule)}")

# Берём только числовые признаки через polars.selectors (для Polars 2.x)
numeric_df = df.select(feature_cols).select(cs.numeric())
feature_names = numeric_df.columns
print(f"Осталось числовых признаков для обучения: {len(feature_names)}")

# Переводим в float32 и заменяем бесконечности на NaN, чтобы LightGBM не споткнулся
X = numeric_df.to_numpy().astype(np.float32)
X[~np.isfinite(X)] = np.nan

# Делим 80/20 с сохранением баланса классов и тем же random_state=42
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Настраиваем ту же модель LightGBM, чтобы сравнение было честным
model = lgb.LGBMClassifier(
    n_estimators=200,
    learning_rate=0.05,
    num_leaves=31,
    random_state=42,
    n_jobs=-1,
    verbose=-1,
)

t1 = time.time()
print("\nОбучаем LightGBM без TTL и TCP window...")
model.fit(X_train, y_train)
print(f"Обучение завершено за {time.time() - t1:.1f} с")

# Вероятности класса 1 и бинарные предсказания по порогу 0.5
y_prob = model.predict_proba(X_test)[:, 1]
y_pred = (y_prob >= 0.5).astype(int)

# Считаем основные метрики
roc_auc = roc_auc_score(y_test, y_prob)
pr_auc = average_precision_score(y_test, y_prob)

fpr, tpr, _ = roc_curve(y_test, y_prob)
tpr_at_fpr_1pct = tpr[fpr <= 0.01].max()
tpr_at_fpr_01pct = tpr[fpr <= 0.001].max()

print("\nРезультаты без TTL и TCP window:")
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
