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
from sklearn.inspection import permutation_importance

# Путь к датасету
csv_path = Path("data/raw/mendeley/session_based_dataset.csv")

# Берём 100 тыс. случайных строк для быстрого старта на MacBook.
# Когда убедишься, что всё ок, можно поменять на None — тогда обучится на всех 610 тыс.
SAMPLE_SIZE = 100_000

# Засекаем время чтения файла
t0 = time.time()
print("Читаем датасет через Polars...")
df = pl.read_csv(csv_path, ignore_errors=True)

# Если задан лимит — берём случайную выборку.
# seed=42 нужен, чтобы при каждом запуске попадались одни и те же строки (воспроизводимость)
if SAMPLE_SIZE is not None and SAMPLE_SIZE < df.height:
    df = df.sample(n=SAMPLE_SIZE, seed=42)
print(f"Используем строк: {df.height:,} | Колонок: {df.width} ({time.time() - t0:.1f} с)")

# y — это правильные ответы (0 = обычный трафик, 1 = вредоносный)
y = df["label"].to_numpy()

# Выкидываем сами ответы (label) и ID сессии (unique_link_mark), чтобы модель не читерила
drop_cols = ["label", "unique_link_mark"]
feature_cols = [c for c in df.columns if c not in drop_cols]

# Оставляем только числовые признаки (текст/даты модель напрямую не понимает)
numeric_df = df.select(feature_cols).select(cs.numeric())
feature_names = numeric_df.columns

# Переводим таблицу в массив NumPy формата float32 (меньше жрёт оперативки, чем float64)
X = numeric_df.to_numpy().astype(np.float32)

# Если где-то при расчётах попалась бесконечность (inf), заменяем её на NaN (пропуск),
# чтобы модель не упала с ошибкой при обучении
X[~np.isfinite(X)] = np.nan

# Делим данные: 80% на обучение, 20% на честную проверку (модель их не видит во время учёбы).
# stratify=y следит, чтобы пропорция классов 0/1 была одинаковой и там, и там
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Пытаемся использовать LightGBM. Если на macOS ещё не стоит libomp — берём аналог из sklearn
use_lgb = False
try:
    import lightgbm as lgb
    model = lgb.LGBMClassifier(
        n_estimators=200,      # сколько деревьев решений построим друг за другом
        learning_rate=0.05,    # шаг обучения (поменьше = аккуратнее учится)
        num_leaves=31,         # сложность каждого дерева
        random_state=42,
        n_jobs=-1,             # использовать все ядра процессора
        verbose=-1,            # не спамить лишними логами
    )
    use_lgb = True
    print("\nМодель: LightGBM")
except Exception as e:
    from sklearn.ensemble import HistGradientBoostingClassifier
    model = HistGradientBoostingClassifier(
        max_iter=200,          # аналог n_estimators
        learning_rate=0.05,
        max_leaf_nodes=31,     # аналог num_leaves
        random_state=42,
    )
    print(f"\nLightGBM недоступен ({type(e).__name__}), используем HistGradientBoostingClassifier")

# Собственно обучение: модель смотрит на X_train и учится предсказывать y_train
t1 = time.time()
print("Обучаем модель...")
model.fit(X_train, y_train)
print(f"Обучение завершено за {time.time() - t1:.1f} с")

# Получаем вероятность того, что каждая тестовая сессия — атака (число от 0 до 1)
y_prob = model.predict_proba(X_test)[:, 1]

# Если вероятность >= 0.5, считаем это классом 1 (атака), иначе 0 (норма)
y_pred = (y_prob >= 0.5).astype(int)

# ROC-AUC и PR-AUC: общие оценки качества от 0.5 (угадывание наугад) до 1.0 (идеально)
roc_auc = roc_auc_score(y_test, y_prob)
pr_auc = average_precision_score(y_test, y_prob)

# Считаем ROC-кривую, чтобы вытащить ключевую метрику для NDR:
# какую долю атак (TPR) мы ловим, если разрешаем не больше 1% или 0.1% ложных тревог (FPR)
fpr, tpr, thresholds = roc_curve(y_test, y_prob)
tpr_at_fpr_1pct = tpr[fpr <= 0.01].max()
tpr_at_fpr_01pct = tpr[fpr <= 0.001].max()

print("\nРезультаты baseline:")
print(f"ROC-AUC            : {roc_auc:.5f}")
print(f"PR-AUC             : {pr_auc:.5f}")
print(f"TPR при FPR <= 1%  : {tpr_at_fpr_1pct:.5f}")
print(f"TPR при FPR <= 0.1%: {tpr_at_fpr_01pct:.5f}")

# Подробная таблица precision (точность), recall (полнота) и f1 по обоим классам
print("\nОтчёт классификации (порог 0.5):")
print(classification_report(y_test, y_pred, digits=4))

print("Топ-15 важных признаков:")
if use_lgb:
    # У LightGBM есть встроенный счётчик, как часто признак помогал разделять классы
    importances = model.feature_importances_
    top_idx = np.argsort(importances)[::-1][:15]
    for rank, i in enumerate(top_idx, 1):
        print(f"{rank:2d}. {feature_names[i]:55s} | importance = {importances[i]}")
else:
    # Для модели из sklearn перемешиваем по очереди каждую колонку на 5000 строках:
    # чем сильнее падает качество, тем важнее был признак
    perm = permutation_importance(
        model, X_test[:5000], y_test[:5000], n_repeats=3, random_state=42, n_jobs=-1
    )
    top_idx = np.argsort(perm.importances_mean)[::-1][:15]
    for rank, i in enumerate(top_idx, 1):
        print(f"{rank:2d}. {feature_names[i]:55s} | importance = {perm.importances_mean[i]:.5f}")
