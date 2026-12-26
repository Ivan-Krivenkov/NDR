from pathlib import Path
import polars as pl

# Путь к нашему скачанному CSV с сессиями
csv_path = Path("data/raw/mendeley/session_based_dataset.csv")

# Читаем только первые 5 строк, чтобы быстро глянуть структуру и не грузить 1.5 ГБ в память
df_head = pl.read_csv(csv_path, n_rows=5, ignore_errors=True)

# width — количество колонок в таблице
print(f"Количество колонок: {df_head.width}")
print("Названия колонок:")
print(df_head.columns)

# Выводим первые 3 строки и только первые 10 колонок, чтобы консоль не разлетелась
print("\nПервые 3 строки (первые 10 колонок):")
print(df_head.select(df_head.columns[:10]).head(3))

# scan_csv не читает весь файл сразу, а строит план запроса (ленивое чтение)
lf = pl.scan_csv(csv_path, ignore_errors=True)

# Считаем общее количество строк во всём файле и вытаскиваем одно число через .item()
total_rows = lf.select(pl.len()).collect().item()
print(f"\nВсего строк в файле: {total_rows:,}")

# Проверяем реальную колонку с ответами (label) и сколько примеров в каждом классе
print("\nРаспределение классов в label:")
print(lf.group_by("label").len().sort("len", descending=True).collect())

# Проверяем колонку ID сессии — она уникальна для каждой строки, поэтому в обучение её не берём
unique_ids = lf.select(pl.col("unique_link_mark").n_unique()).collect().item()
print(f"\nУникальных значений в unique_link_mark: {unique_ids:,}")
