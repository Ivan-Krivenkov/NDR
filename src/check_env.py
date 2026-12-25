"""
День 12: Проверка готовности Python-окружения ndr-research.
Проверяет импорт и версии всех библиотек для анализа данных и разбора сетевых дампов.
"""

from __future__ import annotations

import importlib
import sys

REQUIRED_PACKAGES = [
    ("polars", "Polars DataFrame Engine"),
    ("pandas", "Pandas"),
    ("numpy", "NumPy"),
    ("sklearn", "Scikit-Learn"),
    ("lightgbm", "LightGBM (Gradient Boosting)"),
    ("nfstream", "NFStream (Flow & SPLT/IAT Extractor)"),
    ("dpkt", "dpkt (Fast Packet Parser)"),
    ("scapy", "Scapy (Packet Crafting & Evasion Testing)"),
]


def main() -> int:
    print(f"Python version: {sys.version.split()[0]} ({sys.executable})\n")
    missing: list[str] = []

    for mod_name, label in REQUIRED_PACKAGES:
        try:
            mod = importlib.import_module(mod_name)
            ver = getattr(mod, "__version__", "installed")
            print(f"  [OK] {label:42s} -> v{ver}")
        except Exception as exc:
            print(f"  [!!] {label:42s} -> ОШИБКА: {exc}")
            missing.append(mod_name)

    print()
    if missing:
        print(f"Не установлены пакеты: {', '.join(missing)}")
        print("Установите окружение командой: uv pip install -r pyproject.toml")
        return 1

    print("Все библиотеки окружения ndr-research успешно импортированы без ошибок!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
