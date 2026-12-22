"""Скачивает датасет бронирований в data/raw/.

Запуск: python -m src.collect
"""
import hashlib
import sys

import pandas as pd
import requests

from src.config import DATA_SHA256, DATA_URLS, RAW_DIR, RAW_FILE


def download(urls: list[str] = DATA_URLS, dest=RAW_FILE, force: bool = False) -> pd.DataFrame:
    if dest.exists() and not force:
        print(f"[collect] Уже скачано: {dest}")
        return pd.read_csv(dest)

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    last_error = None
    for url in urls:
        try:
            print(f"[collect] Скачиваю {url}")
            resp = requests.get(url, timeout=60)
            resp.raise_for_status()
            content = resp.content
            digest = hashlib.sha256(content).hexdigest()
            if digest != DATA_SHA256:
                raise ValueError(f"контрольная сумма не совпала ({digest[:12]}...)")
            dest.write_bytes(content)
            break
        except Exception as exc:
            last_error = exc
            print(f"[collect] Не получилось: {exc}")
    else:
        sys.exit(f"[collect] Все зеркала недоступны: {last_error}")

    df = pd.read_csv(dest)
    print(f"[collect] Сохранено {len(df)} строк x {df.shape[1]} столбцов -> {dest}")
    return df


if __name__ == "__main__":
    download(force="--force" in sys.argv)
