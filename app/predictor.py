"""Загрузка модели и предсказание."""
import json
from functools import lru_cache

import joblib

from src.config import METADATA_FILE, METRICS_FILE, MODEL_FILE
from src.features import to_model_frame


@lru_cache
def load_model():
    return joblib.load(MODEL_FILE)


@lru_cache
def load_metadata() -> dict:
    return json.loads(METADATA_FILE.read_text(encoding="utf-8"))


@lru_cache
def load_metrics() -> dict:
    if METRICS_FILE.exists():
        return json.loads(METRICS_FILE.read_text(encoding="utf-8"))
    return {}


def risk_level(p: float) -> str:
    if p < 0.3:
        return "низкий"
    if p < 0.6:
        return "средний"
    return "высокий"


def predict(records: list[dict]) -> list[dict]:
    meta = load_metadata()
    known_countries = set(meta["options"]["country"])
    for r in records:
        if r.get("country") not in known_countries:
            r["country"] = "OTHER"
    proba = load_model().predict_proba(to_model_frame(records))[:, 1]
    return [
        {
            "probability": round(float(p), 4),
            "will_cancel": bool(p >= meta["threshold"]),
            "risk": risk_level(p),
            "threshold": round(meta["threshold"], 4),
        }
        for p in proba
    ]
