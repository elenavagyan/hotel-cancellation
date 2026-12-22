"""Признаки, общие для обучения и API."""
from datetime import date

import pandas as pd

from src.config import CATEGORICAL_FEATURES, FEATURES

MONTHS = {m: i for i, m in enumerate(
    ["January", "February", "March", "April", "May", "June", "July",
     "August", "September", "October", "November", "December"], start=1)}


def to_model_frame(records: list[dict] | pd.DataFrame) -> pd.DataFrame:
    # из формы приходит дата заезда, модели нужны месяц и день недели
    df = pd.DataFrame(records).copy()
    if "arrival_date" in df:
        d = pd.to_datetime(df["arrival_date"])
        df["arrival_month"] = d.dt.month
        df["arrival_weekday"] = d.dt.day_of_week
    for col in ["has_agent", "has_company", "is_repeated_guest"]:
        df[col] = df[col].astype(int)
    return df[FEATURES]


def categorical_options(df: pd.DataFrame) -> dict:
    opts = {}
    for c in CATEGORICAL_FEATURES:
        opts[c] = df[c].value_counts().index.tolist()  # самые частые сверху
    return opts


def lead_time_from_dates(booking: date, arrival: date) -> int:
    return max((arrival - booking).days, 0)
