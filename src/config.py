"""Пути и константы."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

RAW_FILE = RAW_DIR / "hotel_bookings.csv"
CLEAN_FILE = PROCESSED_DIR / "bookings_clean.csv"
TRAIN_FILE = PROCESSED_DIR / "train.csv"
VAL_FILE = PROCESSED_DIR / "val.csv"
TEST_FILE = PROCESSED_DIR / "test.csv"

MODEL_FILE = MODELS_DIR / "model.joblib"
METADATA_FILE = MODELS_DIR / "metadata.json"
MODEL_COMPARISON_FILE = REPORTS_DIR / "model_comparison.csv"
METRICS_FILE = REPORTS_DIR / "metrics.json"

# Hotel Booking Demand (Antonio, Almeida, Nunes, 2019), копия из репозитория TidyTuesday
DATA_URLS = [
    "https://raw.githubusercontent.com/rfordatascience/tidytuesday/"
    "d75aaa0d31596ad6487ae0db20138067d301e031/data/2020/2020-02-11/hotels.csv",
    "https://raw.githubusercontent.com/rfordatascience/tidytuesday/"
    "master/data/2020/2020-02-11/hotels.csv",
]
DATA_SHA256 = "7c2ae42a7353905ea136e5c2287f17c92c5435826598bfbb8491c6f0c7b1fc06"

TARGET = "is_canceled"
RANDOM_STATE = 42

CATEGORICAL_FEATURES = [
    "hotel", "meal", "country", "market_segment", "distribution_channel",
    "reserved_room_type", "deposit_type", "customer_type",
]
NUMERIC_FEATURES = [
    "lead_time", "arrival_month", "arrival_weekday", "weekend_nights", "week_nights",
    "adults", "children", "babies", "is_repeated_guest", "previous_cancellations",
    "previous_bookings_not_canceled", "adr", "parking_spaces", "special_requests",
    "has_agent", "has_company",
]
FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES
