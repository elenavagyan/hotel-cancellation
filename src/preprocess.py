"""Очистка данных и разбиение на train/val/test.

Запуск: python -m src.preprocess
"""
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import CLEAN_FILE, PROCESSED_DIR, RANDOM_STATE, RAW_FILE, TARGET, TEST_FILE, TRAIN_FILE, VAL_FILE
from src.features import MONTHS

# эти столбцы известны только после заезда или отмены, с ними модель "подглядывает" в ответ
LEAKY = ["reservation_status", "reservation_status_date", "assigned_room_type", "booking_changes", "days_in_waiting_list"]

MIN_COUNTRY_COUNT = 100  # редкие страны объединяем в OTHER
MAX_ADR = 1000


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.drop_duplicates().drop(columns=LEAKY)

    # по описанию датасета Undefined и SC — одно и то же (без питания)
    df["meal"] = df["meal"].replace("Undefined", "SC")
    df["children"] = df["children"].fillna(0).astype(int)

    # агент и компания — это id, сами номера ничего не значат, оставляем только факт
    df["has_agent"] = df["agent"].notna().astype(int)
    df["has_company"] = df["company"].notna().astype(int)

    # Китай записан двумя кодами: CHN и CN
    df["country"] = df["country"].replace("CN", "CHN").fillna("OTHER")
    counts = df["country"].value_counts()
    df.loc[df["country"].map(counts) < MIN_COUNTRY_COUNT, "country"] = "OTHER"

    date = pd.to_datetime(
        df["arrival_date_year"].astype(str) + "-" + df["arrival_date_month"].map(MONTHS).astype(str)
        + "-" + df["arrival_date_day_of_month"].astype(str)
    )
    df["arrival_month"] = date.dt.month
    df["arrival_weekday"] = date.dt.day_of_week  # 0 = понедельник

    df = df.rename(columns={
        "stays_in_weekend_nights": "weekend_nights",
        "stays_in_week_nights": "week_nights",
        "required_car_parking_spaces": "parking_spaces",
        "total_of_special_requests": "special_requests",
    })

    # мусор: брони без гостей, без ночей, с отрицательной или нереальной ценой
    guests = df["adults"] + df["children"] + df["babies"]
    nights = df["weekend_nights"] + df["week_nights"]
    df = df[(guests > 0) & (nights > 0) & df["adr"].between(0, MAX_ADR)]
    df = df[(df["market_segment"] != "Undefined") & (df["distribution_channel"] != "Undefined")]

    cols = [
        "hotel", "arrival_date_year", "arrival_month", "arrival_weekday", "lead_time", "weekend_nights",
        "week_nights", "adults", "children", "babies", "meal", "country", "market_segment",
        "distribution_channel", "is_repeated_guest", "previous_cancellations", "previous_bookings_not_canceled",
        "reserved_room_type", "deposit_type", "customer_type", "adr", "parking_spaces", "special_requests",
        "has_agent", "has_company", TARGET,
    ]
    return df[cols].reset_index(drop=True)


def split(df: pd.DataFrame):
    # 70/15/15 с сохранением доли отмен
    train, temp = train_test_split(df, test_size=0.30, random_state=RANDOM_STATE, stratify=df[TARGET])
    val, test = train_test_split(temp, test_size=0.50, random_state=RANDOM_STATE, stratify=temp[TARGET])
    return train, val, test


def main():
    raw = pd.read_csv(RAW_FILE)
    df = clean(raw)
    print(f"[preprocess] Было {len(raw)} строк, стало {len(df)}, доля отмен {df[TARGET].mean():.3f}")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(CLEAN_FILE, index=False)
    train, val, test = split(df)
    for d, f in [(train, TRAIN_FILE), (val, VAL_FILE), (test, TEST_FILE)]:
        d.to_csv(f, index=False)
    print(f"[preprocess] train={len(train)}  val={len(val)}  test={len(test)}")


if __name__ == "__main__":
    main()
