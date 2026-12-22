import pandas as pd

from src.features import to_model_frame
from src.preprocess import clean

ROW = dict(
    hotel="City Hotel", is_canceled=0, lead_time=30, arrival_date_year=2016, arrival_date_month="July",
    arrival_date_week_number=27, arrival_date_day_of_month=1, stays_in_weekend_nights=1, stays_in_week_nights=2,
    adults=2, children=None, babies=0, meal="Undefined", country="CN", market_segment="Online TA",
    distribution_channel="TA/TO", is_repeated_guest=0, previous_cancellations=0, previous_bookings_not_canceled=0,
    reserved_room_type="A", assigned_room_type="A", booking_changes=0, deposit_type="No Deposit", agent=9.0,
    company=None, days_in_waiting_list=0, customer_type="Transient", adr=100.0, required_car_parking_spaces=0,
    total_of_special_requests=1, reservation_status="Check-Out", reservation_status_date="2016-07-04",
)


def make(*rows):
    return pd.DataFrame([{**ROW, **r} for r in rows])


def test_clean_fixes_values():
    out = clean(make({}))
    r = out.iloc[0]
    assert r.meal == "SC"            # Undefined -> SC
    assert r.children == 0           # пропуск -> 0
    assert r.has_agent == 1 and r.has_company == 0
    assert r.arrival_month == 7 and r.arrival_weekday == 4  # 1 июля 2016 — пятница
    assert "reservation_status" not in out.columns           # утечка удалена


def test_clean_drops_duplicates_and_garbage():
    out = clean(make({}, {}, {"adults": 0}, {"adr": -5}, {"stays_in_week_nights": 0, "stays_in_weekend_nights": 0}))
    assert len(out) == 1


def test_rare_country_goes_to_other():
    out = clean(make({}))
    assert out.iloc[0].country == "OTHER"  # одна бронь из Китая — меньше порога


def test_to_model_frame_from_date():
    frame = to_model_frame([{**{k: 0 for k in ["lead_time", "weekend_nights", "week_nights", "adults", "children",
                                               "babies", "previous_cancellations", "previous_bookings_not_canceled",
                                               "adr", "parking_spaces", "special_requests"]},
                             "hotel": "City Hotel", "meal": "BB", "country": "PRT", "market_segment": "Direct",
                             "distribution_channel": "Direct", "reserved_room_type": "A", "deposit_type": "No Deposit",
                             "customer_type": "Transient", "is_repeated_guest": False, "has_agent": True,
                             "has_company": False, "arrival_date": "2026-11-21"}])
    assert frame.iloc[0].arrival_month == 11 and frame.iloc[0].arrival_weekday == 5
    assert frame.iloc[0].has_agent == 1
