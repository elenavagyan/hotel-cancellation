"""Интерфейс на Streamlit. Если задан API_URL, ходит в API, иначе грузит модель сам.

Запуск: streamlit run app/ui.py
"""
import os
import sys
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.labels import label  # noqa: E402
from app.predictor import load_metadata, load_metrics, predict  # noqa: E402
from src.config import FIGURES_DIR, MODEL_COMPARISON_FILE  # noqa: E402

API_URL = os.getenv("API_URL", "").rstrip("/")

st.set_page_config(page_title="Отмена брони", layout="wide")


def get_prediction(booking: dict) -> dict:
    if API_URL:
        resp = requests.post(f"{API_URL}/predict", json={**booking, "arrival_date": str(booking["arrival_date"])},
                             timeout=10)
        resp.raise_for_status()
        return resp.json()
    return predict([booking])[0]


meta = load_metadata()
metrics = load_metrics()
opts = meta["options"]


def select(col, title, field, default):
    values = opts[field]
    return col.selectbox(title, values, index=values.index(default) if default in values else 0,
                         format_func=lambda v: label(field, v))


st.title("Отменят ли бронь?")

tab_predict, tab_about = st.tabs(["Прогноз", "Модель"])

with tab_predict:
    left, right = st.columns([3, 2], gap="large")
    with left:
        c1, c2, c3 = st.columns(3)
        hotel = select(c1, "Отель", "hotel", "City Hotel")
        arrival = c2.date_input("Дата заезда", date.today() + timedelta(days=60))
        lead_time = c3.number_input("Дней до заезда", 0, 800, 60)
        week_nights = c1.number_input("Ночей в будни", 0, 50, 3)
        weekend_nights = c2.number_input("Ночей в выходные", 0, 20, 1)
        adr = c3.number_input("Цена за ночь, €", 0.0, 1000.0, 100.0, step=5.0)
        adults = c1.number_input("Взрослых", 0, 10, 2)
        children = c2.number_input("Детей", 0, 10, 0)
        meal = select(c3, "Питание", "meal", "BB")

        c1, c2, c3 = st.columns(3)
        country = select(c1, "Страна", "country", "PRT")
        segment = select(c2, "Откуда бронь", "market_segment", "Online TA")
        deposit = select(c3, "Депозит", "deposit_type", "No Deposit")
        customer = select(c1, "Тип клиента", "customer_type", "Transient")
        requests_n = c2.number_input("Особых пожеланий", 0, 5, 0)
        prev_cancel = c3.number_input("Прошлых отмен", 0, 50, 0)

        with st.expander("Дополнительно"):
            c1, c2, c3 = st.columns(3)
            channel = select(c1, "Канал продаж", "distribution_channel", "TA/TO")
            room = select(c2, "Тип номера", "reserved_room_type", "A")
            babies = c3.number_input("Младенцев", 0, 10, 0)
            parking = c1.number_input("Мест на парковке", 0, 8, 0)
            prev_ok = c2.number_input("Прошлых броней без отмены", 0, 100, 0)
            has_agent = c1.checkbox("Через агента", True)
            has_company = c2.checkbox("От компании", False)
            repeated = c3.checkbox("Постоянный гость", False)

    booking = {
        "hotel": hotel, "arrival_date": arrival, "lead_time": lead_time, "weekend_nights": weekend_nights,
        "week_nights": week_nights, "adults": adults, "children": children, "babies": babies, "meal": meal,
        "country": country, "market_segment": segment, "distribution_channel": channel,
        "reserved_room_type": room, "deposit_type": deposit, "customer_type": customer,
        "is_repeated_guest": repeated, "previous_cancellations": prev_cancel,
        "previous_bookings_not_canceled": prev_ok, "adr": adr, "parking_spaces": parking,
        "special_requests": requests_n, "has_agent": has_agent, "has_company": has_company,
    }

    with right:
        if adults + children + babies == 0 or week_nights + weekend_nights == 0:
            st.warning("Нужен хотя бы один гость и одна ночь")
        else:
            try:
                res = get_prediction(booking)
                st.metric("Вероятность отмены", f"{res['probability']:.0%}")
                st.progress(res["probability"])
                st.write(f"Риск: **{res['risk']}**")
                st.write("Скорее всего отменят" if res["will_cancel"] else "Скорее всего приедут")
            except Exception as exc:
                st.error(f"Ошибка: {exc}")

            days = list(range(0, 361, 15))
            curve = predict([{**booking, "lead_time": d} for d in days])
            st.caption("Вероятность отмены в зависимости от того, за сколько дней бронируют")
            st.line_chart(pd.DataFrame({"Дней до заезда": days, "Вероятность": [c["probability"] for c in curve]})
                          .set_index("Дней до заезда"))

with tab_about:
    st.subheader(meta["model_name"])
    if metrics:
        m = st.columns(4)
        m[0].metric("ROC-AUC", f"{metrics['ROC_AUC']:.3f}")
        m[1].metric("F1", f"{metrics['F1']:.3f}")
        m[2].metric("Precision", f"{metrics['precision']:.3f}")
        m[3].metric("Recall", f"{metrics['recall']:.3f}")
    if MODEL_COMPARISON_FILE.exists():
        st.dataframe(pd.read_csv(MODEL_COMPARISON_FILE).round(3), hide_index=True)
    cols = st.columns(2)
    for i, f in enumerate(["model_comparison.png", "roc_pr.png", "feature_importance.png", "confusion.png"]):
        if (FIGURES_DIR / f).exists():
            cols[i % 2].image(str(FIGURES_DIR / f))
