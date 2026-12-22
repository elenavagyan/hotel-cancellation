"""FastAPI: страница с формой и API для предсказаний.

Запуск: uvicorn app.api:app --port 8000
"""
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field, model_validator

from app.labels import label
from app.predictor import load_metadata, load_metrics, load_model, predict

TEMPLATE = Path(__file__).parent / "templates" / "index.html"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    load_model()
    load_metadata()
    yield


app = FastAPI(lifespan=lifespan, title="Hotel Cancellation", description="Прогноз отмены бронирования отеля",
              version="1.0.0")


class Booking(BaseModel):
    hotel: Literal["City Hotel", "Resort Hotel"] = "City Hotel"
    arrival_date: date = Field(examples=["2026-07-15"])
    lead_time: int = Field(ge=0, le=800, description="За сколько дней до заезда сделана бронь", examples=[60])
    weekend_nights: int = Field(0, ge=0, le=20)
    week_nights: int = Field(2, ge=0, le=50)
    adults: int = Field(2, ge=0, le=10)
    children: int = Field(0, ge=0, le=10)
    babies: int = Field(0, ge=0, le=10)
    meal: Literal["BB", "HB", "FB", "SC"] = "BB"
    country: str = "PRT"
    market_segment: Literal["Online TA", "Offline TA/TO", "Groups", "Direct", "Corporate", "Complementary",
                            "Aviation"] = "Online TA"
    distribution_channel: Literal["TA/TO", "Direct", "Corporate", "GDS"] = "TA/TO"
    reserved_room_type: str = "A"
    deposit_type: Literal["No Deposit", "Non Refund", "Refundable"] = "No Deposit"
    customer_type: Literal["Transient", "Transient-Party", "Contract", "Group"] = "Transient"
    is_repeated_guest: bool = False
    previous_cancellations: int = Field(0, ge=0, le=50)
    previous_bookings_not_canceled: int = Field(0, ge=0, le=100)
    adr: float = Field(ge=0, le=1000, description="Цена за ночь, EUR", examples=[100])
    parking_spaces: int = Field(0, ge=0, le=8)
    special_requests: int = Field(0, ge=0, le=5)
    has_agent: bool = True
    has_company: bool = False

    @model_validator(mode="after")
    def check(self):
        if self.adults + self.children + self.babies == 0:
            raise ValueError("нужен хотя бы один гость")
        if self.weekend_nights + self.week_nights == 0:
            raise ValueError("нужна хотя бы одна ночь")
        return self


class Prediction(BaseModel):
    probability: float
    will_cancel: bool
    risk: str
    threshold: float


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def index():
    return TEMPLATE.read_text(encoding="utf-8")


@app.get("/health")
def health():
    meta = load_metadata()
    return {"status": "ok", "model": meta["model_name"], "trained_at": meta["trained_at"]}


@app.get("/options")
def options():
    meta = load_metadata()
    metrics = load_metrics()
    return {
        "fields": {f: [{"value": v, "label": label(f, v)} for v in vals] for f, vals in meta["options"].items()},
        "model_info": {
            "name": meta["model_name"],
            "ROC_AUC": metrics.get("ROC_AUC"),
            "F1": metrics.get("F1"),
            "accuracy": metrics.get("accuracy"),
        },
    }


@app.post("/predict", response_model=Prediction)
def predict_one(booking: Booking):
    try:
        return predict([booking.model_dump()])[0]
    except Exception as exc:  # pragma: no cover
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/predict/batch", response_model=list[Prediction])
def predict_many(bookings: list[Booking]):
    if len(bookings) > 1000:
        raise HTTPException(status_code=413, detail="Не больше 1000 бронирований за запрос")
    return predict([b.model_dump() for b in bookings]) if bookings else []
