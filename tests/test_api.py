import pytest
from fastapi.testclient import TestClient

from app.api import app
from src.config import MODEL_FILE

pytestmark = pytest.mark.skipif(not MODEL_FILE.exists(), reason="модель ещё не обучена: python -m src.train")

BOOKING = {"hotel": "City Hotel", "arrival_date": "2026-07-15", "lead_time": 60, "adr": 100}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def proba(client, **kw):
    r = client.post("/predict", json={**BOOKING, **kw})
    assert r.status_code == 200, r.text
    return r.json()["probability"]


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_index_page(client):
    assert "Рассчитать" in client.get("/").text


def test_options(client):
    fields = client.get("/options").json()["fields"]
    assert {"value": "PRT", "label": "Португалия"} in fields["country"]


def test_predict(client):
    body = client.post("/predict", json=BOOKING).json()
    assert 0 <= body["probability"] <= 1
    assert body["risk"] in {"низкий", "средний", "высокий"}


def test_logic(client):
    # бронь за год вперёд рискованнее, чем за неделю; пожелания и парковка снижают риск
    assert proba(client, lead_time=300) > proba(client, lead_time=7)
    assert proba(client, special_requests=3, parking_spaces=1) < proba(client)


def test_unknown_country(client):
    assert 0 <= proba(client, country="XYZ") <= 1


def test_validation(client):
    assert client.post("/predict", json={**BOOKING, "adults": 0}).status_code == 422
    assert client.post("/predict", json={**BOOKING, "lead_time": -1}).status_code == 422


def test_batch(client):
    r = client.post("/predict/batch", json=[BOOKING, {**BOOKING, "deposit_type": "Non Refund"}])
    assert r.status_code == 200 and len(r.json()) == 2
