import pytest
from fastapi.testclient import TestClient

import app.main as main
from app.main import app

client = TestClient(app)

VALID = {"alcohol": 13.2, "flavanoids": 2.8, "color_intensity": 5.0, "proline": 1000.0}


@pytest.fixture
def model_calls(monkeypatch):
    """Swap the model for a recorder, so a test can prove a rejected request never reached it."""
    calls = []

    class Recorder:
        def predict(self, rows):
            calls.append(rows)
            raise AssertionError("the model was called for an invalid request")

        predict_proba = predict

    monkeypatch.setattr(main, "model", Recorder())
    return calls


def test_health_returns_ok():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict_valid_wine_returns_class_and_probability():
    response = client.post("/predict", json=VALID)

    assert response.status_code == 200
    body = response.json()
    assert body["prediction"] in ["class_0", "class_1", "class_2"]
    assert isinstance(body["probability"], float)
    assert 0.0 <= body["probability"] <= 1.0


@pytest.mark.parametrize(
    "field, value",
    [
        ("alcohol", 3.0),
        ("alcohol", 25.0),
        ("flavanoids", -0.5),
        ("flavanoids", "high"),
        ("color_intensity", 0.0),
        ("proline", -5.0),
        ("proline", 5000.0),
    ],
)
def test_predict_rejects_invalid_value(field, value, model_calls):
    payload = {**VALID, field: value}

    response = client.post("/predict", json=payload)

    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", field]
    assert model_calls == []


def test_predict_rejects_extra_field(model_calls):
    payload = {**VALID, "region": "Piedmont"}

    response = client.post("/predict", json=payload)

    assert response.status_code == 422
    error = response.json()["detail"][0]
    assert error["type"] == "extra_forbidden"
    assert error["loc"] == ["body", "region"]
    assert model_calls == []


def test_predict_rejects_missing_field(model_calls):
    payload = {key: value for key, value in VALID.items() if key != "proline"}

    response = client.post("/predict", json=payload)

    assert response.status_code == 422
    error = response.json()["detail"][0]
    assert error["type"] == "missing"
    assert error["loc"] == ["body", "proline"]
    assert model_calls == []
