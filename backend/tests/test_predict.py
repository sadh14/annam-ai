from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_predict_returns_labelled_prediction():
    response = client.post(
        "/predict",
        json={"attendance": 300, "previous_consumption": 280, "event": True},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["data_source"] == "sample data"
    assert 255 <= body["prediction"] <= 345  # 85% to 115% of 300
    assert body["recommended_quantity"] >= body["prediction"]


def test_predict_stays_inside_safety_band_for_odd_input():
    response = client.post(
        "/predict",
        json={"attendance": 100, "previous_consumption": 900, "event": False},
    )
    assert response.status_code == 200
    body = response.json()
    assert 85 <= body["prediction"] <= 115


def test_predict_rejects_zero_attendance():
    response = client.post(
        "/predict",
        json={"attendance": 0, "previous_consumption": 100, "event": False},
    )
    assert response.status_code == 422


def test_predict_rejects_missing_field():
    response = client.post("/predict", json={"attendance": 300})
    assert response.status_code == 422
