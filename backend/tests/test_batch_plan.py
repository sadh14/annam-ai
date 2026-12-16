from fastapi.testclient import TestClient

from app.main import app
from app.planning import build_batch_plan

client = TestClient(app)


def test_plan_splits_70_20_10():
    plan = build_batch_plan(100)
    assert plan["initial_batch"] == 70
    assert plan["reserve_batch"] == 20
    assert plan["rapid_batch"] == 10


def test_plan_never_loses_meals_on_odd_totals():
    for total in [1, 7, 101, 333, 999]:
        plan = build_batch_plan(total)
        parts = plan["initial_batch"] + plan["reserve_batch"] + plan["rapid_batch"]
        assert parts == total


def test_batch_plan_endpoint():
    response = client.post("/batch-plan", json={"recommended_quantity": 315})
    assert response.status_code == 200
    body = response.json()
    assert body["total"] == 315
    assert body["initial_batch"] + body["reserve_batch"] + body["rapid_batch"] == 315


def test_batch_plan_rejects_zero():
    response = client.post("/batch-plan", json={"recommended_quantity": 0})
    assert response.status_code == 422
