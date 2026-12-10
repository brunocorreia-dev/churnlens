"""Testes da API: validação da entrada e previsões iguais às do modelo salvo."""

import math

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import EXAMPLE, Customer, app, load_model
from src.data import FEATURES


@pytest.fixture(scope="module")
def client():
    # O `with` roda o lifespan, que carrega o modelo.
    with TestClient(app) as client:
        yield client


@pytest.fixture(scope="module")
def model():
    return load_model()


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_schema_has_same_fields_as_training():
    assert list(Customer.model_fields) == FEATURES


def test_predict_valid(client):
    response = client.post("/predict", json=EXAMPLE)
    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"churn_probability", "churn", "threshold"}
    assert 0 <= body["churn_probability"] <= 1
    assert body["churn"] == (body["churn_probability"] >= body["threshold"])


def test_predict_matches_model(client, model, data):
    """A API devolve o mesmo que o modelo salvo chamado direto, linha a linha."""
    X, _ = data
    rows = X.sample(20, random_state=0)
    expected_proba = model.predict_proba(rows)[:, 1]
    expected_churn = model.predict(rows)

    for (_, row), proba, churn in zip(rows.iterrows(), expected_proba, expected_churn):
        payload = row.to_dict()
        if pd.isna(payload["total_charges"]):
            payload["total_charges"] = None
        body = client.post("/predict", json=payload).json()
        assert body["churn_probability"] == pytest.approx(proba, abs=1e-12)
        assert body["churn"] == bool(churn)


def test_threshold_is_the_tuned_one(client, model):
    body = client.post("/predict", json=EXAMPLE).json()
    assert body["threshold"] == round(float(model.best_threshold_), 4)
    assert body["threshold"] != 0.5


@pytest.mark.parametrize("total_charges", [None, "missing"])
def test_total_charges_optional(client, model, total_charges):
    """Cliente novo (tenure = 0) sem total_charges: tratado como 0, como no treino."""
    payload = {**EXAMPLE, "tenure": 0}
    if total_charges == "missing":
        del payload["total_charges"]
    else:
        payload["total_charges"] = total_charges

    response = client.post("/predict", json=payload)
    assert response.status_code == 200

    as_zero = pd.DataFrame([{**EXAMPLE, "tenure": 0, "total_charges": 0.0}])[FEATURES]
    expected = model.predict_proba(as_zero)[0, 1]
    assert response.json()["churn_probability"] == pytest.approx(expected)
    assert not math.isnan(response.json()["churn_probability"])


def test_missing_field(client):
    payload = {k: v for k, v in EXAMPLE.items() if k != "contract"}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


@pytest.mark.parametrize(
    "field, value",
    [
        ("contract", "Weekly"),
        ("internet_service", "fiber optic"),
        ("payment_method", "Pix"),
        ("senior_citizen", 2),
    ],
)
def test_invalid_category(client, field, value):
    response = client.post("/predict", json={**EXAMPLE, field: value})
    assert response.status_code == 422


@pytest.mark.parametrize(
    "field, value",
    [("tenure", -1), ("monthly_charges", -10.0), ("monthly_charges", 0), ("total_charges", -1.0)],
)
def test_invalid_number(client, field, value):
    response = client.post("/predict", json={**EXAMPLE, field: value})
    assert response.status_code == 422


def test_extra_field_rejected(client):
    response = client.post("/predict", json={**EXAMPLE, "gender": "Female"})
    assert response.status_code == 422
