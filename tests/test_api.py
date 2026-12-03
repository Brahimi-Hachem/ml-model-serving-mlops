import pytest
from fastapi.testclient import TestClient

from mlops_serving.api import create_app


@pytest.fixture
def client(tiny_model):
    with TestClient(create_app(model=tiny_model)) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_predict_returns_probability(client, sample_txn):
    r = client.post("/predict", json=sample_txn)
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["fraud_probability"] <= 1.0
    assert isinstance(body["is_fraud"], bool)



def test_predict_flags_obvious_fraud(client, sample_txn):
    sample_txn.update(V1=3.0, V2=3.0)
    assert client.post("/predict", json=sample_txn).json()["fraud_probability"] > 0.5


def test_missing_field_rejected(client, sample_txn):
    del sample_txn["V5"]
    assert client.post("/predict", json=sample_txn).status_code == 422


def test_negative_amount_rejected(client, sample_txn):
    sample_txn["Amount"] = -1
    assert client.post("/predict", json=sample_txn).status_code == 422

def test_amount_exceeds_upper_limit_rejected(client, sample_txn):
    sample_txn["Amount"] = 60000  # Amount exceeds the upper limit of 50000
    assert client.post("/predict", json=sample_txn).status_code == 422


def test_unknown_field_rejected(client, sample_txn):
    sample_txn["Surprise"] = 1
    assert client.post("/predict", json=sample_txn).status_code == 422


def test_wrong_type_rejected(client, sample_txn):
    sample_txn["V3"] = "abc"
    assert client.post("/predict", json=sample_txn).status_code == 422
