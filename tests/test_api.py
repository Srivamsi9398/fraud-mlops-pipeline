import os

import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    d = tmp_path_factory.mktemp("mlflow")
    os.chdir(d)
    os.environ["MLFLOW_TRACKING_URI"] = f"sqlite:///{d}/mlflow.db"
    import mlflow
    mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
    (d / "data").mkdir()
    from fraud.features import build_features, time_split
    from fraud.simulate import simulate
    from fraud.train import train_and_maybe_promote
    tr, va, te = time_split(build_features(simulate(n_users=400, days=20, seed=3)))
    train_and_maybe_promote(tr, va, te, run_name="test")
    from fraud.serve import app
    with TestClient(app) as c:
        yield c


TX = dict(tx_id="t1", amount_log=6.2, amount_vs_user_median=9.0, hour=3, is_night=1, is_foreign=1,
          risky_category=1, tx_count_10m=3, tx_count_1h=5, amount_sum_1h=1400.0, secs_since_prev=60,
          user_tx_count=40, new_category_for_user=1, new_country_for_user=1)


def test_health(client):
    assert str(client.get("/health").json()["model_version"]) == "1"


def test_score_suspicious_vs_normal(client):
    bad = client.post("/score", json=TX).json()
    ok = client.post("/score", json={**TX, "tx_id": "t2", "amount_log": 3.5, "amount_vs_user_median": 1.0,
                                     "hour": 14, "is_night": 0, "is_foreign": 0, "risky_category": 0,
                                     "tx_count_10m": 0, "tx_count_1h": 0, "amount_sum_1h": 0,
                                     "secs_since_prev": 50000, "new_category_for_user": 0,
                                     "new_country_for_user": 0}).json()
    assert bad["fraud_probability"] > ok["fraud_probability"]


def test_rejects_invalid_input(client):
    assert client.post("/score", json={**TX, "hour": 30}).status_code == 422
