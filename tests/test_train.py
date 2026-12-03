import mlflow
from mlflow.tracking import MlflowClient

from mlops_serving import train
from mlops_serving.api import load_model


def test_time_split_is_chronological(tiny_df):
    tr, te = train.time_split(tiny_df.sample(frac=1, random_state=1))
    assert tr["Time"].max() < te["Time"].min()
    assert len(tr) + len(te) == len(tiny_df)


def test_train_logs_to_mlflow_and_registry(tiny_df, tmp_path, monkeypatch, sample_txn):
    monkeypatch.chdir(tmp_path)
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'mlflow.db'}")
    run_id, metrics, _ = train.train_and_log(tiny_df, {"max_iter": 20, "random_state": 0})
    run = MlflowClient().get_run(run_id)
    assert run.data.params["max_iter"] == "20"
    assert run.data.metrics["pr_auc"] == metrics["pr_auc"]
    assert metrics["roc_auc"] > 0.8
    model = load_model(f"models:/{train.MODEL_NAME}@{train.ALIAS}")
    assert model.predict_proba([list(sample_txn.values())]).shape == (1, 2)
