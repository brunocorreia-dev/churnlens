import json

from src.data import load_data
from src.train import run, split_data


def test_split_is_80_20_and_stratified():
    X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)
    assert len(X_test) == round(len(X) * 0.2)
    assert abs(y_train.mean() - y_test.mean()) < 0.005


def test_run_writes_metrics_and_beats_baseline(tmp_path):
    path = tmp_path / "metrics.json"
    run(metrics_path=path)
    metrics = json.loads(path.read_text(encoding="utf-8"))

    baseline = metrics["models"]["baseline"]
    logistic = metrics["models"]["logistic_regression"]

    assert baseline["test"]["roc_auc"] == 0.5
    assert baseline["test"]["recall"] == 0.0
    assert len(logistic["cv"]["roc_auc_folds"]) == 5
    assert logistic["test"]["roc_auc"] > baseline["test"]["roc_auc"]
