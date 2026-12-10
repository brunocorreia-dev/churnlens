import json

import joblib
import pytest

from src.train import run, select_best, split_data


def test_split_is_80_20_and_stratified(data):
    X, y = data
    X_train, X_test, y_train, y_test = split_data(X, y)
    assert len(X_test) == round(len(X) * 0.2)
    assert abs(y_train.mean() - y_test.mean()) < 0.005


def cv(mean, std=0.01):
    return {"roc_auc_mean": mean, "roc_auc_std": std}


def test_select_best_keeps_logistic_on_technical_tie():
    results = {"logistic_regression": cv(0.845), "gradient_boosting": cv(0.850)}
    assert select_best(results) == "logistic_regression"


def test_select_best_picks_clearly_better_model():
    results = {"logistic_regression": cv(0.845), "gradient_boosting": cv(0.870)}
    assert select_best(results) == "gradient_boosting"


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    folder = tmp_path_factory.mktemp("models")
    metrics_path, model_path = folder / "metrics.json", folder / "model.joblib"
    run(metrics_path=metrics_path, model_path=model_path)
    return json.loads(metrics_path.read_text(encoding="utf-8")), model_path


def test_run_compares_all_models_and_beats_baseline(trained):
    metrics, _ = trained
    models = metrics["models"]
    assert set(models) == {"baseline", "logistic_regression", "random_forest", "gradient_boosting"}
    assert models["baseline"]["test"]["roc_auc"] == 0.5
    assert models["baseline"]["test"]["recall"] == 0.0
    for name, result in models.items():
        assert len(result["cv"]["roc_auc_folds"]) == 5
        if name != "baseline":
            assert result["test"]["roc_auc"] > 0.8


def test_saved_model_is_the_selected_one_and_predicts(data, trained):
    metrics, model_path = trained
    X, _ = data
    model = joblib.load(model_path)
    selected = metrics["selected_model"]["name"]
    assert selected in metrics["models"] and selected != "baseline"
    proba = model.predict_proba(X.head(5))[:, 1]
    assert ((proba >= 0) & (proba <= 1)).all()


def test_selected_model_has_tuned_threshold(trained):
    metrics, model_path = trained
    selected = metrics["selected_model"]
    threshold = selected["threshold"]
    assert 0.0 < threshold < 1.0 and threshold != 0.5
    assert joblib.load(model_path).best_threshold_ == pytest.approx(threshold, abs=1e-4)


def test_tuned_threshold_raises_recall_over_default(trained):
    metrics, _ = trained
    selected = metrics["selected_model"]
    default = metrics["models"][selected["name"]]["test"]
    assert selected["test"]["recall"] > default["recall"]
