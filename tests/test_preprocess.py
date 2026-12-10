import numpy as np
import pytest

from src.data import CATEGORICAL_FEATURES, NUMERIC_FEATURES
from src.train import build_models, build_preprocessor, split_data


@pytest.fixture(scope="module")
def train_test(data):
    X, y = data
    return split_data(X, y)


@pytest.fixture(scope="module")
def fitted_logistic(train_test):
    X_train, _, y_train, _ = train_test
    pipeline, _ = build_models()["logistic_regression"]
    return pipeline.fit(X_train, y_train)


def test_output_has_one_column_per_numeric_and_category(train_test):
    X_train = train_test[0]
    n_categories = sum(X_train[c].nunique() for c in CATEGORICAL_FEATURES)
    n_numeric = len(NUMERIC_FEATURES) + 2  # + charges_fiber e charges_dsl
    output = build_preprocessor().fit_transform(X_train)
    assert output.shape == (len(X_train), n_numeric + n_categories)


def test_missing_total_charges_is_treated_as_zero(train_test):
    X_train = train_test[0]
    preprocessor = build_preprocessor().fit(X_train)
    row = X_train.iloc[[0]].copy()
    row_nan, row_zero = row.copy(), row.copy()
    row_nan["total_charges"] = np.nan
    row_zero["total_charges"] = 0.0
    np.testing.assert_allclose(preprocessor.transform(row_nan), preprocessor.transform(row_zero))


def test_unseen_category_does_not_break_prediction(train_test, fitted_logistic):
    row = train_test[1].iloc[[0]].copy()
    row["contract"] = "Three year"  # não existe no treino
    proba = fitted_logistic.predict_proba(row)[0, 1]
    assert 0.0 <= proba <= 1.0


def test_scaler_is_fitted_on_train_only(data, train_test, fitted_logistic):
    X, _ = data
    X_train = train_test[0]
    scaler = fitted_logistic.named_steps["preprocess"].named_steps["columns"] \
        .named_transformers_["num"].named_steps["scaler"]
    tenure_mean = scaler.mean_[NUMERIC_FEATURES.index("tenure")]
    assert tenure_mean == pytest.approx(X_train["tenure"].mean())
    assert tenure_mean != pytest.approx(X["tenure"].mean(), abs=1e-6)
