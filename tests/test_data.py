from src.data import FEATURES, load_data


def test_load_data_shape_and_columns():
    X, y = load_data()
    assert len(X) == len(y) == 7043
    assert list(X.columns) == FEATURES


def test_target_is_binary_with_expected_churn_rate():
    _, y = load_data()
    assert set(y.unique()) == {0, 1}
    assert round(y.mean(), 4) == 0.2654


def test_total_charges_blanks_become_nan_only_for_new_customers():
    X, _ = load_data()
    missing = X["total_charges"].isna()
    assert X["total_charges"].dtype == "float64"
    assert missing.sum() == 11
    assert (X.loc[missing, "tenure"] == 0).all()
