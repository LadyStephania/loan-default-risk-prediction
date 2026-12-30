import pandas as pd

from src.data import clean_data
from src.features import add_features, build_features


def make_customer(**overrides):
    row = {
        "LIMIT_BAL": 10000, "SEX": 1, "EDUCATION": 2, "MARRIAGE": 1, "AGE": 30,
        **{f"PAY_{i}": 0 for i in range(1, 7)},
        **{f"BILL_AMT{i}": 0 for i in range(1, 7)},
        **{f"PAY_AMT{i}": 0 for i in range(1, 7)},
    }
    row.update(overrides)
    return pd.DataFrame([row])


def test_clean_data_folds_unknown_codes():
    df = make_customer(EDUCATION=6, MARRIAGE=0)
    cleaned = clean_data(df)
    assert cleaned.loc[0, "EDUCATION"] == 4
    assert cleaned.loc[0, "MARRIAGE"] == 3


def test_months_late_and_max_delay():
    df = add_features(make_customer(PAY_1=2, PAY_2=1, PAY_3=-1))
    assert df.loc[0, "months_late"] == 2
    assert df.loc[0, "max_delay"] == 2


def test_utilisation_is_bill_over_limit():
    df = add_features(make_customer(BILL_AMT1=5000))
    # only one of six months has a bill: 5000 / 10000 = 0.5, averaged over 6
    assert df.loc[0, "max_utilisation"] == 0.5
    assert abs(df.loc[0, "avg_utilisation"] - 0.5 / 6) < 1e-9


def test_repay_ratio_handles_zero_bill():
    df = add_features(make_customer())  # everything is zero
    assert df.loc[0, "repay_ratio"] == 0  # no division-by-zero error


def test_build_features_one_hot_encodes_categories():
    df = build_features(make_customer())
    assert "SEX" not in df.columns
    assert "SEX_1" in df.columns and "EDUCATION_2" in df.columns
