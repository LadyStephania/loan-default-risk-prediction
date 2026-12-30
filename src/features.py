"""Step 2 - Feature engineering.

Raw columns tell the model *what happened each month*. Credit analysts care
about *patterns* - how often someone is late, how much of their limit they use,
and whether they pay back what they borrow. We build those summary features
here so both models can use them directly.

Every function takes a DataFrame and returns a new one (the input is not
modified), which makes the steps easy to test.
"""

import pandas as pd

PAY_COLS = [f"PAY_{i}" for i in range(1, 7)]
BILL_COLS = [f"BILL_AMT{i}" for i in range(1, 7)]
PAYAMT_COLS = [f"PAY_AMT{i}" for i in range(1, 7)]
CATEGORICAL_COLS = ["SEX", "EDUCATION", "MARRIAGE"]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # --- Repayment behaviour -------------------------------------------------
    # PAY_x > 0 means the customer was late that month.
    df["months_late"] = (df[PAY_COLS] > 0).sum(axis=1)
    df["max_delay"] = df[PAY_COLS].max(axis=1)
    df["avg_delay"] = df[PAY_COLS].clip(lower=0).mean(axis=1)

    # --- Credit utilisation --------------------------------------------------
    # Bill divided by credit limit: 1.0 means the card is maxed out.
    utilisation = df[BILL_COLS].div(df["LIMIT_BAL"], axis=0)
    df["avg_utilisation"] = utilisation.mean(axis=1)
    df["max_utilisation"] = utilisation.max(axis=1)

    # --- Repayment ratio -----------------------------------------------------
    # Total paid over 6 months relative to total billed. Low = paying little of
    # what they owe. We add 1 to the denominator to avoid dividing by zero, and
    # clip so one huge payment cannot dominate.
    total_billed = df[BILL_COLS].clip(lower=0).sum(axis=1)
    total_paid = df[PAYAMT_COLS].sum(axis=1)
    df["repay_ratio"] = (total_paid / (total_billed + 1)).clip(upper=5)

    # --- Trend ---------------------------------------------------------------
    # Is the bill growing? BILL_AMT1 is the latest month, BILL_AMT6 the oldest.
    df["bill_trend"] = (df["BILL_AMT1"] - df["BILL_AMT6"]) / df["LIMIT_BAL"]

    return df


def encode(df: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode SEX / EDUCATION / MARRIAGE.

    These columns are *labels* (education=3 is not "3x" education=1), so we turn
    each category into its own 0/1 column. Logistic regression needs this to
    avoid reading the numbers as a scale.
    """
    return pd.get_dummies(df, columns=CATEGORICAL_COLS, dtype=int)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Full feature pipeline: engineer new columns, then encode categories."""
    return encode(add_features(df))
