"""Step 1 - Load and clean the data.

Dataset: UCI "Default of Credit Card Clients" (30,000 cardholders in Taiwan, 2005).
Each row is one customer. The target column `default` is 1 if the customer
failed to pay their bill the following month, otherwise 0.

Column guide
------------
LIMIT_BAL            credit limit (NT dollars)
SEX                  1 = male, 2 = female
EDUCATION            1 = graduate school, 2 = university, 3 = high school, 4 = other
MARRIAGE             1 = married, 2 = single, 3 = other
AGE                  age in years
PAY_1 ... PAY_6      repayment status for the last 6 months (PAY_1 = most recent)
                       -2 = no consumption, -1 = paid in full, 0 = revolving credit,
                        1 = payment 1 month late, 2 = 2 months late, ... 8+ = very late
BILL_AMT1 ... 6      bill statement amount for each of the last 6 months
PAY_AMT1 ... 6       amount the customer actually paid each month
default              TARGET: 1 = defaulted next month
"""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "raw" / "credit_default.csv"
TARGET = "default"
RANDOM_STATE = 42


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    """Read the CSV into a DataFrame."""
    return pd.read_csv(path)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Fix the few data-quality problems in the raw file.

    The dataset documentation only defines EDUCATION codes 1-4 and MARRIAGE
    codes 1-3, but the file also contains 0, 5 and 6 (EDUCATION) and 0
    (MARRIAGE). We fold those unknown codes into the existing "other" group
    instead of dropping rows, so we keep all 30,000 customers.
    """
    df = df.copy()
    df["EDUCATION"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    df["MARRIAGE"] = df["MARRIAGE"].replace({0: 3})
    return df


def split_data(df: pd.DataFrame, test_size: float = 0.2):
    """Split into train and test sets.

    `stratify=y` keeps the default rate (~22%) the same in both sets. Without
    it, a random split could give the test set noticeably more or fewer
    defaulters, which would make the scores unreliable.

    The test set is only used once, at the very end, to report honest results.
    """
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    return train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=RANDOM_STATE
    )
