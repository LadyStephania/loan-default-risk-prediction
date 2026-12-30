"""Step 5 - Use the trained model on new customers.

    python -m src.predict data/sample_customers.csv

The input CSV needs the same raw columns as the training data (everything
except `default`). For each customer we print the predicted probability of
default and a High / Low risk flag based on the threshold chosen in training.
"""

import sys
from pathlib import Path

import joblib
import pandas as pd

from src.data import ROOT, clean_data
from src.features import build_features


def predict(df: pd.DataFrame, model_path: Path = ROOT / "models" / "xgboost.joblib"):
    bundle = joblib.load(model_path)

    X = build_features(clean_data(df))
    # One-hot encoding creates columns only for categories present in *this*
    # file. reindex() adds any missing ones as 0 and fixes the column order so
    # it matches what the model saw during training.
    X = X.reindex(columns=bundle["features"], fill_value=0)

    proba = bundle["model"].predict_proba(X)[:, 1]
    out = pd.DataFrame({
        "default_probability": proba.round(3),
        "risk": ["High" if p >= bundle["threshold"] else "Low" for p in proba],
    }, index=df.index)
    return out


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python -m src.predict <customers.csv>")
    print(predict(pd.read_csv(sys.argv[1])).to_string())
