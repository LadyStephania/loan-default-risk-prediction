"""Step 3 - Train two models, compare them, and save the results.

Run from the project root:   python -m src.train

The two models
--------------
1. Logistic regression (baseline)
   Gives every feature one weight and adds them up to a risk score. Simple,
   fast and easy to explain, but it can only learn straight-line relationships.

2. XGBoost (gradient-boosted decision trees)
   Builds many small decision trees one after another. Each new tree focuses on
   the customers the previous trees got wrong, so the model gradually corrects
   its own mistakes. It can learn curved relationships and interactions
   (e.g. "high utilisation AND recent late payment") without being told to.

Always start with a simple baseline: if XGBoost can't beat it, the extra
complexity isn't worth it.

Data splits
-----------
    all data (30,000)
    |-- test (20%)       touched once at the end for the final scores
    `-- train (80%)
        |-- fit (80%)    the models learn from this
        `-- val (20%)    early stopping + choosing the decision threshold
"""

import json

import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.data import ROOT, RANDOM_STATE, clean_data, load_data, split_data
from src.evaluate import (
    best_f1_threshold,
    compute_metrics,
    plot_confusion,
    plot_permutation_importance,
    plot_pr,
    plot_roc,
)
from src.features import build_features

FIG_DIR = ROOT / "reports" / "figures"
MODEL_DIR = ROOT / "models"


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load -> clean -> engineer features. build_features works row by row
    #    (nothing is "learned" from the data), so doing it before the split
    #    does not leak information from the test set.
    df = clean_data(load_data())
    target = df["default"]
    X_all = build_features(df.drop(columns=["default"]))
    X_all["default"] = target

    X_train, X_test, y_train, y_test = split_data(X_all)
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train, y_train, test_size=0.2, stratify=y_train, random_state=RANDOM_STATE
    )
    print(f"fit={len(X_fit)}  val={len(X_val)}  test={len(X_test)}  "
          f"features={X_fit.shape[1]}  default rate={y_train.mean():.3f}")

    # 2. Baseline: logistic regression. StandardScaler puts every feature on the
    #    same scale (mean 0, std 1); without it the huge money columns would
    #    dominate the optimisation.
    logreg = make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)
    )
    logreg.fit(X_fit, y_fit)

    # 3. XGBoost. Key settings:
    #    n_estimators=2000 + early_stopping_rounds=50
    #        Allow up to 2000 trees, but stop as soon as the validation AUC has
    #        not improved for 50 rounds. This prevents overfitting.
    #    learning_rate=0.03   each tree makes only a small correction (safer).
    #    max_depth=4          shallow trees, each one can only learn simple rules.
    #    subsample / colsample_bytree=0.8
    #        Each tree sees a random 80% of rows and columns, which adds
    #        diversity and reduces overfitting.
    xgb = XGBClassifier(
        n_estimators=2000,
        learning_rate=0.03,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=5,
        eval_metric="auc",
        early_stopping_rounds=50,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    xgb.fit(X_fit, y_fit, eval_set=[(X_val, y_val)], verbose=False)
    print(f"XGBoost stopped at {xgb.best_iteration + 1} trees")

    models = {"Logistic regression": logreg, "XGBoost": xgb}

    # 4. Pick each model's decision threshold on the VALIDATION set, then
    #    score on the untouched TEST set.
    results, test_probas, thresholds = {}, {}, {}
    for name, model in models.items():
        thresholds[name] = best_f1_threshold(y_val, model.predict_proba(X_val)[:, 1])
        test_probas[name] = model.predict_proba(X_test)[:, 1]
        results[name] = compute_metrics(y_test, test_probas[name], thresholds[name])
        print(f"{name:20s}", results[name])

    # 5. Charts
    plot_roc(y_test, test_probas, FIG_DIR / "roc_curve.png")
    plot_pr(y_test, test_probas, FIG_DIR / "pr_curve.png")
    plot_confusion(
        y_test, test_probas["XGBoost"], thresholds["XGBoost"],
        FIG_DIR / "confusion_matrix.png",
        f"XGBoost at threshold {thresholds['XGBoost']:.2f}",
    )
    top_features = plot_permutation_importance(
        xgb, X_test, y_test, FIG_DIR / "feature_importance.png"
    )

    # 6. Save results and the model (plus what predict.py needs to reuse it)
    (ROOT / "reports" / "metrics.json").write_text(
        json.dumps({"test_metrics": results, "top_features": top_features}, indent=2)
    )
    joblib.dump(
        {
            "model": xgb,
            "features": list(X_fit.columns),
            "threshold": thresholds["XGBoost"],
        },
        MODEL_DIR / "xgboost.joblib",
    )
    print("saved: reports/metrics.json, reports/figures/*.png, models/xgboost.joblib")


if __name__ == "__main__":
    main()
