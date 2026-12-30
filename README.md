# Loan Default Risk Prediction

Predicting whether a credit card customer will **default next month**, using six months of billing and repayment history. Compares a logistic regression baseline against an **XGBoost** model and explains what drives the predictions.

**[Try the live demo](https://ladystephania.github.io/loan-default-risk-prediction/)**: enter a customer's history and watch the estimate change.

![ROC curve](reports/figures/roc_curve.png)

## Live demo

**[Try it here: ladystephania.github.io/loan-default-risk-prediction](https://ladystephania.github.io/loan-default-risk-prediction/)**

Enter a customer's billing and repayment history and see their estimated chance of defaulting next month. The trained XGBoost model runs **in your browser** (no server), and its output matches the Python model to 6 decimal places. The page lives in [`docs/`](docs/).

To run it locally: `cd docs && python -m http.server 8000`, then open <http://localhost:8000>. After retraining, rebuild the page's model with `python -m src.export_web` and run `node tests/parity_check.js` to confirm it still matches Python.

## Results

Scores are on a held-out test set of 6,000 customers that the models never saw during training or tuning.

| Model | ROC-AUC | PR-AUC | KS | Precision | Recall |
|---|---|---|---|---|---|
| Logistic regression (baseline) | 0.746 | 0.508 | 0.391 | 0.50 | 0.54 |
| **XGBoost** | **0.783** | **0.564** | **0.430** | **0.56** | **0.52** |

What this means in practice (XGBoost, decision threshold 0.33):

- The riskiest 10% of customers by score default **70%** of the time, compared with 22% overall. The safest half default only **9%** of the time.
- Of 1,233 customers flagged as high risk, 688 really defaulted (56% precision). It catches 688 of 1,327 real defaulters (52% recall).
- Plain accuracy is 80%, but only ~22% of customers default, so "always predict no default" already scores 78%. That is why the project reports ranking metrics instead.

**It is not a perfect model.** About half of defaulters are missed, because billing history alone does not contain everything that causes a default.

### What drives the prediction

![Feature importance](reports/figures/feature_importance.png)

Last month's repayment status (`PAY_1`) is the strongest signal by far, followed by the latest bill and how close the customer is to their credit limit. Several engineered features (`max_utilisation`, `max_delay`, `months_late`, `repay_ratio`) are in the top 10.

## Dataset

[UCI *Default of Credit Card Clients*](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients): 30,000 customers of a Taiwanese bank (2005), 22% of whom defaulted. The CSV is included in `data/raw/`.

## How it works

| Step | File | What it does |
|---|---|---|
| 1 | [`src/data.py`](src/data.py) | Loads the CSV, fixes undocumented category codes, makes a stratified train/test split |
| 2 | [`src/features.py`](src/features.py) | Builds features: months late, worst delay, credit utilisation, repayment ratio, bill trend |
| 3 | [`src/train.py`](src/train.py) | Trains both models, uses a validation set for early stopping and for choosing the threshold |
| 4 | [`src/evaluate.py`](src/evaluate.py) | Metrics (ROC-AUC, PR-AUC, KS, precision/recall) and charts |
| 5 | [`src/predict.py`](src/predict.py) | Scores new customers with the saved model |
| 6 | [`src/export_web.py`](src/export_web.py) | Exports the trees so [`docs/index.html`](docs/index.html) can run the model in the browser |

For a plain-English walkthrough of every step with outputs, open [`notebooks/walkthrough.ipynb`](notebooks/walkthrough.ipynb).

**Algorithms.** The baseline is logistic regression (a weighted sum of the features). The main model is XGBoost, which builds hundreds of small decision trees in sequence, each one correcting the mistakes of the previous ones. Training stops early when the validation score stops improving, to avoid overfitting.

## Quick start

```bash
git clone https://github.com/LadyStephania/loan-default-risk-prediction.git
cd loan-default-risk-prediction
pip install -r requirements.txt

python -m src.train                              # trains, writes reports/ and models/
python -m src.predict data/sample_customers.csv  # scores 6 example customers
pytest                                           # runs the tests
```

## Limitations

- Data comes from one bank in one country and year. Re-validate before using it anywhere else.
- `SEX`, `MARRIAGE` and `AGE` are included for completeness. A real lending product would be legally restricted from using protected attributes like these and would need fairness testing.
- The decision threshold balances precision and recall equally. A real lender would set it from the actual cost of a missed default versus a wrongly rejected customer.

## Ideas for next steps

- Hyperparameter tuning (Optuna / `RandomizedSearchCV`)
- SHAP values for per-customer explanations
- Probability calibration check
- A small Streamlit or FastAPI demo around `src/predict.py`
