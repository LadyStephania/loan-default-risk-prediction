"""Step 4 - Measure how good the models are, and draw the charts.

Why not just "accuracy"?
Only ~22% of customers default. A useless model that predicts "nobody defaults"
would be 78% accurate. So we use metrics that care about *ranking risky
customers above safe ones*:

ROC-AUC  Chance that a random defaulter gets a higher risk score than a random
         non-defaulter. 0.5 = coin flip, 1.0 = perfect.
PR-AUC   Area under the precision/recall curve. More honest than ROC-AUC when
         the positive class is rare. A random model scores ~0.22 here.
KS       Largest gap between the score distributions of defaulters and
         non-defaulters. The standard "separation" number used in credit risk.
Precision/Recall at a threshold
         Precision = of customers we flag, how many really default.
         Recall    = of customers who default, how many we caught.
"""

import matplotlib

matplotlib.use("Agg")  # draw to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

# Chart style: matches the demo page (docs/index.html) - warm paper background,
# near-black ink, a serif typeface, and no box around the plot.
PAPER, INK, MUTED, RULE = "#f7f5f0", "#1f1d1a", "#6a655c", "#d9d4c9"
GREY, ALERT = "#9a9488", "#a3361f"
GOLD, PEACH = "#b8821a", "#eb9f78"
plt.rcParams.update({
    "figure.facecolor": PAPER, "savefig.facecolor": PAPER, "axes.facecolor": PAPER,
    "font.family": "serif",
    "font.serif": ["Charter", "Iowan Old Style", "Georgia", "DejaVu Serif"],
    "text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlelocation": "left", "axes.titleweight": "bold", "axes.titlesize": 12,
    "axes.grid": True, "grid.color": RULE, "grid.linewidth": 0.6,
    "legend.frameon": False,
})
# Series colours: the baseline is peach, the main model is gold.
SERIES = {"Logistic regression": PEACH, "XGBoost": GOLD}
PEACH_GOLD = LinearSegmentedColormap.from_list("peach_gold", ["#f3c3a3", GOLD])
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
)


def best_f1_threshold(y_true, proba) -> float:
    """Pick the probability cut-off that gives the best F1 score.

    The default cut-off of 0.5 is too high when only 22% of customers default:
    the model would rarely say "default". F1 balances precision and recall.
    Call this on *validation* data, never on the test set.
    """
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    f1 = 2 * precision * recall / (precision + recall + 1e-12)
    # precision/recall have one more entry than thresholds, so drop the last
    return float(thresholds[np.argmax(f1[:-1])])


def compute_metrics(y_true, proba, threshold: float) -> dict:
    fpr, tpr, _ = roc_curve(y_true, proba)
    pred = (proba >= threshold).astype(int)
    return {
        "roc_auc": round(float(roc_auc_score(y_true, proba)), 4),
        "pr_auc": round(float(average_precision_score(y_true, proba)), 4),
        "ks": round(float(np.max(tpr - fpr)), 4),
        "threshold": round(float(threshold), 4),
        "precision": round(float(precision_score(y_true, pred)), 4),
        "recall": round(float(recall_score(y_true, pred)), 4),
        "f1": round(float(f1_score(y_true, pred)), 4),
    }


def plot_roc(y_true, probas: dict, path):
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, p in probas.items():
        fpr, tpr, _ = roc_curve(y_true, p)
        ax.plot(fpr, tpr, color=SERIES[name], lw=2.8 if name == "XGBoost" else 2.4,
                label=f"{name} (AUC {roc_auc_score(y_true, p):.3f})")
    ax.plot([0, 1], [0, 1], color=MUTED, ls=":", lw=1.2, label="Random guess")
    ax.set(xlabel="False positive rate", ylabel="True positive rate",
           title="ROC curve (test set)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_pr(y_true, probas: dict, path):
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, p in probas.items():
        prec, rec, _ = precision_recall_curve(y_true, p)
        ax.plot(rec, prec, color=SERIES[name], lw=2.8 if name == "XGBoost" else 2.4,
                label=f"{name} (AP {average_precision_score(y_true, p):.3f})")
    ax.axhline(np.mean(y_true), color=MUTED, ls=":", lw=1.2,
               label=f"Random guess ({np.mean(y_true):.2f})")
    ax.set(xlabel="Recall", ylabel="Precision",
           title="Precision-recall curve (test set)")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusion(y_true, proba, threshold, path, title):
    pred = (proba >= threshold).astype(int)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ConfusionMatrixDisplay.from_predictions(
        y_true, pred, display_labels=["Repaid", "Default"],
        cmap=LinearSegmentedColormap.from_list("paper_gold", [PAPER, "#e2b45c"]),
        colorbar=False, ax=ax, values_format="d",
    )
    ax.grid(False)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_permutation_importance(model, X, y, path, top_n=15):
    """Which features matter most?

    Permutation importance shuffles one column at a time and measures how much
    the ROC-AUC drops. A big drop means the model relied on that feature.
    It works for any model, so the comparison between models stays fair.
    """
    result = permutation_importance(
        model, X, y, scoring="roc_auc", n_repeats=5, random_state=42, n_jobs=1
    )
    order = np.argsort(result.importances_mean)[-top_n:]
    fig, ax = plt.subplots(figsize=(7, 5.5))
    means = result.importances_mean[order]
    # shade each bar from peach (small) to gold (large)
    colours = PEACH_GOLD(means / means.max())
    ax.barh(X.columns[order], means, xerr=result.importances_std[order], color=colours,
            error_kw={"ecolor": INK, "elinewidth": 1.0, "capsize": 2})
    ax.grid(axis="y", visible=False)
    ax.set(xlabel="Drop in ROC-AUC when feature is shuffled",
           title=f"Top {top_n} features (XGBoost)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return {c: round(float(v), 4) for c, v in
            zip(X.columns[order][::-1], result.importances_mean[order][::-1])}
