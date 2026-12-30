"""Export the trained XGBoost model so the demo page (docs/index.html) can run it
directly in the browser, with no server.

    python -m src.export_web

An XGBoost model is just a list of decision trees. To score a customer you
walk each tree from the root to a leaf (going left when feature < threshold,
otherwise right), add up the leaf values, add the starting score, and pass the
total through the sigmoid function to get a probability. That is simple enough
to re-implement in a few lines of JavaScript, so we dump the trees to
docs/model.js and the page does the rest.
"""

import json
import math

import joblib

from src.data import ROOT

OUT = ROOT / "docs" / "model.js"


def export():
    bundle = joblib.load(ROOT / "models" / "xgboost.joblib")
    model = bundle["model"]

    # Early stopping trains extra trees after the best one. Keep only the trees
    # up to best_iteration, exactly as predict_proba does.
    booster = model.get_booster()[: model.best_iteration + 1]
    raw = json.loads(booster.save_raw("json"))
    learner = raw["learner"]

    base_score = float(learner["learner_model_param"]["base_score"].strip("[]"))
    trees = []
    for t in learner["gradient_booster"]["model"]["trees"]:
        trees.append({
            "l": t["left_children"],     # index of left child, -1 for a leaf
            "r": t["right_children"],
            "f": t["split_indices"],     # which feature each node tests
            # split_conditions = threshold for internal nodes, leaf value for leaves
            "v": t["split_conditions"],
        })

    metrics = json.loads((ROOT / "reports" / "metrics.json").read_text())

    payload = {
        "features": bundle["features"],
        "baseMargin": math.log(base_score / (1 - base_score)),  # logit of base_score
        "threshold": bundle["threshold"],
        "trees": trees,
        "metrics": metrics["test_metrics"],
        "topFeatures": metrics["top_features"],
    }
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text("const MODEL = " + json.dumps(payload, separators=(",", ":")) + ";\n")
    print(f"wrote {OUT.relative_to(ROOT)}  ({OUT.stat().st_size / 1024:.0f} KB, {len(trees)} trees)")


if __name__ == "__main__":
    export()
