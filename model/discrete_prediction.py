"""Predict which eligible customers are likely to make a repeat purchase.

Uses a binary logistic model because the outcome is discrete:
repeat_purchase = 1 or 0. The specification follows the regression model and
adds a scaled quadratic recency term to capture the observed nonlinear decline
in repeat-purchase likelihood as inactivity grows.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "logistic_customer_features.csv"
OUTPUT = ROOT / "model" / "discrete_prediction_results"
PREDICTORS = [
    "recency",
    "frequency",
    "average_order_value",
    "product_variety",
    "customer_tenure",
]
RANDOM_SEED = 42
TEST_FRACTION = 0.25


def make_design(frame):
    """Create the improved regression-based specification for every split."""
    x = frame[PREDICTORS].astype(float).copy()
    x["recency"] = x["recency"] / 30
    x["customer_tenure"] = x["customer_tenure"] / 30
    x["average_order_value"] = np.log(x["average_order_value"])
    x["product_variety"] = np.log(x["product_variety"])
    x["recency_squared"] = x["recency"] ** 2
    x["frequency_squared"] = x["frequency"] ** 2
    x["frequency_log"] = np.log1p(x["frequency"])
    return sm.add_constant(x, has_constant="add")


def auc_score(y_true, scores):
    """Calculate ROC AUC from ranks without adding another dependency."""
    y_true = np.asarray(y_true, dtype=int)
    scores = np.asarray(scores, dtype=float)
    positives = y_true == 1
    negatives = y_true == 0
    if not positives.any() or not negatives.any():
        return float("nan")
    ranks = pd.Series(scores).rank(method="average").to_numpy()
    return float((ranks[positives].sum() - positives.sum() * (positives.sum() + 1) / 2)
                 / (positives.sum() * negatives.sum()))


def metrics(y_true, probabilities, threshold=0.5):
    y_true = np.asarray(y_true, dtype=int)
    predicted = (np.asarray(probabilities) >= threshold).astype(int)
    tp = int(((predicted == 1) & (y_true == 1)).sum())
    tn = int(((predicted == 0) & (y_true == 0)).sum())
    fp = int(((predicted == 1) & (y_true == 0)).sum())
    fn = int(((predicted == 0) & (y_true == 1)).sum())
    return {
        "n": len(y_true),
        "accuracy": (tp + tn) / len(y_true),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "specificity": tn / (tn + fp) if tn + fp else 0.0,
        "roc_auc": auc_score(y_true, probabilities),
        "true_positive": tp,
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
    }


def main():
    data = pd.read_csv(SOURCE, dtype={"CustomerID": "string", "country": "string"})
    required = ["CustomerID", "repeat_purchase"] + PREDICTORS
    if data[required].isna().any().any() or data["CustomerID"].duplicated().any():
        raise ValueError("Customer data must have one complete row per customer.")
    if not data["repeat_purchase"].isin([0, 1]).all():
        raise ValueError("repeat_purchase must contain only 0 and 1.")
    if not data["average_order_value"].gt(0).all() or not data["product_variety"].gt(0).all():
        raise ValueError("Logged predictors must be positive.")

    rng = np.random.default_rng(RANDOM_SEED)
    train_parts, test_parts = [], []
    for outcome, group in data.groupby("repeat_purchase", sort=True):
        indexes = group.index.to_numpy()
        rng.shuffle(indexes)
        split = int(len(indexes) * (1 - TEST_FRACTION))
        train_parts.extend(indexes[:split])
        test_parts.extend(indexes[split:])
    train = data.loc[sorted(train_parts)].copy()
    test = data.loc[sorted(test_parts)].copy()

    train_fit = sm.GLM(train["repeat_purchase"], make_design(train), family=sm.families.Binomial()).fit()
    test_probability = train_fit.predict(make_design(test))
    test_metrics = metrics(test["repeat_purchase"], test_probability)

    final_fit = sm.GLM(data["repeat_purchase"], make_design(data), family=sm.families.Binomial()).fit()
    data["repeat_purchase_probability"] = final_fit.predict(make_design(data))
    data["predicted_repeat_purchase"] = (data["repeat_purchase_probability"] >= 0.5).astype("int64")
    data["likelihood_band"] = pd.cut(
        data["repeat_purchase_probability"],
        bins=[-np.inf, 0.25, 0.50, 0.75, np.inf],
        labels=["Low", "Moderate", "High", "Very high"],
    )

    OUTPUT.mkdir(parents=True, exist_ok=True)
    predictions = data[["CustomerID", "repeat_purchase", "repeat_purchase_probability",
                        "predicted_repeat_purchase", "likelihood_band"] + PREDICTORS]
    predictions.sort_values("repeat_purchase_probability", ascending=False).to_csv(
        OUTPUT / "customer_repeat_purchase_predictions.csv", index=False
    )
    pd.DataFrame([test_metrics]).to_csv(OUTPUT / "holdout_metrics.csv", index=False)
    final_fit.summary().as_text()
    (OUTPUT / "model_summary.txt").write_text(final_fit.summary().as_text(), encoding="utf-8")
    report = [
        "DISCRETE REPEAT-PURCHASE PREDICTION",
        "Model: improved binary logistic regression; positive class: repeat_purchase = 1.",
        f"Customers: {len(data):,}; train: {len(train):,}; test: {len(test):,}.",
        f"Random seed: {RANDOM_SEED}; test fraction: {TEST_FRACTION:.0%}; classification threshold: 0.50.",
        "Predictors: " + ", ".join(PREDICTORS) + "; added nonlinear recency and frequency terms.",
        "",
        "HOLDOUT PERFORMANCE",
        pd.Series(test_metrics).to_string(float_format=lambda x: f"{x:.4f}"),
        "",
        "Use customer_repeat_purchase_predictions.csv to target customers with the highest probability.",
        "A probability is a ranking score, not a guarantee; the 0.50 label is a default decision threshold.",
    ]
    (OUTPUT / "prediction_report.txt").write_text("\n".join(report), encoding="utf-8")
    print("\n".join(report))


if __name__ == "__main__":
    main()
