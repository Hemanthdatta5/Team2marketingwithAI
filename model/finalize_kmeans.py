"""Finalize the selected RFM segmentation. Run: python model/finalize_kmeans.py

Requires pandas, numpy, scipy, scikit-learn, joblib, matplotlib, and threadpoolctl.
"""

import json
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
import sklearn
from scipy.stats import chi2_contingency, norm
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, StrMethodFormatter


root = Path(__file__).resolve().parents[1]
output = root / "model" / "kmeans_final"
source = root / "features" / "kmeans_customer_segmentation.csv"
features = ["recency", "frequency", "monetary"]
segments = ["Less recent, low frequency", "More recent, occasional", "Recent, frequent, high spend"]
colors = ["#355C9A", "#AB5027", "#007E70"]
seed = 211

# Read observation features alone for fitting and fix the labels before reading outcomes.
customers = pd.read_csv(source, usecols=["CustomerID", *features],
                        dtype={"CustomerID": "string"}).set_index("CustomerID").sort_index()
if (len(customers) != 2807 or not customers.index.is_unique or customers.index.hasnans
        or not np.isfinite(customers.to_numpy()).all() or not customers.gt(0).all().all()
        or customers["frequency"].sum() != 7970
        or round(customers["monetary"].sum(), 2) != 3546175.38):
    raise ValueError("The observation data do not match the selected cohort.")

transformed = customers.assign(frequency=np.log1p(customers["frequency"]),
                               monetary=np.log(customers["monetary"]))[features]
with threadpool_limits(limits=1):
    scaler = StandardScaler().fit(transformed)
    values = scaler.transform(transformed)
    model = KMeans(n_clusters=3, init="k-means++", n_init=20, random_state=seed,
                   max_iter=500, algorithm="lloyd").fit(values)

raw_labels = pd.Series(model.labels_, index=customers.index)
order = customers.groupby(raw_labels)["monetary"].median().sort_values(kind="stable").index
id_map = {int(raw): i for i, raw in enumerate(order, start=1)}
name_map = dict(enumerate(segments, start=1))
assignments = raw_labels.map(id_map).rename("cluster_id").to_frame()
assignments["segment"] = assignments["cluster_id"].map(name_map)
expected = pd.read_csv(root / "model" / "kmeans_comparison" / "cluster_profiles.csv")
expected = expected.loc[expected["model"].eq("B") & expected["k"].eq(3)].set_index("cluster")
check = customers.join(assignments).groupby("cluster_id")
np.testing.assert_array_equal(check.size(), expected["customers"])
for feature in features:
    np.testing.assert_allclose(check[feature].mean(), expected[f"{feature}_mean"])
    np.testing.assert_allclose(check[feature].median(), expected[f"{feature}_median"])

output.mkdir(parents=True, exist_ok=True)
assignments.to_csv(output / "customer_cluster_assignments.csv")
joblib.dump(model, output / "kmeans_model.joblib")
joblib.dump(scaler, output / "standard_scaler.joblib")
metadata = {
    "model": "Model B, k=3", "sklearn_version": sklearn.__version__,
    "seed": seed, "n_init": model.n_init, "inertia": model.inertia_,
    "observation": "[2011-03-01, 2011-09-01)", "reference_date": "2011-09-01",
    "outcome": "[2011-09-01, 2011-11-30)", "input_order": features,
    "transforms_before_scaling": {"recency": "identity", "frequency": "log1p",
                                  "monetary": "natural log"},
    "raw_model_label_to_cluster_id": id_map, "cluster_id_to_segment": name_map,
    "cluster_id_to_color": dict(enumerate(colors, start=1)),
}
(output / "model_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
with threadpool_limits(limits=1):
    predicted = joblib.load(output / "kmeans_model.joblib").predict(
        joblib.load(output / "standard_scaler.joblib").transform(transformed))
np.testing.assert_array_equal(pd.Series(predicted).map(id_map), assignments["cluster_id"])
saved_assignments = pd.read_csv(output / "customer_cluster_assignments.csv",
                                dtype={"CustomerID": "string"}).set_index("CustomerID")
pd.testing.assert_frame_equal(saved_assignments, assignments, check_dtype=False)

# Join profiling and follow-up fields only after the saved assignments are verified.
history_columns = ["average_order_value", "product_variety", "customer_tenure"]
outcome_columns = ["repeat_purchase", "subsequent_purchase_frequency", "subsequent_purchase_value"]
additional = pd.read_csv(source, usecols=["CustomerID", *history_columns, *outcome_columns],
                         dtype={"CustomerID": "string"}).set_index("CustomerID").sort_index()
pd.testing.assert_index_equal(additional.index, customers.index)
if (additional.isna().any().any()
        or not additional["repeat_purchase"].isin([0, 1]).all()
        or not additional["repeat_purchase"].eq(additional["subsequent_purchase_frequency"].gt(0)).all()
        or not additional["repeat_purchase"].eq(additional["subsequent_purchase_value"].gt(0)).all()
        or additional["repeat_purchase"].sum() != 1693
        or additional["subsequent_purchase_frequency"].sum() != 4460
        or round(additional["subsequent_purchase_value"].sum(), 2) != 2392658.04):
    raise ValueError("Profiling fields or follow-up totals failed reconciliation.")

profile_data = customers.join(assignments).join(additional)
groups = profile_data.groupby(["cluster_id", "segment"], sort=True)
historical = groups.agg(customers=("recency", "size"), historical_value=("monetary", "sum"))
historical["customer_share"] = historical["customers"] / len(customers)
historical["historical_value_share"] = historical["historical_value"] / historical["historical_value"].sum()
for feature in [*features, *history_columns]:
    historical[f"{feature}_mean"] = groups[feature].mean()
    historical[f"{feature}_median"] = groups[feature].median()

followup = groups.agg(
    customers=("repeat_purchase", "size"), repeat_customers=("repeat_purchase", "sum"),
    subsequent_invoices=("subsequent_purchase_frequency", "sum"),
    subsequent_value=("subsequent_purchase_value", "sum"),
)
followup["no_repeat_customers"] = followup["customers"] - followup["repeat_customers"]
followup["repeat_rate"] = followup["repeat_customers"] / followup["customers"]
cohort_rate = additional["repeat_purchase"].mean()
followup["cohort_repeat_rate"] = cohort_rate
followup["repeat_rate_difference_pp"] = (followup["repeat_rate"] - cohort_rate) * 100
followup["subsequent_value_share"] = followup["subsequent_value"] / followup["subsequent_value"].sum()
followup["subsequent_spend_per_customer"] = followup["subsequent_value"] / followup["customers"]
followup["subsequent_spend_per_returner"] = followup["subsequent_value"] / followup["repeat_customers"]
followup["subsequent_frequency_per_customer"] = followup["subsequent_invoices"] / followup["customers"]
followup["subsequent_frequency_per_returner"] = followup["subsequent_invoices"] / followup["repeat_customers"]

# Two-sided 95% Wilson intervals for the segment proportions.
z = norm.ppf(.975)
n, rate = followup["customers"], followup["repeat_rate"]
denominator = 1 + z**2 / n
center = (rate + z**2 / (2 * n)) / denominator
margin = z * np.sqrt(rate * (1 - rate) / n + z**2 / (4 * n**2)) / denominator
followup["repeat_rate_ci_low"] = center - margin
followup["repeat_rate_ci_high"] = center + margin

observed = followup[["repeat_customers", "no_repeat_customers"]]
chi2, p_value, df, expected_counts = chi2_contingency(observed, correction=False)
effect = np.sqrt(chi2 / (len(customers) * (min(observed.shape) - 1)))
test = pd.DataFrame([{
    "test": "Pearson chi-square test of independence", "customers": len(customers),
    "repeat_customers": int(observed["repeat_customers"].sum()), "cohort_repeat_rate": cohort_rate,
    "chi_square": chi2, "degrees_of_freedom": df, "p_value": p_value,
    "cramers_v": effect, "minimum_expected_count": expected_counts.min(),
}])
historical.to_csv(output / "historical_segment_profiles.csv")
followup.to_csv(output / "subsequent_90_day_profiles.csv")
test.to_csv(output / "repeat_purchase_chi_square.csv", index=False)

plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.labelcolor": "#232F3E", "text.color": "#172433", "svg.fonttype": "none"})
y = np.arange(len(segments))


def save_chart(fig, stem):
    fig.savefig(output / f"{stem}.png", dpi=220, facecolor="white")
    fig.savefig(output / f"{stem}.svg", facecolor="white")
    plt.close(fig)


def segment_axis(ax):
    ax.set_yticks(y, segments)
    ax.invert_yaxis()
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#DDE4EC", linewidth=.8)


fig, ax = plt.subplots(figsize=(10, 4.3), layout="constrained")
segment_axis(ax)
for offset, field, alpha, text in [
    (-.18, "customer_share", .35, "Customers"),
    (.18, "historical_value_share", 1, "Observation spend"),
]:
    bars = ax.barh(y + offset, historical[field], height=.30, color=colors, alpha=alpha)
    ax.bar_label(bars, labels=[f"{v:.1%}" for v in historical[field]], padding=5)
ax.legend([plt.Rectangle((0, 0), 1, 1, color="#566577", alpha=.35),
           plt.Rectangle((0, 0), 1, 1, color="#566577")],
          ["Customers", "Observation spend"], frameon=False, loc="upper right")
ax.set(xlim=(0, .84), title="Customer share and observation spend share",
       xlabel="Share of cohort total")
ax.xaxis.set_major_formatter(PercentFormatter(1))
save_chart(fig, "customer_and_historical_spend_share")

fig, axes = plt.subplots(1, 3, figsize=(12, 4.3), layout="constrained")
for i, (ax, field, title) in enumerate(zip(axes, features, ["Recency · days",
                                                             "Frequency · invoices", "Monetary · GBP"])):
    segment_axis(ax)
    if i:
        ax.tick_params(axis="y", labelleft=False, length=0)
    measures = historical[f"{field}_median"]
    bars = ax.barh(y, measures, height=.55, color=colors)
    values_text = [f"£{v:,.0f}" if field == "monetary" else f"{v:g}" for v in measures]
    ax.bar_label(bars, labels=values_text, padding=5)
    ax.set(xlim=(0, measures.max() * 1.30), title=title)
    if field == "monetary":
        ax.xaxis.set_major_formatter(StrMethodFormatter("£{x:,.0f}"))
fig.suptitle("Median observation-period RFM by segment", fontsize=15)
save_chart(fig, "median_rfm_profiles")

fig, ax = plt.subplots(figsize=(10, 4.3), layout="constrained")
segment_axis(ax)
ax.axvline(cohort_rate, linewidth=1.3, linestyle="--", color="#526174",
           label=f"Overall cohort · {cohort_rate:.1%}")
for i, (point, low, high) in enumerate(zip(rate, center - margin, center + margin)):
    ax.errorbar(point, i, xerr=[[point - low], [high - point]], fmt="o", color=colors[i],
                markersize=8, capsize=5, linewidth=2)
    ax.text(high + .015, i, f"{point:.1%}", va="center")
ax.legend(frameon=False, loc="upper right")
ax.set(xlim=(0, 1.06), xticks=np.arange(0, 1.01, .2),
       title="90-day repeat purchase rates with 95% Wilson intervals", xlabel="Customers who purchased again")
ax.xaxis.set_major_formatter(PercentFormatter(1))
save_chart(fig, "subsequent_repeat_purchase_rates")

fig, ax = plt.subplots(figsize=(10, 4.3), layout="constrained")
segment_axis(ax)
shares = followup["subsequent_value_share"]
bars = ax.barh(y, shares, height=.55, color=colors)
ax.bar_label(bars, labels=[f"{s:.1%}  (£{v:,.0f})" for s, v in
                           zip(shares, followup["subsequent_value"])], padding=5)
ax.set(xlim=(0, 1.06), xticks=np.arange(0, 1.01, .2),
       title="Contribution to subsequent 90-day purchase value", xlabel="Share of cohort purchase value")
ax.xaxis.set_major_formatter(PercentFormatter(1))
save_chart(fig, "subsequent_spending_contribution")

print(historical.round(4).to_string())
print(followup.round(4).to_string())
print(test.to_string(index=False))
