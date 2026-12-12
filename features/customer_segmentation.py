"""Build the baseline segmentation CSV and RFM diagnostics without fitting a model.

Run from the repository root: python features/customer_segmentation.py
Requires pandas, numpy, and matplotlib. Read CustomerID as text on CSV import.
"""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt


root = Path(__file__).resolve().parents[1]
source = root / "cleaned_outputs" / "online_retail_II_clean.csv"
dataset_path = root / "features" / "kmeans_customer_segmentation.csv"
diagnostics = root / "explore" / "kmeans_rfm"

columns = ["InvoiceNo", "InvoiceDate", "CustomerID", "LineAmount",
           "StockCode", "possible_non_merchandise"]
lines = pd.read_csv(source, usecols=columns, dtype="string",
                    keep_default_na=False, na_values=[""])
lines["InvoiceDate"] = pd.to_datetime(lines["InvoiceDate"], format="%Y-%m-%d %H:%M:%S")
lines["LineAmount"] = pd.to_numeric(lines["LineAmount"])
if lines[["InvoiceNo", "InvoiceDate", "LineAmount"]].isna().any().any():
    raise ValueError("Invoice number, date, or value is missing.")
if not np.isfinite(lines["LineAmount"]).all():
    raise ValueError("Invoice lines must have finite values.")

# Check ownership before excluding lines without customer IDs.
ownership = lines.groupby("InvoiceNo")["CustomerID"].agg(["nunique", "count", "size"])
if (ownership["nunique"].gt(1) | (ownership["count"].gt(0)
                                & ownership["count"].lt(ownership["size"]))).any():
    raise ValueError("An invoice has multiple owners or mixed present/missing IDs.")

identified = lines.loc[lines["CustomerID"].notna()]
invoices = identified.groupby("InvoiceNo").agg(
    CustomerID=("CustomerID", "first"),
    purchase_date=("InvoiceDate", "min"),
    purchase_value=("LineAmount", "sum"),
)
qualifying = invoices.loc[invoices["purchase_value"].gt(0)]
observation_start = pd.Timestamp("2011-03-01")
reference_date = pd.Timestamp("2011-09-01")
outcome_end = reference_date + pd.Timedelta(days=90)
history_start = pd.Timestamp("2009-12-01")
if lines["InvoiceDate"].min() > observation_start or lines["InvoiceDate"].max() < outcome_end:
    raise ValueError("Source coverage is insufficient for the observation or outcome window.")

observation = qualifying.loc[qualifying["purchase_date"].between(
    observation_start, reference_date, inclusive="left")]
outcome = qualifying.loc[qualifying["purchase_date"].between(
    reference_date, outcome_end, inclusive="left")]
history = qualifying.loc[qualifying["purchase_date"].between(
    history_start, reference_date, inclusive="left")]

customers = observation.groupby("CustomerID").agg(
    last_purchase=("purchase_date", "max"),
    frequency=("purchase_value", "size"),
    monetary=("purchase_value", "sum"),
)
customers["recency"] = (reference_date - customers.pop("last_purchase").dt.normalize()).dt.days
customers["average_order_value"] = customers["monetary"] / customers["frequency"]
observation_lines = identified.loc[identified["InvoiceNo"].isin(observation.index)]
if not observation_lines["InvoiceDate"].between(
        observation_start, reference_date, inclusive="left").all():
    raise ValueError("An observation invoice crosses a period boundary.")
if (observation_lines["StockCode"].isna().any()
        or not observation_lines["possible_non_merchandise"].isin(["True", "False"]).all()):
    raise ValueError("Product variety requires stock codes and merchandise flags.")

merchandise = observation_lines.loc[observation_lines["possible_non_merchandise"].eq("False")]
variety = merchandise.groupby("CustomerID")["StockCode"].nunique()
customers["product_variety"] = variety.reindex(customers.index, fill_value=0)
first_purchase = history.groupby("CustomerID")["purchase_date"].min().reindex(customers.index)
customers["customer_tenure"] = (reference_date - first_purchase.dt.normalize()).dt.days

subsequent = outcome.groupby("CustomerID")["purchase_value"].agg(["size", "sum"])
customers["subsequent_purchase_frequency"] = subsequent["size"].reindex(customers.index, fill_value=0)
customers["subsequent_purchase_value"] = subsequent["sum"].reindex(customers.index, fill_value=0)
customers["repeat_purchase"] = customers["subsequent_purchase_frequency"].gt(0).astype(int)
rfm_columns = ["recency", "frequency", "monetary"]
profiling_columns = ["average_order_value", "product_variety", "customer_tenure", "repeat_purchase",
                     "subsequent_purchase_frequency", "subsequent_purchase_value"]
customers = customers[rfm_columns + profiling_columns]

# Reconcile the complete baseline, including the customer-level feature and outcome values.
baseline = pd.read_csv(root / "logistic_customer_features.csv", dtype={"CustomerID": "string"})
baseline = baseline.set_index("CustomerID").sort_index()
comparison_columns = rfm_columns + profiling_columns[:4]
pd.testing.assert_frame_equal(customers[comparison_columns], baseline[comparison_columns],
                              check_dtype=False, rtol=1e-12, atol=1e-10)
if (not customers.index.is_unique or customers.index.hasnans
        or customers.isna().any().any() or len(customers) != 2807
        or len(observation) != 7970 or customers["frequency"].sum() != 7970
        or round(customers["monetary"].sum(), 2) != 3546175.38):
    raise ValueError("Customer dataset failed the baseline reconciliation.")

rfm = customers[rfm_columns]
logged = pd.DataFrame({"recency": np.log(rfm["recency"]),
                       "frequency": np.log1p(rfm["frequency"]),
                       "monetary": np.log(rfm["monetary"])})
summary = rfm.describe(percentiles=[.01, .05, .25, .5, .75, .90, .95, .99, .999]).T
summary["missing"] = rfm.isna().sum()
summary["skewness"] = rfm.skew()
summary["candidate_log_skewness"] = logged.skew()
iqr = summary["75%"] - summary["25%"]
summary["upper_1_5_iqr_fence"] = summary["75%"] + 1.5 * iqr
summary["above_upper_fence"] = rfm.gt(summary["upper_1_5_iqr_fence"]).sum()

extremes = pd.concat(
    [rfm.nlargest(10, column).assign(ranked_by=column) for column in rfm_columns]
)[["ranked_by", *rfm_columns]]

diagnostics.mkdir(parents=True, exist_ok=True)
customers.to_csv(dataset_path)
saved = pd.read_csv(dataset_path, dtype={"CustomerID": "string"},
                    float_precision="round_trip").set_index("CustomerID")
pd.testing.assert_frame_equal(saved, customers, check_dtype=False, rtol=1e-12, atol=1e-10)
summary.to_csv(diagnostics / "rfm_summary.csv", index_label="feature")
rfm.corr(method="pearson").to_csv(diagnostics / "rfm_pearson.csv")
rfm.corr(method="spearman").to_csv(diagnostics / "rfm_spearman.csv")
extremes.to_csv(diagnostics / "rfm_extreme_customers.csv")

labels = ["Recency (days)", "Frequency (invoices)", "Monetary (£)"]
log_labels = ["log(recency)", "log(1 + frequency)", "log(monetary)"]
fig, axes = plt.subplots(2, 3, figsize=(12, 6.5), layout="constrained")
for i, feature in enumerate(rfm_columns):
    for row, values, label in [(0, rfm, labels[i]), (1, logged, log_labels[i])]:
        axes[row, i].hist(values[feature], bins=35, color=["#245C81", "#587C56"][row])
        axes[row, i].set(xlabel=label, ylabel="Customers")
fig.suptitle("RFM distributions · original values and candidate log transforms")
fig.savefig(diagnostics / "rfm_histograms.png", dpi=160)
plt.close(fig)

fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), layout="constrained")
for ax, feature, label in zip(axes, rfm_columns, labels):
    ax.boxplot(rfm[feature], orientation="horizontal", flierprops={"markersize": 2, "alpha": .45})
    ax.set(xlabel=label, yticks=[])
fig.suptitle("RFM boxplots · original values")
fig.savefig(diagnostics / "rfm_boxplots.png", dpi=160)
plt.close(fig)

print(f"{len(saved):,} customers, {saved['frequency'].sum():,} observation invoices, "
      f"GBP {saved['monetary'].sum():,.2f} observation purchase value.")
print(f"{saved['repeat_purchase'].sum():,} repeat customers, "
      f"{saved['subsequent_purchase_frequency'].sum():,} subsequent invoices, "
      f"GBP {saved['subsequent_purchase_value'].sum():,.2f} subsequent purchase value.")
print(f"Dataset: {dataset_path}\nDiagnostics: {diagnostics}")
