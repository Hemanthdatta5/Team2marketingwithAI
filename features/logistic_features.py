"""Construct customer outcomes and the eight requested descriptive features.

Requires pandas and matplotlib. Run: python features/logistic_features.py
Outputs the customer CSV in the project root and summaries in features/.
Existing outcomes/reports are preserved. Country updates archive the prior feature file.
CSV has no type metadata; reload with
pd.read_csv(path, dtype={"CustomerID": "string"}).
"""

import csv
from pathlib import Path

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


root = Path(__file__).resolve().parents[1]
source = root / "cleaned_outputs" / "online_retail_II_clean.csv"
destination = root / "logistic_customer_outcomes.csv"
report_path = root / "features" / "logistic_outcomes_report.txt"
summary_path = root / "features" / "logistic_outcomes_summary.csv"
chart_path = root / "features" / "logistic_outcomes_distribution.png"
features_path = root / "logistic_customer_features.csv"

# Preserve the verified two-layer CSV import from explore/logistic_explore.py.
with source.open(encoding="utf-8-sig", newline="") as file:
    reader = csv.reader(file, strict=True)
    header = next(reader)
    wrapped = len(header) == 1 and "," in header[0]
    if wrapped:
        header = next(csv.reader(header, strict=True))
    if len(header) != len(set(header)):
        raise ValueError("Duplicate column names in CSV header")
    rows = []
    for record_number, row in enumerate(reader, start=2):
        if wrapped:
            if len(row) != 1:
                raise ValueError(f"Unexpected outer CSV width at record {record_number}")
            row = next(csv.reader(row, strict=True))
        if len(row) != len(header):
            raise ValueError(f"Unexpected field count at record {record_number}: {len(row)}")
        rows.append(row)

df = pd.DataFrame(rows, columns=header, dtype="string")
del rows
# Interpret empty fields as missing on import; never impute customer identifiers.
df = df.replace("", pd.NA)
df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], format="%Y-%m-%d %H:%M:%S", errors="raise")
df["LineAmount"] = pd.to_numeric(df["LineAmount"], errors="raise")
required = ["InvoiceNo", "InvoiceDate", "LineAmount"]
if df[required].isna().any().any():
    print("Missing fields needed to identify, date or value invoices:")
    print(df[required].isna().sum().to_string())
    raise ValueError("Resolve the reported invoice-field inconsistencies before constructing outcomes.")
if df["LineAmount"].isin([float("inf"), float("-inf")]).any():
    raise ValueError("Nonfinite LineAmount values prevent reliable invoice qualification.")

# Audit complete invoices BEFORE excluding unidentified records or assigning owners.
invoice_audit = df.groupby("InvoiceNo").agg(
    customer_count=("CustomerID", "nunique"), identified_lines=("CustomerID", "count"),
    all_lines=("InvoiceNo", "size"), invoice_value=("LineAmount", "sum"),
)
multiple_customers = invoice_audit["customer_count"].gt(1)
mixed_ids = invoice_audit["identified_lines"].gt(0) & invoice_audit["identified_lines"].lt(invoice_audit["all_lines"])
print(f"Invoices with multiple identifiable customers: {multiple_customers.sum():,}")
print(f"Invoices containing both present and missing Customer IDs: {mixed_ids.sum():,}")
if (multiple_customers | mixed_ids).any():
    print(invoice_audit.loc[multiple_customers | mixed_ids].to_string())
    raise ValueError("Invoice ownership is inconsistent; no customer outcomes have been written.")

# Ownership is now verified; first CustomerID is unambiguous for identified invoices.
identified = df.loc[df["CustomerID"].notna()]
invoices = identified.groupby("InvoiceNo").agg(
    CustomerID=("CustomerID", "first"), purchase_date=("InvoiceDate", "min"),
    invoice_value=("LineAmount", "sum"),
)
qualifying = invoices.loc[invoices["invoice_value"].gt(0)]
if not invoice_audit.loc[qualifying.index, "customer_count"].eq(1).all():
    raise ValueError("A qualifying invoice does not have exactly one identifiable owner.")

# Half-open boundaries include all August 31 and November 29 transactions.
observation_start = pd.Timestamp("2011-03-01")
prediction_point = pd.Timestamp("2011-09-01")
outcome_end_exclusive = pd.Timestamp("2011-11-30")
if df["InvoiceDate"].min() > observation_start or df["InvoiceDate"].max() < outcome_end_exclusive:
    raise ValueError("Recorded coverage is insufficient for the selected periods.")
observation = qualifying["purchase_date"].ge(observation_start) & qualifying["purchase_date"].lt(prediction_point)
outcome = qualifying["purchase_date"].ge(prediction_point) & qualifying["purchase_date"].lt(outcome_end_exclusive)
if (observation & outcome).any():
    raise ValueError("Observation and outcome invoice sets overlap.")
if (outcome_end_exclusive - prediction_point).days != 90:
    raise ValueError("Outcome period must contain exactly 90 days.")

eligible_ids = pd.Index(qualifying.loc[observation, "CustomerID"].unique()).sort_values()
future_ids = pd.Index(qualifying.loc[outcome, "CustomerID"].unique())
customer_outcomes = pd.DataFrame({"CustomerID": pd.Series(eligible_ids, dtype="string")})
customer_outcomes["repeat_purchase"] = customer_outcomes["CustomerID"].isin(future_ids).astype("int64")
missing = customer_outcomes.isna().sum()
duplicates = customer_outcomes["CustomerID"].duplicated().sum()
if missing.any() or duplicates or not customer_outcomes["repeat_purchase"].isin([0, 1]).all():
    raise ValueError("Customer-level missingness, uniqueness or binary-outcome check failed.")

summary = customer_outcomes["repeat_purchase"].value_counts().reindex([0, 1], fill_value=0).rename_axis("repeat_purchase").to_frame("customers")
summary["percentage"] = summary["customers"] / len(customer_outcomes) * 100
comparison = pd.DataFrame({
    "expected_exploration": [2807, 1693, 1114],
    "constructed": [len(customer_outcomes), summary.loc[1, "customers"], summary.loc[0, "customers"]],
}, index=["Eligible customers", "repeat_purchase = 1", "repeat_purchase = 0"])
comparison["difference"] = comparison["constructed"] - comparison["expected_exploration"]
discrepancy = comparison["difference"].ne(0).any()
report = "\n".join([
    "CUSTOMER OUTCOME CONSTRUCTION",
    f"Source: {source.name}; full imported line count: {len(df):,}; extra CSV quoting layer: {wrapped}",
    "Method: model/logistic_methodology.md; only CustomerID and repeat_purchase saved.",
    "Distinct invoices; earliest invoice timestamp; identifiable owner; strictly positive invoice total.",
    "Free lines inside positive invoices, distinct same-day invoices, repeats and extreme values retained.",
    f"Multiple-customer invoices: {multiple_customers.sum():,}; mixed present/missing-ID invoices: {mixed_ids.sum():,}.",
    f"Qualifying identified invoices across full dataset: {len(qualifying):,}.",
    f"Identified zero-value invoices excluded as events: {invoices['invoice_value'].eq(0).sum():,}.",
    f"Identified negative-value invoices excluded as events: {invoices['invoice_value'].lt(0).sum():,}.",
    "Observation: [2011-03-01 00:00:00, 2011-09-01 00:00:00).",
    "Outcome: [2011-09-01 00:00:00, 2011-11-30 00:00:00), exactly 90 days.",
    f"Qualifying observation invoices: {observation.sum():,}; outcome invoices: {outcome.sum():,} (all identifiable customers).",
    f"Overlapping observation/outcome invoices: {(observation & outcome).sum():,}; time periods do not overlap.",
    f"Source date coverage: {df['InvoiceDate'].min()} to {df['InvoiceDate'].max()}; selected follow-up is within coverage.",
    f"Total eligible customers: {len(customer_outcomes):,}",
    "\nOUTCOME DISTRIBUTION\n" + summary.to_string(float_format=lambda x: f"{x:.2f}"),
    "\nMISSING VALUES\n" + missing.to_string(),
    f"Duplicate Customer IDs: {duplicates:,}; one row per eligible customer.",
    "\nCOMPARISON WITH EXISTING EXPLORATION\n" + comparison.to_string(),
    ("DISCREPANCY: counts differ; values were not forced to match. Review the source version, invoice audit and period counts above."
     if discrepancy else "Exact agreement with exploratory counts; no discrepancies found."),
    "CustomerID is a pandas string and is exported unchanged. CSV has no datatype metadata:",
    'reload with pd.read_csv("logistic_customer_outcomes.csv", dtype={"CustomerID": "string"}).',
    "repeat_purchase = 0 means no observed qualifying purchase in this finite outcome window, not permanent churn.",
    "No independent variables, earlier snapshot, or regression models were created.",
])
print(report)

fig, ax = plt.subplots(figsize=(7, 5))
bars = ax.bar([0, 1], summary["customers"], color=["#d47820", "#2463a6"])
ax.set_xticks([0, 1], ["0: No observed repeat", "1: Repeat purchase"])
ax.set(xlabel="repeat_purchase", ylabel="Number of eligible customers",
       title="Observed repeat purchases within 90 days\nObservation: March–August 2011; outcome: September 1–November 29")
ax.set_ylim(0, summary["customers"].max() * 1.18)
ax.spines[["top", "right"]].set_visible(False)
for bar, (_, row) in zip(bars, summary.iterrows()):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 20,
            f"{int(row['customers']):,} ({row['percentage']:.2f}%)", ha="center")
fig.tight_layout()
if not chart_path.exists():
    fig.savefig(chart_path, dpi=160)
plt.close(fig)
if not destination.exists():
    customer_outcomes.to_csv(destination, index=False, mode="x", quoting=csv.QUOTE_NONNUMERIC)
if not summary_path.exists():
    summary.to_csv(summary_path, mode="x")
if not report_path.exists():
    with report_path.open("x", encoding="utf-8") as file:
        file.write(report + "\n")

# Verify the saved file, including explicit string import and exact row correspondence.
saved = pd.read_csv(destination, dtype={"CustomerID": "string"})
pd.testing.assert_frame_equal(saved, customer_outcomes)
print(f"Saved and verified: {destination}")
print(f"Summary table, bar chart and report: {root / 'features'}")


# Eight requested features. Saved outcomes are the authoritative merge base.
import numpy as np
from datetime import datetime

feature_orders = qualifying.loc[observation].copy()
history_orders = qualifying.loc[
    qualifying["purchase_date"].ge(pd.Timestamp("2009-12-01"))
    & qualifying["purchase_date"].lt(prediction_point)
    & qualifying["CustomerID"].isin(saved["CustomerID"])
].copy()
feature_lines = identified.loc[identified["InvoiceNo"].isin(feature_orders.index)].copy()
history_lines = identified.loc[identified["InvoiceNo"].isin(history_orders.index)]

# Invoice dates determine eligibility, but all contributing line timestamps must
# also be in range, so a boundary-spanning invoice cannot silently leak data.
if not feature_lines["InvoiceDate"].between(observation_start, prediction_point, inclusive="left").all():
    raise ValueError("Observation invoice includes a line outside the observation window; review before aggregation.")
if not history_lines["InvoiceDate"].between(pd.Timestamp("2009-12-01"), prediction_point, inclusive="left").all():
    raise ValueError("Tenure-history invoice includes a line outside the allowed history.")

feature_values = feature_orders.groupby("CustomerID").agg(
    last_purchase=("purchase_date", "max"), frequency=("purchase_date", "size"),
    monetary=("invoice_value", "sum"),
)
feature_values["recency"] = (prediction_point - feature_values["last_purchase"].dt.normalize()).dt.days
feature_values["average_order_value"] = feature_values["monetary"] / feature_values["frequency"]

# Use the supplied merchandise flag rather than invent a StockCode taxonomy.
# Alphabetic codes can be merchandise: PADS is "PADS TO MATCH ALL CUSHIONS".
if not feature_lines["possible_non_merchandise"].isin(["True", "False"]).all():
    raise ValueError("Missing/unrecognized merchandise flags; product variety requires review.")
if feature_lines["StockCode"].isna().any():
    raise ValueError("Missing StockCodes in observation purchases; product variety requires review.")
merchandise_lines = feature_lines.loc[feature_lines["possible_non_merchandise"].eq("False")]
variety = merchandise_lines.groupby("CustomerID")["StockCode"].nunique()
# A count of zero is appropriate only for customers with no merchandise lines.
feature_values["product_variety"] = variety.reindex(feature_values.index, fill_value=0)
first_purchase = history_orders.groupby("CustomerID")["purchase_date"].min()
feature_values["customer_tenure"] = (prediction_point - first_purchase.dt.normalize()).dt.days
early_frequency = feature_orders.loc[feature_orders["purchase_date"].lt(pd.Timestamp("2011-06-01"))].groupby("CustomerID").size()
late_frequency = feature_orders.loc[feature_orders["purchase_date"].ge(pd.Timestamp("2011-06-01"))].groupby("CustomerID").size()
early_frequency = early_frequency.reindex(feature_values.index, fill_value=0)
late_frequency = late_frequency.reindex(feature_values.index, fill_value=0)
feature_values["frequency_change"] = late_frequency - early_frequency

# Country uses distinct invoices, then the latest qualifying invoice purchase date.
country_counts = feature_lines.groupby("CustomerID")["Country"].nunique()
country_missing = feature_lines["Country"].isna().groupby(feature_lines["CustomerID"]).any()
consistent_country = country_counts.eq(1) & ~country_missing
feature_values["country"] = feature_lines.groupby("CustomerID")["Country"].first().where(consistent_country).astype("string")
conflict_ids = country_counts.loc[country_counts.gt(1)].index
country_conflicts = feature_lines.loc[feature_lines["CustomerID"].isin(conflict_ids)].groupby(
    ["CustomerID", "Country"], dropna=False).agg(
        distinct_invoices=("InvoiceNo", "nunique"), records=("InvoiceNo", "size"),
        latest_timestamp=("InvoiceDate", "max"), amount=("LineAmount", "sum"))
invoice_countries = feature_lines[["CustomerID", "InvoiceNo", "Country"]].drop_duplicates()
invoice_countries["purchase_date"] = invoice_countries["InvoiceNo"].map(feature_orders["purchase_date"])
country_evidence = invoice_countries.groupby(["CustomerID", "Country"], dropna=False).agg(
    distinct_invoices=("InvoiceNo", "nunique"), latest_purchase=("purchase_date", "max"))
assignment_rows = []
for customer_id in conflict_ids:
    evidence = country_evidence.loc[customer_id]
    candidates = evidence.loc[evidence["distinct_invoices"].eq(evidence["distinct_invoices"].max())]
    reason = "Greatest number of distinct qualifying invoices"
    if len(candidates) > 1:
        candidates = candidates.loc[candidates["latest_purchase"].eq(candidates["latest_purchase"].max())]
        reason = "Invoice counts tied; most recent qualifying invoice among tied countries"
    assigned_country = pd.NA
    if len(candidates) == 1 and not country_missing.loc[customer_id]:
        assigned_country = candidates.index[0]
        feature_values.loc[customer_id, "country"] = assigned_country
    else:
        reason = "Unresolved: tied invoice counts and latest purchase dates, or missing source country"
    original_values = "; ".join(
        f"{country}: {int(row['distinct_invoices'])} invoices, latest {row['latest_purchase']}"
        for country, row in evidence.iterrows())
    assignment_rows.append([customer_id, original_values, assigned_country, reason])
country_assignments = pd.DataFrame(assignment_rows, columns=["CustomerID", "original_country_evidence", "assigned_country", "justification"])

numeric_features = ["recency", "frequency", "monetary", "average_order_value",
                    "product_variety", "customer_tenure", "frequency_change"]
feature_values = feature_values[numeric_features + ["country"]].reset_index()
feature_values["CustomerID"] = feature_values["CustomerID"].astype("string")
customer_features = saved.merge(feature_values, on="CustomerID", how="left", validate="one_to_one", indicator=True)
if not customer_features["_merge"].eq("both").all():
    raise ValueError("An outcome customer has no feature record.")
customer_features = customer_features.drop(columns="_merge")

# Required checks. Geographic ambiguity is reported and left unresolved, not fatal.
pd.testing.assert_frame_equal(customer_features[["CustomerID", "repeat_purchase"]], saved)
checks = pd.Series({
    "Customers retained": len(customer_features) == len(saved) == 2807,
    "No duplicate customer IDs": not customer_features["CustomerID"].duplicated().any(),
    "No missing numerical features": not customer_features[numeric_features].isna().any().any(),
    "Finite numerical features": np.isfinite(customer_features[numeric_features].to_numpy(dtype=float)).all(),
    "Positive frequency": customer_features["frequency"].gt(0).all(),
    "Positive monetary and average order value": customer_features[["monetary", "average_order_value"]].gt(0).all().all(),
    "Calendar recency in observation range": customer_features["recency"].between(1, (prediction_point - observation_start).days).all(),
    "Tenure at least recency": customer_features["customer_tenure"].ge(customer_features["recency"]).all(),
    "Tenure within available history": customer_features["customer_tenure"].between(1, (prediction_point - pd.Timestamp("2009-12-01")).days).all(),
    "Nonnegative product variety": customer_features["product_variety"].ge(0).all(),
    "Frequency equals sum of halves": early_frequency.add(late_frequency).eq(feature_orders.groupby("CustomerID").size()).all(),
    "Frequency change within frequency": customer_features["frequency_change"].abs().le(customer_features["frequency"]).all(),
    "Monetary equals frequency times AOV": np.isclose(customer_features["monetary"].to_numpy(dtype=float),
        (customer_features["frequency"] * customer_features["average_order_value"]).to_numpy(dtype=float), rtol=1e-10, atol=1e-8).all(),
})
integer_features = ["recency", "frequency", "product_variety", "customer_tenure", "frequency_change"]
checks["Integer count and day features"] = customer_features[integer_features].mod(1).eq(0).all().all()
if not checks.all():
    print(checks.to_string())
    raise ValueError("A feature consistency check failed; no feature dataset saved.")

definitions = pd.DataFrame([
    ["recency", "Calendar days from latest qualifying observation purchase date to 2011-09-01", "2011-03-01 to 2011-08-31"],
    ["frequency", "Count of distinct qualifying invoice numbers", "2011-03-01 to 2011-08-31"],
    ["monetary", "Sum of qualifying invoice totals, retaining all invoice lines", "2011-03-01 to 2011-08-31"],
    ["average_order_value", "monetary / frequency", "2011-03-01 to 2011-08-31"],
    ["product_variety", "Distinct StockCodes on qualifying invoices with possible_non_merchandise=False", "2011-03-01 to 2011-08-31"],
    ["customer_tenure", "Calendar days from first observed qualifying historical purchase to 2011-09-01", "2009-12-01 to 2011-08-31"],
    ["frequency_change", "Distinct qualifying invoices June-August minus March-May", "2011-03-01 to 2011-08-31"],
    ["country", "Most distinct qualifying invoices; ties use latest qualifying invoice; unresolved ties stay blank", "2011-03-01 to 2011-08-31"],
], columns=["variable", "definition", "purchase_history"])
statistics = customer_features[numeric_features].describe(percentiles=[.05, .25, .5, .75, .9, .95, .99]).T
countries = customer_features["country"].value_counts(dropna=False).rename_axis("country").to_frame("customers")
countries["percentage"] = countries["customers"] / len(customer_features) * 100
pre_observation_count = first_purchase.lt(observation_start).sum()
feature_report = "\n\n".join([
    "CUSTOMER FEATURE CONSTRUCTION",
    definitions.to_string(index=False),
    "Eligible customers and repeat_purchase values match the existing outcomes exactly; CustomerID remains string.",
    checks.to_string(),
    f"Observation source timestamps: {feature_lines['InvoiceDate'].min()} through {feature_lines['InvoiceDate'].max()}; "
    f"historical source timestamps: {history_lines['InvoiceDate'].min()} through {history_lines['InvoiceDate'].max()}.",
    "All feature contributions precede September 1, 2011. Outcome information is used only in the preserved dependent variable.",
    "MISSING VALUES\n" + customer_features.isna().sum().to_string(),
    "NUMERICAL DESCRIPTIVE STATISTICS\n" + statistics.to_string(float_format=lambda x: f"{x:,.3f}"),
    "CUSTOMER DISTRIBUTION ACROSS COUNTRIES (missing includes unresolved conflicts)\n" + countries.to_string(float_format=lambda x: f"{x:.3f}"),
    f"Customers with first observed qualifying purchase before March 1, 2011: {pre_observation_count:,} "
    f"({pre_observation_count / len(saved) * 100:.2f}%).",
    f"Multiple-country customers: {len(conflict_ids):,}; customers with missing source country: {country_missing.sum():,}.",
    "COUNTRY CONFLICT DETAILS\n" + country_conflicts.to_string(),
    "COUNTRY ASSIGNMENTS\n" + country_assignments.to_string(index=False),
    f"Remaining unresolved country conflicts: {country_assignments['assigned_country'].isna().sum():,}.",
    "Country assignment uses the "
    "country on the largest number of distinct qualifying observation invoices; break ties with the latest qualifying invoice, "
    "and leaves unresolved ties blank. Most recent uses the invoice's earliest timestamp, not its latest line timestamp. "
    "All original country categories, including Unspecified, are retained without grouping.",
    f"Observation lines flagged possible_non_merchandise=True: {feature_lines['possible_non_merchandise'].eq('True').sum():,}. "
    "Merchandise status follows the supplied flag; the original classifier is undocumented. No new taxonomy is inferred from code shape. "
    "PADS (PADS TO MATCH ALL CUSHIONS) is retained as merchandise. Product variety includes free merchandise lines in positive-value invoices.",
    "Recency and tenure subtract normalized calendar dates rather than truncating fractional elapsed days. "
    "Tenure uses all available qualifying history from December 1, 2009, not just the six-month observation period. "
    "It measures observed purchase-history duration, not actual relationship age: prior purchases and purchases without IDs may be unobserved.",
    "Monetary uses dataset monetary units and is not verified net spending after returns. Zero-invoice counts in either three-month half "
    "are represented as zero counts, not missing-value imputation. Same-day invoices, repeated lines and extreme values are retained.",
    "No outlier removal, transformations, country grouping, predictor selection, interaction selection, earlier snapshot or regression was performed.",
])
print(feature_report)

feature_report_dir = root / "features" / ("logistic_feature_report_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
feature_report_dir.mkdir()
(feature_report_dir / "construction_report.txt").write_text(feature_report + "\n", encoding="utf-8")
definitions.to_csv(feature_report_dir / "variable_definitions.csv", index=False)
statistics.to_csv(feature_report_dir / "numerical_statistics.csv")
countries.to_csv(feature_report_dir / "country_distribution.csv")
country_conflicts.to_csv(feature_report_dir / "country_inconsistencies.csv")
country_assignments.to_csv(feature_report_dir / "country_assignments.csv", index=False)
if features_path.exists():
    import shutil
    previous_features = pd.read_csv(features_path, dtype={"CustomerID": "string", "country": "string"}, float_precision="round_trip")
    unchanged_columns = [column for column in customer_features if column != "country"]
    pd.testing.assert_frame_equal(previous_features[unchanged_columns], customer_features[unchanged_columns], check_dtype=False)
    # Preserve existing numeric values exactly rather than replacing them with recomputed floats.
    updated_features = previous_features.copy()
    updated_features["country"] = updated_features["CustomerID"].map(customer_features.set_index("CustomerID")["country"])
    changed_country = previous_features["country"].fillna("<missing>").ne(updated_features["country"].fillna("<missing>"))
    changes = pd.DataFrame({"CustomerID": previous_features.loc[changed_country, "CustomerID"],
        "previous_country": previous_features.loc[changed_country, "country"],
        "assigned_country": updated_features.loc[changed_country, "country"]})
    changes.to_csv(feature_report_dir / "country_changes.csv", index=False)
    shutil.copy2(features_path, feature_report_dir / "logistic_customer_features_before_country_update.csv")
    customer_features = updated_features
    temporary_path = feature_report_dir / "updated_features.tmp"
    customer_features.to_csv(temporary_path, index=False, mode="x", quoting=csv.QUOTE_NONNUMERIC)
    temporary_path.replace(features_path)
    verification = (f"Customers retained: {len(customer_features):,}; duplicate IDs: {customer_features['CustomerID'].duplicated().sum()}; "
                    f"country values changed: {changed_country.sum()}; dependent variable and every numerical feature unchanged exactly.")
    print(verification)
    (feature_report_dir / "country_update_verification.txt").write_text(verification + "\n", encoding="utf-8")
else:
    customer_features.to_csv(features_path, index=False, mode="x", quoting=csv.QUOTE_NONNUMERIC)
feature_reload = pd.read_csv(features_path, dtype={"CustomerID": "string", "country": "string"}, float_precision="round_trip")
pd.testing.assert_frame_equal(feature_reload, customer_features, check_dtype=False)
if "previous_features" in globals():
    pd.testing.assert_frame_equal(feature_reload[unchanged_columns], previous_features[unchanged_columns], check_exact=True)
pd.testing.assert_frame_equal(pd.read_csv(destination, dtype={"CustomerID": "string"}), saved)
print(f"Saved and verified feature dataset: {features_path}")
print(f"Variable definitions, statistics, country review and construction decisions: {feature_report_dir}")
