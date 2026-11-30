"""Read-only review of the full cleaned retail CSV. Requires pandas, numpy, matplotlib.

Run from any directory: python explore/logistic_explore.py
Prints verification and saves descriptive comparison reports and plots.
Does not write source data, remove rows, or create model features.
"""

import csv
from pathlib import Path

import numpy as np
import pandas as pd


root = Path(__file__).resolve().parents[1]
source = root / "cleaned_outputs" / "online_retail_II_clean.csv"

# Decode the extra CSV quoting layer as part of import, not preprocessing.
# Validate every record instead of silently skipping malformed records.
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
# Empty fields are missing on import. Literal NA-like strings are not changed.
df = df.replace("", pd.NA)
numeric_columns = ["source_row_id", "Quantity", "UnitPrice", "LineAmount", "line_total"]
boolean_columns = [
    "is_cancellation", "has_negative_quantity", "has_zero_price",
    "has_negative_price", "cancellation_quantity_inconsistent",
    "negative_quantity_non_cancellation", "possible_non_merchandise",
    "purchase_eligible",
]
for column in numeric_columns:
    if column in df:
        df[column] = pd.to_numeric(df[column], errors="raise")
for column in boolean_columns:
    if column in df:
        unexpected = df[column].dropna()[~df[column].dropna().isin(["True", "False"])]
        if not unexpected.empty:
            raise ValueError(f"Invalid Boolean values in {column}: {unexpected.unique()}")
        df[column] = df[column].map({"True": True, "False": False}).astype("boolean")
df["InvoiceDate"] = pd.to_datetime(
    df["InvoiceDate"], format="%Y-%m-%d %H:%M:%S", errors="raise"
)

print("VERIFIED: CSV STRUCTURE AND IMPORT")
print(f"Source: {source.name}")
print(f"Extra CSV quoting layer: {wrapped}")
print(f"All records have {len(header)} fields after decoding.")
print(f"Observations (line records): {len(df):,}; variables: {df.shape[1]}")
print("All nonmissing numeric, Boolean and date values parsed successfully.")
print("Identifiers are preserved as strings. Missing means an empty CSV field.")
summary = pd.DataFrame({"imported_dtype": df.dtypes.astype(str), "missing": df.isna().sum()})
summary["missing_pct"] = (summary["missing"] / len(df) * 100).round(3)
print(summary.to_string())
print("\nVERIFIED: COVERAGE (FULL DATA, NONMISSING IDENTIFIERS)")
print(f"Transaction dates: {df['InvoiceDate'].min()} to {df['InvoiceDate'].max()}")
for column in ["CustomerID", "InvoiceNo", "StockCode", "Country"]:
    print(f"Unique {column}: {df[column].nunique():,}")
print("Source sheet counts:")
print(df["source_sheet"].value_counts(dropna=False).to_string())

print("\nDOCUMENTATION REVIEW")
print("AGENTS.md requires staged scripts and preservation of raw data.")
print("At review time preprocess/preprocess.py is empty; README.md describes a")
print("brewery project and references cleaning scripts absent from this repository.")
print("No retail cleaning history or eligibility specification was available.")
print("The checks below verify current values, not how the teammate produced them.")

print("\nVERIFIED: EXISTING FLAGS AND PURCHASE ELIGIBILITY")
for column in boolean_columns:
    if column in df:
        print(f"{column}:")
        print(df[column].value_counts(dropna=False).to_string())
print("Existing exclusion reasons (blank displayed as <NA>):")
print(df["purchase_exclusion_reason"].value_counts(dropna=False).to_string())
print("Reason by existing eligibility flag:")
print(pd.crosstab(df["purchase_exclusion_reason"].fillna("<blank>"),
                  df["purchase_eligible"], dropna=False).to_string())

# Temporary diagnostic masks only; no new columns or eligibility assignments.
cancellation = df["InvoiceNo"].str.upper().str.startswith("C")
checks = {
    "is_cancellation": cancellation,
    "has_negative_quantity": df["Quantity"] < 0,
    "has_zero_price": df["UnitPrice"] == 0,
    "has_negative_price": df["UnitPrice"] < 0,
    "cancellation_quantity_inconsistent": cancellation & (df["Quantity"] >= 0),
    "negative_quantity_non_cancellation": ~cancellation & (df["Quantity"] < 0),
}
print("Candidate flag definitions (name-based hypotheses; mismatch counts):")
for column, expected in checks.items():
    print(f"{column}: {(df[column] != expected).sum():,}")
candidate_eligible = (
    df["CustomerID"].notna() & df["InvoiceNo"].notna()
    & df["InvoiceDate"].notna() & (df["Quantity"] > 0)
    & (df["UnitPrice"] > 0) & ~cancellation & ~df["possible_non_merchandise"]
)
print("Candidate eligibility: customer/invoice/date present, quantity and price > 0,")
print("no C-prefix cancellation, and existing possible_non_merchandise flag False.")
print(f"Mismatches with stored purchase_eligible: {(candidate_eligible != df['purchase_eligible']).sum():,}")
print("This candidate is a diagnostic assumption, not the documented eligibility rule.")
print(f"Zero-price rows with a known customer: "
      f"{((df['UnitPrice'] == 0) & df['CustomerID'].notna()).sum():,}")
print("Stock codes marked possible_non_merchandise (row counts):")
print(df.loc[df["possible_non_merchandise"], "StockCode"].value_counts().to_string())

print("\nVERIFIED: AMOUNT CONSISTENCY")
print("Comparisons use absolute tolerance 0.00000001, relative tolerance 0.")
product = df["Quantity"] * df["UnitPrice"]
for column in ["LineAmount", "line_total"]:
    if column in df:
        valid = df[column].notna() & product.notna()
        difference = (df.loc[valid, column] - product[valid]).abs()
        print(f"{column} vs Quantity * UnitPrice: comparable={valid.sum():,}, "
              f"mismatches={(difference > 1e-8).sum():,}, max_difference={difference.max()}")
if {"LineAmount", "line_total"}.issubset(df.columns):
    valid = df["LineAmount"].notna() & df["line_total"].notna()
    difference = (df.loc[valid, "LineAmount"] - df.loc[valid, "line_total"]).abs()
    print(f"LineAmount vs line_total: comparable={valid.sum():,}, "
          f"exact_differences={(difference != 0).sum():,}, "
          f"tolerance_mismatches={(difference > 1e-8).sum():,}, max_difference={difference.max()}")
    print(f"Different missingness: {(df['LineAmount'].isna() != df['line_total'].isna()).sum():,}")
print("No documented currency, rounding policy, or independent amount definitions found.")

print("\nVERIFIED: DATA QUALITY RELEVANT TO CUSTOMER ANALYSIS")
print(f"Exact duplicate full records beyond first: {df.duplicated().sum():,}")
business_columns = ["InvoiceNo", "StockCode", "Description", "Quantity", "InvoiceDate",
                    "UnitPrice", "CustomerID", "Country"]
print(f"Duplicate business records beyond first (ignoring source IDs/derived flags): "
      f"{df.duplicated(subset=business_columns).sum():,}")
print(f"Duplicate source_sheet/source_row_id beyond first: "
      f"{df.duplicated(subset=['source_sheet', 'source_row_id']).sum():,}")
for column in numeric_columns:
    if column in df:
        values = df[column].dropna().astype(float)
        print(f"{column}: nonfinite={(~np.isfinite(values)).sum():,}, "
              f"minimum={values.min()}, maximum={values.max()}")
print(f"Zero quantity rows: {(df['Quantity'] == 0).sum():,}")
for column in ["CustomerID", "InvoiceNo", "StockCode", "Country"]:
    print(f"{column} surrounding-whitespace rows: "
          f"{(df[column] != df[column].str.strip()).sum():,}")
    print(f"{column} literal missing-like tokens (NA/N/A/NaN/null/none): "
          f"{df[column].str.lower().isin(['na', 'n/a', 'nan', 'null', 'none']).sum():,}")
invoice_checks = df.groupby("InvoiceNo")[["CustomerID", "InvoiceDate", "Country"]].nunique()
for column in invoice_checks:
    print(f"Invoices with >1 nonmissing {column}: {(invoice_checks[column] > 1).sum():,}")
print(f"Customers with >1 nonmissing country: "
      f"{(df.groupby('CustomerID')['Country'].nunique() > 1).sum():,}")
print(f"Stock codes with >1 nonmissing description: "
      f"{(df.groupby('StockCode')['Description'].nunique() > 1).sum():,}")

print("\nINTERPRETATION AND UNVERIFIED DECISIONS")
print("Rows are invoice lines, not independent customers or repeat-purchase events.")
print("Duplicate business records may be legitimate repeated lines; no rows removed.")
print("Missing customer IDs cannot be reliably linked to a customer history.")
print("Cancellation, eligibility and non-merchandise rules require teammate confirmation.")
print("A repeat purchase needs an agreed distinct-purchase definition and follow-up window.")
print("Customers near the end have less follow-up; history before the start is unobserved.")
print("Future predictors must precede the outcome window to avoid target leakage.")
print("No customer features, repeat-purchase labels, or regression models created.")


# Customer-ID availability review. These are exploratory summaries only.
from datetime import datetime
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

output = root / "explore" / ("customer_id_review_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
output.mkdir()  # A new directory on every run; existing results are never overwritten.
report_parts = []


def report(value):
    """Print and retain the same readable report text."""
    text = value.to_string(float_format=lambda x: f"{x:,.3f}") if isinstance(value, pd.DataFrame) else str(value)
    print(text)
    report_parts.append(text)


missing_id = df["CustomerID"].isna()
id_group = pd.Series(np.where(missing_id, "Missing ID", "Identified"), index=df.index, name="ID group")
groups = ["Identified", "Missing ID"]
percentiles = [.05, .25, .50, .75, .90, .95, .99]
report("\nCUSTOMER-ID AVAILABILITY: FULL CLEANED DATASET")
report("All rows retained. Groups mean ID present versus empty, not customer types.")
counts = id_group.value_counts().reindex(groups).to_frame("records")
counts["percent"] = counts["records"] / len(df) * 100
report(counts)

report("\nLINE-RECORD DISTRIBUTIONS (std = sample standard deviation)")
for column in ["Quantity", "UnitPrice", "LineAmount"]:
    report(column)
    report(df.groupby(id_group)[column].describe(percentiles=percentiles).reindex(groups))

# Classify invoices only after checking ID availability across all their lines.
invoice = df.groupby("InvoiceNo", dropna=False).agg(
    records=("InvoiceNo", "size"), identified_records=("CustomerID", "count"),
    order_value=("LineAmount", "sum"), total_quantity=("Quantity", "sum"),
)
invoice["ID group"] = "Mixed IDs"
invoice.loc[invoice["identified_records"] == invoice["records"], "ID group"] = "Identified"
invoice.loc[invoice["identified_records"] == 0, "ID group"] = "Missing ID"
mixed_count = (invoice["ID group"] == "Mixed IDs").sum()
report("\nINVOICE AVAILABILITY CHECK")
report(f"Distinct invoices containing both identified and unidentified lines: {mixed_count:,}")
report("InvoiceNo is the order key. Any mixed invoices remain a separate group.")
report("Order value = sum(LineAmount); order quantity = sum(Quantity), using all lines.")
invoice_summary = invoice.groupby("ID group").agg(
    invoices=("records", "size"), line_records=("records", "sum"),
    total_order_value=("order_value", "sum"), total_quantity=("total_quantity", "sum"),
)
invoice_summary["invoice_percent"] = invoice_summary["invoices"] / len(invoice) * 100
invoice_summary["value_percent"] = invoice_summary["total_order_value"] / invoice["order_value"].sum() * 100
report(invoice_summary)
zero_value = invoice["order_value"].eq(0).groupby(invoice["ID group"]).agg(["sum", "size"])
zero_value.columns = ["zero_value_invoices", "all_invoices"]
zero_value["zero_value_pct"] = zero_value["zero_value_invoices"] / zero_value["all_invoices"] * 100
report("Zero-value invoices retained in all comparisons:")
report(zero_value)
for column in ["order_value", "total_quantity", "records"]:
    report(f"Per-invoice distribution: {column}")
    report(invoice.groupby("ID group")[column].describe(percentiles=percentiles))

report("\nPRACTICAL DIFFERENCES: MISSING ID MINUS IDENTIFIED")
report("Relative differences use the identified-group statistic as denominator.")
effect_rows = []
for level, data, group_key, columns in [
    ("Line", df, id_group, ["Quantity", "UnitPrice", "LineAmount"]),
    ("Invoice", invoice, "ID group", ["order_value", "total_quantity", "records"]),
]:
    for column in columns:
        statistics = data.groupby(group_key)[column].agg(["mean", "median"])
        for statistic in ["mean", "median"]:
            known = statistics.loc["Identified", statistic]
            absent = statistics.loc["Missing ID", statistic]
            effect_rows.append([level, column, statistic, known, absent, absent - known,
                                (absent / known - 1) * 100 if known != 0 else np.nan])
effects = pd.DataFrame(effect_rows, columns=["level", "measure", "statistic", "identified",
                                            "missing_ID", "difference", "relative_difference_pct"])
report(effects)
report("Means, medians and tails are compared; no significance tests or arbitrary importance cutoffs used.")

report("\nMISSING ID BY COUNTRY: LINE-RECORD DENOMINATORS")
country = missing_id.groupby(df["Country"], dropna=False).agg(["size", "sum"])
country.columns = ["records", "missing_ID_records"]
country["identified_records"] = country["records"] - country["missing_ID_records"]
country["missing_ID_pct"] = country["missing_ID_records"] / country["records"] * 100
country = country.sort_values("records", ascending=False)
report(country)
report("Small-country percentages may be unstable; counts are shown for every country.")
report("\nMISSING ID BY MONTH: LINE-RECORD DENOMINATORS")
month = missing_id.groupby(df["InvoiceDate"].dt.to_period("M"), dropna=False).agg(["size", "sum"])
month.columns = ["records", "missing_ID_records"]
month["identified_records"] = month["records"] - month["missing_ID_records"]
month["missing_ID_pct"] = month["missing_ID_records"] / month["records"] * 100
report(month)
report("The final month ends on December 9, 2011, so it is a partial month.")
report("Country and month patterns are unadjusted and may partly reflect different product/order mixes.")

report("\nPRODUCT PATTERNS BY StockCode")
product_counts = pd.crosstab(df["StockCode"], id_group).reindex(columns=groups, fill_value=0)
product_shares = product_counts.div(counts["records"], axis=1) * 100
product_shares["gap_pp"] = product_shares["Missing ID"] - product_shares["Identified"]
both = (product_counts[groups] > 0).all(axis=1)
report(f"Distinct codes: identified={ (product_counts['Identified'] > 0).sum():,}; "
       f"missing ID={ (product_counts['Missing ID'] > 0).sum():,}; shared={both.sum():,}")
report(f"Codes only in identified group: {((product_counts['Identified'] > 0) & (product_counts['Missing ID'] == 0)).sum():,}")
report(f"Codes only in missing-ID group: {((product_counts['Missing ID'] > 0) & (product_counts['Identified'] == 0)).sum():,}")
report(f"Product line-share total variation distance: {product_shares['gap_pp'].abs().sum() / 200:.4f} "
       "(0 = identical mix, 1 = disjoint mix).")
for group in groups:
    report(f"Top 10 StockCodes by line frequency: {group}")
    top_codes = product_counts[group].nlargest(10).index
    table = product_counts.loc[top_codes].add_suffix("_records").join(
        product_shares.loc[top_codes].rename(columns={g: g + "_pct" for g in groups}))
    report(table)
    group_products = df.loc[id_group == group].groupby("StockCode").agg(
        quantity=("Quantity", "sum"), amount=("LineAmount", "sum"), invoices=("InvoiceNo", "nunique"))
    for metric in ["quantity", "amount"]:
        ranked = group_products.nlargest(10, metric).copy()
        ranked["share_of_group_metric_pct"] = ranked[metric] / group_products[metric].sum() * 100
        report(f"Top 10 StockCodes by {metric}: {group}")
        report(ranked)
    report(f"Top-10 line-frequency concentration for {group}: {product_shares.loc[top_codes, group].sum():.3f}%")
largest_gaps = product_shares["gap_pp"].abs().nlargest(12).index
report("Largest absolute product line-share gaps (percentage points), with counts:")
report(product_counts.loc[largest_gaps].add_suffix("_records").join(product_shares.loc[largest_gaps]))
report("StockCodes are used unchanged, including any special codes; frequencies count invoice lines, not customers.")

# Full-data empirical distributions retain all observations, including extremes.
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
colors = {"Identified": "#2463a6", "Missing ID": "#d47820", "Mixed IDs": "#777777"}
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
for ax, column, label in zip(axes, ["order_value", "total_quantity"],
                             ["Order value (dataset monetary units)", "Quantity per invoice"]):
    for group, subset in invoice.groupby("ID group"):
        values = np.sort(subset[column].to_numpy(dtype=float))
        ax.step(values, np.arange(1, len(values) + 1) / len(values), where="post",
                label=f"{group} (n={len(values):,})", color=colors[group])
    ax.set_xscale("symlog", linthresh=1)
    ax.set_xlabel(label + "\nLog scale above 1; all invoices included")
    ax.set_ylabel("Cumulative percentage of invoices")
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(fontsize=8)
fig.suptitle("Invoice purchasing distributions by Customer ID availability")
fig.tight_layout()
fig.savefig(output / "invoice_distributions.png", dpi=160)
plt.close(fig)

fig, ax = plt.subplots(figsize=(11, 5))
positions = np.arange(len(month))
ax.plot(positions, month["missing_ID_pct"], marker="o", color=colors["Missing ID"])
ax.set_xticks(positions, [f"{m}\nn={n:,}" for m, n in zip(month.index, month["records"])], rotation=90)
ax.set(ylabel="Invoice-line records missing Customer ID (%)", xlabel="Invoice month and total line records",
       title="Customer ID missingness varies over time (final month is partial)", ylim=(0, 100))
fig.tight_layout()
fig.savefig(output / "monthly_missingness.png", dpi=160)
plt.close(fig)

fig, ax = plt.subplots(figsize=(10, 11))
ax.barh(np.arange(len(country)), country["missing_ID_pct"], color=colors["Missing ID"])
ax.set_yticks(np.arange(len(country)), [f"{c} (n={n:,})" for c, n in zip(country.index, country["records"])], fontsize=8)
ax.invert_yaxis()
ax.set(xlabel="Invoice-line records missing Customer ID (%)", ylabel="Country and total line records",
       title="Customer ID missingness by country — all countries", xlim=(0, 100))
fig.tight_layout()
fig.savefig(output / "country_missingness.png", dpi=160)
plt.close(fig)

fig, ax = plt.subplots(figsize=(10, 6))
positions = np.arange(len(largest_gaps))
for offset, group in zip([-.18, .18], groups):
    ax.barh(positions + offset, product_shares.loc[largest_gaps, group], height=.35,
            label=group, color=colors[group])
ax.set_yticks(positions, largest_gaps)
ax.invert_yaxis()
ax.set(xlabel="Percentage of all invoice-line records within ID group", ylabel="StockCode",
       title="Products with the largest differences in line-record share")
ax.legend()
fig.tight_layout()
fig.savefig(output / "product_share_differences.png", dpi=160)
plt.close(fig)

report("\nINTERPRETATION GUIDE AND LIMITATIONS")
report("Observed line-level differences:")
for column in ["Quantity", "UnitPrice", "LineAmount"]:
    row = effects[(effects["level"] == "Line") & (effects["measure"] == column)
                  & (effects["statistic"] == "median")].iloc[0]
    report(f"Median {column}: identified {row['identified']:,.2f}, missing ID {row['missing_ID']:,.2f} "
           f"({row['relative_difference_pct']:+.1f}% relative difference).")
order_stats = invoice.groupby("ID group")["order_value"].agg(["mean", "median"])
report(f"Missing-ID invoice value has median {order_stats.loc['Missing ID', 'median']:,.2f} "
       f"versus {order_stats.loc['Identified', 'median']:,.2f} for identified invoices, "
       f"but mean {order_stats.loc['Missing ID', 'mean']:,.2f} "
       f"versus {order_stats.loc['Identified', 'mean']:,.2f}.")
report("This reversal shows why typical order size and the upper tail must be considered separately.")
report("Zero-value invoice counts above help explain the lower end; their business meaning is undocumented.")
report(f"Monthly missingness ranges from {month['missing_ID_pct'].min():.2f}% "
       f"({month['missing_ID_pct'].idxmin()}) to {month['missing_ID_pct'].max():.2f}% "
       f"({month['missing_ID_pct'].idxmax()}).")
report(f"UK line missingness is {country.loc['United Kingdom', 'missing_ID_pct']:.2f}% "
       f"among {country.loc['United Kingdom', 'records']:,} records.")
report("The large differences in typical line/order sizes and geographic/time coverage are practically")
report("relevant to purchasing-history analysis and suggest potential selection bias if missing-ID rows are excluded.")
report("The product mix also differs across many codes, although individual share gaps are below one percentage point.")
report("Invoice curves: a curve farther right indicates larger orders; compare medians as well as upper tails.")
report("Country/month charts: compare missing percentages together with the displayed denominators.")
report("Product chart: percentage-point gaps compare relative mix despite unequal group sizes.")
report("Differences describe recorded purchasing activity, not the number or behavior of unidentified people.")
report("Observable differences can indicate selection concerns, but cannot establish the missingness mechanism")
report("or measure bias in a future regression coefficient. Similar observables cannot rule out selection bias.")
report("Missing IDs are not evidence of guest customers. No such identity or account-status assumption is made.")
report("A future identified-customer model would describe customers whose histories are linkable here;")
report("even those histories may omit purchases with missing IDs. Generalization to all customers is unverified.")
report("Invoice totals retain repeated lines and existing anomalies. No cleaning, exclusions, imputation,")
report("customer-level features, outcome labels, or models have been applied.")
(output / "comparison_report.txt").write_text("\n\n".join(report_parts) + "\n", encoding="utf-8")
print(f"\nComparison report and four plots saved to: {output}")


# Identifiable-customer exploration. df and all existing records remain unchanged.
report_parts = []
identified = df.loc[df["CustomerID"].notna()]
report("IDENTIFIABLE CUSTOMER PURCHASING BEHAVIOR")
report("Descriptive full-history summaries only, not model-ready features or outcome labels.")
report("All identified lines retained, including zero prices, repeated lines and extremes.")

# Inspect all timestamp conflicts before assigning a provisional invoice date.
date_review = df.groupby("InvoiceNo").agg(
    customer=("CustomerID", "first"), timestamp_count=("InvoiceDate", "nunique"),
    first_timestamp=("InvoiceDate", "min"), last_timestamp=("InvoiceDate", "max"),
    line_records=("InvoiceNo", "size"), order_value=("LineAmount", "sum"),
)
date_conflicts = date_review.loc[date_review["timestamp_count"] > 1].copy()
date_conflicts["span_minutes"] = (date_conflicts["last_timestamp"] - date_conflicts["first_timestamp"]).dt.total_seconds() / 60
date_conflicts["crosses_day"] = date_conflicts["first_timestamp"].dt.normalize() != date_conflicts["last_timestamp"].dt.normalize()
date_conflicts["crosses_month"] = date_conflicts["first_timestamp"].dt.to_period("M") != date_conflicts["last_timestamp"].dt.to_period("M")
report("\nTIMESTAMP CONFLICTS: ALL INVOICES, THEN IDENTIFIABLE SUBSET")
report(f"Multiple-timestamp invoices: {len(date_conflicts):,}; identified: {date_conflicts['customer'].notna().sum():,}; "
       f"unidentified: {date_conflicts['customer'].isna().sum():,}")
report(f"Cross-calendar-day conflicts: {date_conflicts['crosses_day'].sum():,}; "
       f"cross-month conflicts: {date_conflicts['crosses_month'].sum():,}")
report(date_conflicts.sort_values("span_minutes", ascending=False))
report(f"Largest timestamp span: {date_conflicts['span_minutes'].max():.1f} minutes overall; "
       f"{date_conflicts.loc[date_conflicts['customer'].notna(), 'span_minutes'].max():.1f} minutes for identified invoices.")
report("No conflicts cross a calendar day in this file, so earliest/latest choices preserve purchase-day and month assignments.")
report("For descriptive intervals only, invoice date is provisionally its earliest timestamp.")
report("Latest-timestamp sensitivity is also reported. Neither convention is finalized for modeling.")

orders = identified.groupby(["CustomerID", "InvoiceNo"], as_index=False).agg(
    first_timestamp=("InvoiceDate", "min"), last_timestamp=("InvoiceDate", "max"),
    order_value=("LineAmount", "sum"), order_quantity=("Quantity", "sum"),
    line_records=("InvoiceNo", "size"),
)
customers = orders.groupby("CustomerID").agg(
    distinct_invoices=("InvoiceNo", "size"), total_spending=("order_value", "sum"),
    average_invoice_value=("order_value", "mean"),
)
report("\nCUSTOMER FREQUENCY AND SPENDING")
report(f"Identifiable customers: {len(customers):,}")
frequency = pd.Series({"One distinct invoice": customers["distinct_invoices"].eq(1).sum(),
                       "Multiple distinct invoices": customers["distinct_invoices"].gt(1).sum()}).to_frame("customers")
frequency["percent"] = frequency["customers"] / len(customers) * 100
report(frequency)
report(customers.describe(percentiles=percentiles).T)
report("Spending is the observed sum of retained LineAmount values, not verified lifetime or net-return spending.")
report("Average invoice value is calculated within each customer; its distribution weights customers equally.")
for column in ["total_spending", "average_invoice_value"]:
    report(f"Ten largest customer values: {column} (descriptive ranking, not automatic outliers)")
    report(customers.nlargest(10, column))

report("\nTIME BETWEEN CONSECUTIVE DISTINCT INVOICES")
orders = orders.sort_values(["CustomerID", "first_timestamp", "InvoiceNo"])
previous_date = orders.groupby("CustomerID")["first_timestamp"].shift()
elapsed_days = (orders["first_timestamp"] - previous_date).dt.total_seconds() / 86400
intervals = elapsed_days.dropna()  # First invoices have no preceding observed interval.
same_day = previous_date.notna() & orders["first_timestamp"].dt.normalize().eq(previous_date.dt.normalize())
report(f"Observed consecutive intervals: {len(intervals):,}; contributing customers: "
       f"{customers['distinct_invoices'].gt(1).sum():,}")
report(intervals.describe(percentiles=percentiles).to_frame("elapsed_days"))
report(f"Same-calendar-day intervals: {same_day.sum():,} ({same_day.sum() / len(intervals) * 100:.3f}%).")
report(f"Exactly simultaneous invoice timestamps: {intervals.eq(0).sum():,} "
       f"({intervals.eq(0).mean() * 100:.3f}%).")
different_day_intervals = elapsed_days.loc[previous_date.notna() & ~same_day]
report("Different-calendar-day interval distribution (elapsed fractional days):")
report(different_day_intervals.describe(percentiles=percentiles).to_frame("elapsed_days"))
thresholds = pd.DataFrame(index=[30, 60, 90, 180])
thresholds.index.name = "within_days_inclusive"
thresholds["all_interval_count"] = [intervals.le(days).sum() for days in thresholds.index]
thresholds["all_interval_pct"] = thresholds["all_interval_count"] / len(intervals) * 100
thresholds["different_day_count"] = [different_day_intervals.le(days).sum() for days in thresholds.index]
thresholds["different_day_pct"] = thresholds["different_day_count"] / len(different_day_intervals) * 100
report(thresholds)
latest_order = orders.sort_values(["CustomerID", "last_timestamp", "InvoiceNo"])
latest_intervals = latest_order.groupby("CustomerID")["last_timestamp"].diff().dt.total_seconds().dropna() / 86400
report("Sensitivity: intervals using latest rather than earliest invoice timestamp:")
report(latest_intervals.describe(percentiles=percentiles).to_frame("elapsed_days"))
report(pd.DataFrame({"earliest_timestamp_pct": [intervals.le(d).mean() * 100 for d in thresholds.index],
                     "latest_timestamp_pct": [latest_intervals.le(d).mean() * 100 for d in thresholds.index]}, index=thresholds.index))
report("Intervals are weighted by observed purchase pairs; frequent purchasers contribute more pairs.")
report("Single-invoice customers contribute no intervals. No later purchase observed is not proof of no return.")
report("Long intervals are less likely to be fully observed near the dataset boundaries. These percentages")
report("are conditional on observing a subsequent invoice, not population repeat-purchase probabilities.")
report("Same-day distinct invoices may be separate orders or administrative splits; the data alone cannot decide.")

report("\nMONTHLY ACTIVITY: IDENTIFIED LINE RECORDS")
monthly_activity = identified.groupby(identified["InvoiceDate"].dt.to_period("M")).agg(
    transaction_records=("InvoiceNo", "size"), distinct_invoices=("InvoiceNo", "nunique"),
    active_customers=("CustomerID", "nunique"), spending=("LineAmount", "sum"),
)
report(monthly_activity)
report(f"Identified date coverage: {identified['InvoiceDate'].min()} through {identified['InvoiceDate'].max()}.")
report("Counts use actual line months. A cross-month invoice, if present, can count in both months.")
report("December 2011 is incomplete (ends December 9); other month labels span calendar months,")
report("but calendar coverage does not establish complete source capture on every day.")
report("Calendar-month comparisons across 2010 and 2011 (December 2011 remains partial):")
seasonal = monthly_activity.copy()
seasonal["year"] = seasonal.index.year
seasonal["month"] = seasonal.index.month
report(seasonal.pivot(index="month", columns="year", values=["distinct_invoices", "active_customers", "spending"]))

report("\nZERO-PRICE IDENTIFIED RECORDS")
zero_lines = identified.loc[identified["UnitPrice"].eq(0)]
zero_orders = zero_lines.groupby(["CustomerID", "InvoiceNo"]).agg(
    zero_price_records=("StockCode", "size"), zero_price_quantity=("Quantity", "sum"))
zero_orders = zero_orders.join(orders.set_index(["CustomerID", "InvoiceNo"])[["order_value", "line_records", "first_timestamp"]])
zero_orders["invoice_value_group"] = np.where(zero_orders["order_value"].gt(0), "Positive-value invoice", "Entirely zero-value invoice")
report(f"Zero-price identified records: {len(zero_lines):,}; invoices: {len(zero_orders):,}; "
       f"customers: {zero_lines['CustomerID'].nunique():,}")
report(zero_orders.groupby("invoice_value_group").agg(invoices=("zero_price_records", "size"),
       zero_price_records=("zero_price_records", "sum")))
report(zero_orders.sort_values("order_value"))
report("A positive-value invoice can contain free lines. A wholly zero-value invoice requires an explicit")
report("business decision before counting it as a repeat purchase. Neither is excluded in this exploration.")

report("\nREPEATED BUSINESS RECORDS AND EXTREMES: IDENTIFIED ONLY")
duplicate_extra = identified.duplicated(subset=business_columns)
duplicate_all = identified.duplicated(subset=business_columns, keep=False)
report(f"Repeated business records beyond first: {duplicate_extra.sum():,}; "
       f"all records in repeated groups: {duplicate_all.sum():,}.")
report(f"Invoices affected: {identified.loc[duplicate_all, 'InvoiceNo'].nunique():,}; "
       f"customers affected: {identified.loc[duplicate_all, 'CustomerID'].nunique():,}.")
duplicate_value = identified.loc[duplicate_extra, "LineAmount"].sum()
report(f"Amount on repeats beyond first: {duplicate_value:,.3f} "
       f"({duplicate_value / identified['LineAmount'].sum() * 100:.3f}% of identified spending).")
report("This measures repeated-line exposure, not proven overstatement; legitimate repeated items are possible.")
report("Examples of repeated business records, including distinct source row IDs:")
report(identified.loc[duplicate_all, ["source_sheet", "source_row_id"] + business_columns].head(20))
for column in ["Quantity", "UnitPrice", "LineAmount"]:
    report(f"Ten largest line records by {column}; values retained:")
    report(identified.nlargest(10, column)[["CustomerID", "InvoiceNo", "StockCode", "Description", "Quantity", "UnitPrice", "LineAmount", "InvoiceDate"]])
report("Ten largest invoices by observed value:")
report(orders.nlargest(10, "order_value"))
report("The cleaned file contains no cancellation/negative-quantity records; it cannot establish whether")
report("large purchases were later returned. Extreme values are observations, not verified errors.")

fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
for ax, column, label in zip(axes, customers.columns,
        ["Distinct invoices per customer", "Total observed spending", "Average invoice value per customer"]):
    values = np.sort(customers[column].to_numpy(dtype=float))
    ax.step(values, np.arange(1, len(values) + 1) / len(values), where="post", color="#2463a6")
    ax.set_xscale("symlog", linthresh=1)
    ax.set(xlabel=label + "\nLog scale above 1", ylabel="Cumulative percentage of customers")
    ax.yaxis.set_major_formatter(PercentFormatter(1))
fig.suptitle(f"Observed purchasing behavior of {len(customers):,} identifiable customers")
fig.tight_layout()
fig.savefig(output / "customer_frequency_spending.png", dpi=160)
plt.close(fig)

fig, ax = plt.subplots(figsize=(9, 5))
for values, label, color in [(intervals, "All observed intervals", "#2463a6"),
                            (different_day_intervals, "Different-calendar-day intervals", "#d47820")]:
    values = np.sort(values.to_numpy(dtype=float))
    ax.step(values, np.arange(1, len(values) + 1) / len(values), where="post", label=label, color=color)
for days in [30, 60, 90, 180]:
    ax.axvline(days, color="gray", alpha=.35, linestyle="--")
ax.set(xlabel="Elapsed days between consecutive distinct invoices", ylabel="Cumulative percentage of observed intervals",
       title="Observed purchase intervals (earliest invoice timestamp)")
ax.yaxis.set_major_formatter(PercentFormatter(1))
ax.legend()
fig.tight_layout()
fig.savefig(output / "purchase_intervals.png", dpi=160)
plt.close(fig)

fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
positions = np.arange(len(monthly_activity))
for ax, column, label in zip(axes.flat, monthly_activity.columns,
        ["Invoice-line records", "Distinct invoices", "Unique active customers", "Spending (dataset monetary units)"]):
    ax.plot(positions, monthly_activity[column], marker="o", markersize=3, color="#2463a6")
    ax.axvspan(len(positions) - 1.5, len(positions) - .5, color="#d47820", alpha=.2)
    ax.set(ylabel=label, xlabel="Invoice month", ylim=(0, None))
    ax.set_xticks(positions[::2], monthly_activity.index.astype(str)[::2], rotation=60)
fig.suptitle("Identifiable-customer monthly activity — shaded December 2011 is partial")
fig.tight_layout()
fig.savefig(output / "identified_monthly_activity.png", dpi=160)
plt.close(fig)

report("\nIMPLICATIONS AND PLOT INTERPRETATIONS")
report("Customer curves show the typical customer and the high-frequency/high-spending tail without trimming values.")
report("Interval curves describe observed repeaters only; they cannot by themselves determine an outcome window.")
report("Monthly plots help compare seasonal activity; the shaded final month must not be treated as a full-month decline.")
for year in [2010, 2011]:
    year_activity = monthly_activity.loc[monthly_activity.index.year == year]
    report(f"Observed {year} peak invoice month: {year_activity['distinct_invoices'].idxmax()} "
           f"({year_activity['distinct_invoices'].max():,} invoices); peak active-customer month: "
           f"{year_activity['active_customers'].idxmax()} ({year_activity['active_customers'].max():,} customers).")
report("Both years show autumn increases and November peaks, suggesting seasonality. Two observed annual cycles")
report("cannot establish a stable seasonal mechanism or separate it from changes in business/customer coverage.")
report("Repeated business lines share an invoice and therefore do not add distinct invoices, but their amounts")
report("can affect observed spending and average invoice values. Their validity needs source confirmation.")
report("A repeat event still needs a decision on distinct invoice versus distinct purchase day, zero-value invoices,")
report("and a consistent date convention. Invoice identity prevents multiple lines from becoming multiple purchases.")
report("Use only information available before a future prediction cutoff. Equal follow-up requires ending eligible")
report("observation periods early enough to observe the chosen outcome horizon before December 9, 2011.")
report("The first observed invoice is not necessarily a customer's first-ever purchase. Comparing seasons and")
report("allowing adequate prior history matter; no observation window, outcome window or dependent variable is finalized.")
report("Identifiable customers remain a selected population, and their recorded histories may still be incomplete.")
(output / "customer_behavior_report.txt").write_text("\n\n".join(report_parts) + "\n", encoding="utf-8")
print(f"\nCustomer behavior report and three additional plots saved to: {output}")


# Candidate time windows: aggregate exploration only, no saved customer labels/features.
report_parts = []
report("CANDIDATE OBSERVATION AND OUTCOME PERIODS — PROVISIONAL")
qualifying_orders = orders.loc[orders["order_value"].gt(0)]
report(f"Qualifying identified positive-value invoices: {len(qualifying_orders):,}; "
       f"customers: {qualifying_orders['CustomerID'].nunique():,}.")
report("Distinct invoices; earliest invoice timestamp; positive total value, including free lines;")
report("same-day distinct invoices, repeated business lines and extremes retained. Source data unchanged.")
report("History is measured in calendar months; outcomes in elapsed calendar days.")
report("A cutoff is midnight on the first outcome day. History is [start, cutoff); outcome is")
report("[cutoff, cutoff + horizon days). Tables show inclusive calendar dates, ending the day before each boundary.")
coverage_start = df["InvoiceDate"].min().normalize()
# Conservatively do not use the partially observed final day for complete day windows.
followup_end_exclusive = df["InvoiceDate"].max().normalize()
report(f"Available first calendar date: {coverage_start.date()}; recorded endpoint: {df['InvoiceDate'].max()}.")
report(f"Complete-day outcome windows must end before {followup_end_exclusive.date()}.")
report("Completeness here means within the recorded calendar span; it does not prove source capture is exhaustive.")

candidate_rows = []
skipped = []
for cutoff in pd.date_range("2010-06-01", "2011-11-01", freq="MS"):
    for history_months in [6, 12]:
        history_start = cutoff - pd.DateOffset(months=history_months)
        if history_start < coverage_start:
            continue
        history_mask = qualifying_orders["first_timestamp"].ge(history_start) & qualifying_orders["first_timestamp"].lt(cutoff)
        eligible_ids = pd.Index(qualifying_orders.loc[history_mask, "CustomerID"].unique())
        for horizon_days in [30, 60, 90]:
            outcome_end = cutoff + pd.Timedelta(days=horizon_days)
            if outcome_end > followup_end_exclusive:
                skipped.append([cutoff.date(), history_months, horizon_days, "Incomplete future follow-up"])
                continue
            future_mask = qualifying_orders["first_timestamp"].ge(cutoff) & qualifying_orders["first_timestamp"].lt(outcome_end)
            future_ids = pd.Index(qualifying_orders.loc[future_mask, "CustomerID"].unique())
            repeat_count = len(eligible_ids.intersection(future_ids))
            candidate_rows.append({
                "cutoff": cutoff, "history_months": history_months, "horizon_days": horizon_days,
                "observation_start": history_start.date(),
                "observation_end": (cutoff - pd.Timedelta(days=1)).date(),
                "outcome_start": cutoff.date(), "outcome_end": (outcome_end - pd.Timedelta(days=1)).date(),
                "eligible_customers": len(eligible_ids), "repeat_customers": repeat_count,
                "repeat_pct": repeat_count / len(eligible_ids) * 100,
                "no_observed_repeat": len(eligible_ids) - repeat_count,
                "no_observed_repeat_pct": (len(eligible_ids) - repeat_count) / len(eligible_ids) * 100,
            })
candidates = pd.DataFrame(candidate_rows)
report("\nALL VALID CANDIDATES (counts refer only to customers eligible in that history window)")
report(candidates.drop(columns="cutoff"))
report("Excluded horizon combinations, not counted as nonrepeaters:")
report(pd.DataFrame(skipped, columns=["cutoff", "history_months", "horizon_days", "reason"]))

# All six definitions are available at these same cutoffs.
common_cutoffs = candidates.groupby("cutoff").size().loc[lambda x: x.eq(6)].index
common = candidates.loc[candidates["cutoff"].isin(common_cutoffs)]
report("\nMATCHED-CUTOFF COMPARISONS")
report(f"All 6 history/horizon combinations share {len(common_cutoffs)} monthly cutoffs: "
       f"{common_cutoffs.min().date()} through {common_cutoffs.max().date()}.")
report(common.groupby(["history_months", "horizon_days"]).agg(
    cutoffs=("cutoff", "size"), min_eligible=("eligible_customers", "min"),
    max_eligible=("eligible_customers", "max"), min_repeat_pct=("repeat_pct", "min"),
    max_repeat_pct=("repeat_pct", "max")))
history_comparison = common.loc[common["horizon_days"].eq(90)].pivot(
    index="cutoff", columns="history_months", values=["eligible_customers", "repeat_pct"])
history_comparison.columns = [f"{measure}_{months}m" for measure, months in history_comparison.columns]
history_comparison["additional_customers_12m"] = history_comparison["eligible_customers_12m"] - history_comparison["eligible_customers_6m"]
history_comparison["repeat_gap_12m_minus_6m_pp"] = history_comparison["repeat_pct_12m"] - history_comparison["repeat_pct_6m"]
report("12 versus 6 months at the same cutoff and 90-day horizon:")
report(history_comparison)
report("Longer history admits customers with older purchases, changing the eligible population, not merely")
report("the amount of history available. Horizon comparisons at a fixed history/cutoff use the same customers.")
report("Cutoffs overlap and customers recur: these descriptive comparisons are not independent replications.")
report("Monthly cutoff differences combine seasonal activity, cohort composition and temporal changes;")
report("they cannot isolate a causal seasonal effect. Late 2011 comparisons use only fully observed horizons.")

report("\nCHRONOLOGICAL VALIDATION FEASIBILITY")
# Illustrations keep the test cutoff common and training labels observable before it.
validation_rows = []
for history_months in [6, 12]:
    for horizon_days in [30, 60, 90]:
        for role, cutoff in [("Earlier training snapshot", pd.Timestamp("2011-06-01")),
                             ("Later testing snapshot", pd.Timestamp("2011-09-01"))]:
            row = candidates.loc[candidates["cutoff"].eq(cutoff)
                & candidates["history_months"].eq(history_months)
                & candidates["horizon_days"].eq(horizon_days)].iloc[0].to_dict()
            row["role"] = role
            validation_rows.append(row)
validation = pd.DataFrame(validation_rows)
report(validation[["role", "history_months", "horizon_days", "observation_start", "observation_end",
                   "outcome_start", "outcome_end", "eligible_customers", "repeat_pct"]])
report("At these illustrative cutoffs, even the 90-day training labels end August 29, 2011,")
report("before the September 1 test cutoff; the 90-day test outcome ends November 29, 2011.")
report("Both 6- and 12-month histories are available. No model or validation split has been fitted/finalized.")
report("Earliest feasible monthly training snapshot: June 2010 for 6-month history; December 2010 for 12-month history.")
report("Six months therefore allows more earlier validation snapshots; 12 months leaves fewer temporal comparisons.")
report("Customers can recur across snapshots, and history windows can overlap. This can represent forecasting")
report("existing customers later, but it is not an independent test on new customers. Do not use customer ID as")
report("a predictor, and acknowledge dependence if snapshots are pooled. A disjoint-customer test asks a different question.")
report("All predictors would need to use data available before their cutoff; tuning must precede the final test.")
report("Training outcomes must finish by the test cutoff. Adjacent monthly cutoffs fail that rule for 60/90-day labels.")

fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
for ax, history_months in zip(axes, [6, 12]):
    for horizon_days, color in zip([30, 60, 90], ["#2463a6", "#d47820", "#46804c"]):
        subset = common.loc[common["history_months"].eq(history_months) & common["horizon_days"].eq(horizon_days)]
        ax.plot(subset["cutoff"].dt.strftime("%Y-%m"), subset["repeat_pct"], marker="o",
                label=f"{horizon_days} days", color=color)
    ax.set(title=f"{history_months}-month history", xlabel="Outcome start month", ylabel="Eligible customers with a future purchase (%)", ylim=(0, 100))
    ax.tick_params(axis="x", rotation=60)
    ax.legend(title="Outcome horizon")
fig.suptitle("Candidate repeat-purchase rates at common cutoffs")
fig.tight_layout()
fig.savefig(output / "candidate_repeat_rates.png", dpi=160)
plt.close(fig)

fig, ax = plt.subplots(figsize=(10, 5))
for history_months, color in zip([6, 12], ["#2463a6", "#d47820"]):
    subset = common.loc[common["history_months"].eq(history_months) & common["horizon_days"].eq(90)]
    ax.plot(subset["cutoff"].dt.strftime("%Y-%m"), subset["eligible_customers"], marker="o",
            label=f"{history_months}-month history", color=color)
ax.set(xlabel="Outcome start month", ylabel="Eligible identifiable customers", ylim=(0, None),
       title="Longer history changes customer coverage at the same cutoff")
ax.tick_params(axis="x", rotation=60)
ax.legend()
fig.tight_layout()
fig.savefig(output / "candidate_customer_coverage.png", dpi=160)
plt.close(fig)

report("\nPROVISIONAL RECOMMENDATION AND TRADE-OFFS")
report("Use 6-month history with a 90-day outcome as a leading exploratory design, with 60 days as")
report("a shorter-cycle sensitivity comparison and 12-month history as a broader-coverage comparison.")
report("Six months focuses on recently active customers and permits more historical validation snapshots.")
report("Twelve months captures annual/less frequent buyers and spans more seasons but changes the target population.")
report("Ninety days allows more delayed purchases and supports a quarterly marketing question; 60 days offers")
report("faster feedback. This marketing cadence is a proposed use case, not a documented business requirement.")
report("Thirty days suits immediate-response campaigns but classifies slower returners as nonrepeaters for that horizon.")
report("Do not select solely for class balance: check coverage, the intended marketing decision and stability across cutoffs.")
report("June 1 training and September 1 testing are feasible illustrations. The autumn test coincides with higher")
report("activity, so it tests a seasonal shift and cannot establish year-round performance on its own.")
report("Within each horizon, no observed purchase means none recorded during that finite window, not permanent churn.")
report("These aggregate comparisons do not establish predictive performance. No dependent variable, model-ready")
report("customer table, observation/outcome period or train/test split has been finalized or saved.")
(output / "candidate_period_report.txt").write_text("\n\n".join(report_parts) + "\n", encoding="utf-8")
# Only aggregate candidate counts/rates and dates are saved, never customer-level labels.
candidates.drop(columns="cutoff").to_csv(output / "candidate_period_summary.csv", index=False)
print(f"\nCandidate period report, aggregate summary and two plots saved to: {output}")


# Explore the saved customer features without changing their values or categories.
feature_explore_dir = root / "explore" / ("customer_predictor_review_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
feature_explore_dir.mkdir()
report_parts = []
customer_data = pd.read_csv(root / "logistic_customer_features.csv", dtype={"CustomerID": "string", "country": "string"})
predictors = ["recency", "frequency", "monetary", "average_order_value", "product_variety", "customer_tenure", "frequency_change"]
report("CUSTOMER PREDICTOR EXPLORATION — UNADJUSTED DESCRIPTIVE RELATIONSHIPS")
report(f"Customers: {len(customer_data):,}; duplicates: {customer_data['CustomerID'].duplicated().sum():,}.")
report(customer_data.isna().sum().to_frame("missing"))
if customer_data["CustomerID"].duplicated().any() or customer_data.isna().any().any():
    raise ValueError("Unexpected duplicates or missing feature values; report before continuing.")
baseline = customer_data["repeat_purchase"].mean() * 100
report(f"Overall observed repeat-purchase rate: {baseline:.2f}%.")
descriptive = customer_data[predictors].describe(percentiles=[.01, .05, .25, .50, .75, .90, .95, .99]).T
descriptive["skewness"] = customer_data[predictors].skew()
report("\nNUMERICAL DISTRIBUTIONS (sample SD and pandas adjusted Fisher-Pearson skewness)")
report(descriptive)
descriptive.to_csv(feature_explore_dir / "numerical_descriptive_statistics.csv")
group_statistics = customer_data.groupby("repeat_purchase")[predictors].agg(["count", "mean", "median", "std"])
report("\nNUMERICAL CHARACTERISTICS BY OUTCOME")
report(group_statistics)
group_statistics.to_csv(feature_explore_dir / "numerical_by_outcome.csv")

# Full-range raw-value plots retain every customer, including extremes.
fig, axes = plt.subplots(7, 2, figsize=(12, 23))
for row, column in enumerate(predictors):
    values = customer_data[column].to_numpy(dtype=float)
    axes[row, 0].hist(values, bins=40, color="#2463a6", edgecolor="white")
    axes[row, 0].set(title=f"{column}: full-range histogram", xlabel=column, ylabel="Customers")
    axes[row, 1].boxplot(values, orientation="horizontal", showfliers=True,
                        flierprops={"markersize": 3, "alpha": .45})
    axes[row, 1].set(title=f"{column}: full-range boxplot", xlabel=column, yticks=[])
fig.suptitle("Seven numerical candidate predictors — all 2,807 customers retained", y=1)
fig.tight_layout()
fig.savefig(feature_explore_dir / "histograms_boxplots_full_range.png", dpi=140, bbox_inches="tight")
plt.close(fig)

# A second display helps inspect long positive tails; source values stay unchanged.
fig, axes = plt.subplots(2, 2, figsize=(11, 8))
for ax, column in zip(axes.flat, ["frequency", "monetary", "average_order_value", "product_variety"]):
    values = customer_data[column].to_numpy(dtype=float)
    ax.hist(values, bins=np.geomspace(values.min(), values.max() * (1 + 1e-12), 30), color="#2463a6", edgecolor="white")
    ax.set_xscale("log")
    ax.set(title=column, xlabel=f"{column} (logarithmic display axis)", ylabel="Customers per log-spaced bin")
fig.suptitle("Positive skewed predictors — display scale only, all observations retained")
fig.tight_layout()
fig.savefig(feature_explore_dir / "positive_predictors_log_display.png", dpi=150)
plt.close(fig)

report("\nEXTREME OBSERVATIONS")
extreme_rows = []
for column in predictors:
    q1, q3 = customer_data[column].quantile([.25, .75])
    lower, upper = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
    extreme_rows.append([column, lower, upper, customer_data[column].lt(lower).sum(), customer_data[column].gt(upper).sum()])
extremes = pd.DataFrame(extreme_rows, columns=["variable", "lower_1.5IQR_fence", "upper_1.5IQR_fence", "below_fence", "above_fence"])
report(extremes)
report("Boxplot fences are descriptive flags, not evidence of errors or instructions to remove customers.")
extremes.to_csv(feature_explore_dir / "boxplot_extreme_counts.csv", index=False)
for column in ["frequency", "monetary", "average_order_value", "product_variety"]:
    report(f"Largest five values of {column}:")
    report(customer_data.nlargest(5, column)[["CustomerID", column, "repeat_purchase"]])

# Fixed, interpretable ranges are for this exploration only, not chosen model forms.
range_definitions = {
    "recency": ([0, 30, 60, 90, 120, 150, 184], ["1–30", "31–60", "61–90", "91–120", "121–150", "151–184"]),
    "frequency": ([0, 1, 2, 3, 5, 10, np.inf], ["1", "2", "3", "4–5", "6–10", "11+"]),
    "monetary": ([0, 250, 500, 1000, 2500, 5000, np.inf], ["(0,250]", "(250,500]", "(500,1000]", "(1000,2500]", "(2500,5000]", ">5000"]),
    "average_order_value": ([0, 100, 200, 300, 500, 1000, np.inf], ["(0,100]", "(100,200]", "(200,300]", "(300,500]", "(500,1000]", ">1000"]),
    "product_variety": ([0, 10, 25, 50, 100, 200, np.inf], ["1–10", "11–25", "26–50", "51–100", "101–200", "201+"]),
    "customer_tenure": ([0, 30, 90, 184, 365, 550, 639], ["1–30", "31–90", "91–184", "185–365", "366–550", "551–639"]),
    "frequency_change": ([-np.inf, -3, -1, 0, 1, 3, np.inf], ["≤−3", "−2 to −1", "0", "+1", "+2 to +3", "≥+4"]),
}
range_tables = []
fig, axes = plt.subplots(4, 2, figsize=(13, 18))
for ax, column in zip(axes.flat, predictors):
    edges, labels = range_definitions[column]
    ranges = pd.cut(customer_data[column], bins=edges, labels=labels, right=True)
    if ranges.isna().any():
        raise ValueError(f"Ranges fail to cover all observations for {column}")
    table = customer_data.groupby(ranges, observed=False)["repeat_purchase"].agg(["size", "sum", "mean"])
    table.columns = ["customers", "repeat_customers", "repeat_rate"]
    table["repeat_pct"] = table.pop("repeat_rate") * 100
    report(f"\nOBSERVED REPEAT PURCHASE BY {column} RANGE")
    report(table)
    exported = table.rename_axis("range").reset_index()
    exported.insert(0, "variable", column)
    range_tables.append(exported)
    ax.plot(np.arange(len(table)), table["repeat_pct"], marker="o", color="#2463a6")
    ax.axhline(baseline, linestyle="--", color="gray", label="Overall rate")
    ax.set_xticks(np.arange(len(table)), [f"{label}\nn={int(n):,}" for label, n in zip(table.index, table["customers"])], rotation=25)
    ax.set(title=column, xlabel="Predictor range and customer count", ylabel="Observed repeat purchase (%)", ylim=(0, 100))
axes.flat[-1].axis("off")
fig.suptitle("Unadjusted repeat-purchase rates by descriptive predictor ranges", y=1)
fig.tight_layout()
fig.savefig(feature_explore_dir / "repeat_rates_by_predictor_range.png", dpi=150, bbox_inches="tight")
plt.close(fig)
all_ranges = pd.concat(range_tables, ignore_index=True)
all_ranges.to_csv(feature_explore_dir / "repeat_rates_by_predictor_range.csv", index=False)

activity = pd.Series(np.select([customer_data["frequency_change"].lt(0), customer_data["frequency_change"].gt(0)],
                              ["Declining", "Increasing"], default="Stable"), index=customer_data.index, name="activity")
# Tenure is calendar-day based. Exactly 184 days means first purchase on March 1.
history_threshold = (pd.Timestamp("2011-09-01") - pd.Timestamp("2011-03-01")).days
history_group = pd.Series(np.where(customer_data["customer_tenure"].gt(history_threshold),
    "First observed before March 2011", "First observed March–August 2011"), index=customer_data.index, name="history_group")
activity_summary = customer_data.groupby(activity)["repeat_purchase"].agg(["size", "sum", "mean"]).reindex(["Declining", "Stable", "Increasing"])
activity_summary.columns = ["customers", "repeat_customers", "repeat_rate"]
activity_summary["repeat_pct"] = activity_summary.pop("repeat_rate") * 100
history_activity = customer_data.groupby([history_group, activity])["repeat_purchase"].agg(["size", "sum", "mean"])
history_activity.columns = ["customers", "repeat_customers", "repeat_rate"]
history_activity["repeat_pct"] = history_activity.pop("repeat_rate") * 100
report("\nPURCHASING ACTIVITY CHANGE")
report(activity_summary)
report("History split: tenure >184 days means first observed before March 1; tenure <=184 means first observed within the observation period.")
report(history_activity)
activity_summary.to_csv(feature_explore_dir / "activity_change_summary.csv")
history_activity.to_csv(feature_explore_dir / "activity_change_by_history.csv")
fig, axes = plt.subplots(1, 3, figsize=(14, 5), sharey=True)
for ax, title, table in [(axes[0], "All eligible customers", activity_summary)] + [
    (axes[i + 1], name, history_activity.loc[name].reindex(["Declining", "Stable", "Increasing"]))
    for i, name in enumerate(history_activity.index.get_level_values(0).unique())]:
    ax.bar(np.arange(3), table["repeat_pct"], color=["#d47820", "#777777", "#2463a6"])
    ax.set_xticks(np.arange(3), [f"{label}\nn={n:,}" for label, n in zip(table.index, table["customers"])])
    ax.set(title=title, ylabel="Observed repeat purchase (%)", xlabel="Purchasing activity", ylim=(0, 100))
    for i, rate in enumerate(table["repeat_pct"]):
        ax.text(i, rate + 2, f"{rate:.1f}%", ha="center")
fig.suptitle("Activity changes and observed purchasing history — unadjusted comparisons")
fig.tight_layout()
fig.savefig(feature_explore_dir / "activity_change_by_history.png", dpi=160)
plt.close(fig)

pearson = customer_data[predictors].corr(method="pearson")
# Spearman is Pearson correlation of average ranks; handles ties without scipy.
spearman = customer_data[predictors].rank(method="average").corr(method="pearson")
report("\nPEARSON CORRELATIONS")
report(pearson)
report("\nSPEARMAN CORRELATIONS (average ranks for ties)")
report(spearman)
pearson.to_csv(feature_explore_dir / "pearson_correlations.csv")
spearman.to_csv(feature_explore_dir / "spearman_correlations.csv")
fig, axes = plt.subplots(1, 2, figsize=(15, 7))
for ax, matrix, title in [(axes[0], pearson, "Pearson"), (axes[1], spearman, "Spearman")]:
    heat = ax.imshow(matrix, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(7), predictors, rotation=55, ha="right")
    ax.set_yticks(range(7), predictors)
    ax.set_title(title)
    for i in range(7):
        for j in range(7):
            ax.text(j, i, f"{matrix.iloc[i, j]:.2f}", ha="center", va="center",
                    color="white" if abs(matrix.iloc[i, j]) > .65 else "black", fontsize=9)
fig.suptitle("Relationships among numerical candidate predictors")
fig.subplots_adjust(left=.12, right=.84, bottom=.28, top=.9, wspace=.55)
colorbar_axis = fig.add_axes([.9, .32, .015, .5])
fig.colorbar(heat, cax=colorbar_axis, label="Correlation")
fig.savefig(feature_explore_dir / "correlation_heatmaps.png", dpi=150, bbox_inches="tight")
plt.close(fig)
correlation_pairs = pd.DataFrame([
    [a, b, pearson.loc[a, b], spearman.loc[a, b]]
    for i, a in enumerate(predictors) for b in predictors[i + 1:]
], columns=["variable_1", "variable_2", "pearson", "spearman"])
report("Largest absolute Spearman correlations:")
report(correlation_pairs.loc[correlation_pairs["spearman"].abs().nlargest(8).index])
identity_error = (customer_data["monetary"] - customer_data["frequency"] * customer_data["average_order_value"]).abs().max()
report(f"Maximum absolute monetary - frequency * average_order_value: {identity_error:.12g}.")

country_rates = customer_data.groupby("country")["repeat_purchase"].agg(["size", "sum", "mean"])
country_rates.columns = ["customers", "repeat_customers", "repeat_rate"]
country_rates["no_repeat_customers"] = country_rates["customers"] - country_rates["repeat_customers"]
country_rates["repeat_pct"] = country_rates.pop("repeat_rate") * 100
country_rates["sparse_n_below_20"] = country_rates["customers"].lt(20)
country_rates["single_outcome_category"] = country_rates["repeat_customers"].eq(0) | country_rates["no_repeat_customers"].eq(0)
country_rates = country_rates.sort_values("customers", ascending=False)
market_group = pd.Series(np.select([customer_data["country"].eq("United Kingdom").to_numpy(dtype=bool),
                                    customer_data["country"].eq("Unspecified").to_numpy(dtype=bool)],
                                   ["United Kingdom", "Unspecified"], default="Known non-UK"), index=customer_data.index, name="descriptive_market")
market_rates = customer_data.groupby(market_group)["repeat_purchase"].agg(["size", "sum", "mean"])
market_rates.columns = ["customers", "repeat_customers", "repeat_rate"]
market_rates["repeat_pct"] = market_rates.pop("repeat_rate") * 100
report("\nINDIVIDUAL COUNTRY COUNTS AND OUTCOMES")
report(country_rates)
report("Sparse means n<20 as a descriptive review flag, not a finalized modeling rule.")
report("\nDESCRIPTIVE MARKET GROUPS — NOT SAVED INTO THE FEATURE DATASET")
report(market_rates)
country_rates.to_csv(feature_explore_dir / "country_repeat_rates.csv")
market_rates.to_csv(feature_explore_dir / "descriptive_market_repeat_rates.csv")
fig, ax = plt.subplots(figsize=(10, 10))
ax.barh(np.arange(len(country_rates)), country_rates["repeat_pct"], color="#2463a6")
ax.set_yticks(np.arange(len(country_rates)), [f"{name} (n={row['customers']:,})" for name, row in country_rates.iterrows()], fontsize=8)
ax.invert_yaxis()
ax.axvline(baseline, color="gray", linestyle="--")
ax.set(xlabel="Observed repeat purchase (%)", ylabel="Country and customer count", xlim=(0, 100),
       title="Individual-country repeat rates — small categories require caution")
fig.tight_layout()
fig.savefig(feature_explore_dir / "country_repeat_rates.png", dpi=150)
plt.close(fig)

report("\nINTERPRETATION AND SPECIFICATION CONSIDERATIONS")
report("Observed range contrasts (each is unadjusted):")
for column in ["recency", "frequency", "monetary", "product_variety"]:
    subset = all_ranges.loc[all_ranges["variable"].eq(column)]
    low, high = subset.iloc[0], subset.iloc[-1]
    report(f"{column}: {low['range']} has {low['repeat_pct']:.2f}% repeat purchases (n={low['customers']:,}); "
           f"{high['range']} has {high['repeat_pct']:.2f}% (n={high['customers']:,}).")
report("Average order value shows a rise followed by a plateau and a small upper-bin decline; tenure and")
report("frequency change have nonmonotonic binned patterns. These warrant attention to functional form, not automatic transformations.")
report("Stable activity has the highest aggregate repeat rate of the three activity groups, while large declines")
report("also have high observed rates. Stable eligible customers necessarily have purchases in both three-month halves")
report("and at least two invoices; customers with a single invoice cannot be stable. This mechanical frequency difference matters.")
report("Histograms and boxplots use all observations. Supplemental logarithmic display axes change only the plots, not feature values.")
report("Positive spending/count predictors have long tails; compare medians, high percentiles and ranks rather than relying on means alone.")
report("The binned rate curves may reveal plateaus, reversals or thresholds. They do not establish linearity or nonlinearity on the log-odds scale;")
report("curvature in probability can occur even with a linear logit. Ranges are descriptive choices and sparse bins have unstable rates.")
report("Activity change partly reflects recency and purchase frequency. Customers first observed late in the observation period have less")
report("opportunity to purchase in March–May, so increasing activity is not necessarily acceleration in an established relationship.")
report("The history strata describe first observed purchases, not verified acquisition dates; this is not a formal interaction test.")
report("monetary = frequency * average_order_value creates deterministic redundancy. This is not automatically exact linear collinearity")
report("among raw main-effect columns, but all three carry linked information. If all three were logged later, their logs would be exactly")
report("linearly dependent. No such transformations are performed here. Product variety may overlap strongly with frequency and monetary.")
report("Pearson correlations can be driven by extremes; Spearman assesses ranked monotonic association. Pairwise correlations alone")
report("do not settle conditional redundancy or dictate which variables belong in a model.")
report(f"Countries with fewer than 20 customers: {country_rates['sparse_n_below_20'].sum()} of {len(country_rates)}; "
       f"countries with only one observed outcome class: {country_rates['single_outcome_category'].sum()}.")
report("Sparse country indicators may give imprecise estimates or separation when a category has only one outcome class.")
report("Unspecified is an unknown geographic market, not a known non-UK market. The three-market comparison is descriptive only.")
report("Every relationship reported is unadjusted. Associations can weaken, reverse or disappear after controlling for other predictors.")
report("These results identify questions for specification; they neither select predictors/interactions nor establish causal effects or predictive performance.")
(feature_explore_dir / "predictor_exploration_report.txt").write_text("\n\n".join(report_parts) + "\n", encoding="utf-8")
print(f"\nCustomer predictor reports, tables and graphs saved to: {feature_explore_dir}")
