"""Initial quality checks and customer-level dataset for Online Retail II.

Uses the group's prepared purchase-only CSV. The raw data are not modified.
Run from the project root with: python features/initial_quality_and_customer_level.py
"""

from pathlib import Path

import pandas as pd
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "cleaned_outputs" / "online_retail_II_clean.csv"
OUTPUT_DIR = ROOT / "features"
CUSTOMER_OUTPUT = OUTPUT_DIR / "customer_level.csv"
MISSING_OUTPUT = OUTPUT_DIR / "initial_quality_missingness.csv"
SUMMARY_OUTPUT = OUTPUT_DIR / "initial_quality_summary.csv"
REPORT_OUTPUT = OUTPUT_DIR / "initial_quality_report.txt"


df = pd.read_csv(
    SOURCE,
    dtype={
        "InvoiceNo": "string",
        "StockCode": "string",
        "CustomerID": "string",
        "Country": "string",
    },
    parse_dates=["InvoiceDate"],
)

# The prepared file already contains the group's documented purchase-only rules.
# Validate the important fields rather than re-cleaning or modifying the source.
df["LineAmount_check"] = df["Quantity"] * df["UnitPrice"]
if not np.isclose(df["LineAmount_check"], df["LineAmount"], rtol=1e-12, atol=1e-10).all():
    raise ValueError("LineAmount does not equal Quantity * UnitPrice for every row.")
if not df["InvoiceDate"].notna().all():
    raise ValueError("InvoiceDate contains missing values.")

rows_start = len(df)
variables = len(df.columns) - 1  # exclude the temporary validation column

# Missingness and types describe the supplied CSV, excluding the temporary check.
source_columns = [c for c in df.columns if c != "LineAmount_check"]
missingness = pd.DataFrame(
    {
        "variable": source_columns,
        "data_type": [str(df[c].dtype) for c in source_columns],
        "missing_count": [int(df[c].isna().sum()) for c in source_columns],
    }
)
missingness["missing_pct"] = missingness["missing_count"] / rows_start * 100
missingness.to_csv(MISSING_OUTPUT, index=False)

# Exact duplicates are evaluated but retained. Repeated invoice lines can be
# legitimate when the same product, quantity, price, and timestamp recur.
exact_duplicate_rows = int(df[source_columns].duplicated(keep=False).sum())
exact_duplicate_extra_rows = int(df[source_columns].duplicated(keep="first").sum())
duplicate_groups = int(df[source_columns].value_counts(dropna=False).gt(1).sum())

checks = {
    "canceled_invoices": df["is_cancellation"].eq(True),
    "negative_quantities": df["Quantity"] < 0,
    "zero_unit_prices": df["UnitPrice"] == 0,
    "negative_unit_prices": df["UnitPrice"] < 0,
    "missing_customer_ids": df["CustomerID"].isna(),
}

# Sequential removal counts make overlap explicit. Existing purchase-only rules
# have already removed cancellation and negative-value rows; zero prices remain.
remaining = pd.Series(True, index=df.index)
removal_rows = []
for step, mask in [
    ("Missing CustomerID", checks["missing_customer_ids"]),
    ("Canceled invoice", checks["canceled_invoices"]),
    ("Negative quantity", checks["negative_quantities"]),
    ("Negative unit price", checks["negative_unit_prices"]),
]:
    removed = int((remaining & mask).sum())
    removal_rows.append(
        {
            "step": step,
            "removed_at_step": removed,
            "remaining_after_step": int((remaining & ~mask).sum()),
        }
    )
    remaining &= ~mask

customer_lines = df.loc[remaining].copy()
reference_date = df["InvoiceDate"].max().normalize() + pd.Timedelta(days=1)

# Invoice-level aggregation prevents multiple product lines from counting as
# multiple purchases. Zero-price lines remain eligible; spending is gross
# qualifying spend because this prepared file contains no returns/cancellations.
invoice_customer_counts = customer_lines.groupby("InvoiceNo")["CustomerID"].nunique()
ambiguous_invoices = int(invoice_customer_counts.gt(1).sum())
invoice_level = customer_lines.groupby(["CustomerID", "InvoiceNo"], as_index=False).agg(
    invoice_date=("InvoiceDate", "max"), invoice_value=("LineAmount", "sum")
)

customer_level = invoice_level.groupby("CustomerID", as_index=False).agg(
    last_purchase_date=("invoice_date", "max"),
    frequency=("InvoiceNo", "nunique"),
    monetary_value_gross_gbp=("invoice_value", "sum"),
)
customer_level["recency_days"] = (
    reference_date - customer_level["last_purchase_date"].dt.normalize()
).dt.days
customer_level["average_order_value_gbp"] = (
    customer_level["monetary_value_gross_gbp"] / customer_level["frequency"]
)
customer_level["observed_repeat_purchaser"] = (
    customer_level["frequency"] >= 2
).astype("int64")
customer_level["reference_date"] = reference_date
customer_level = customer_level[
    [
        "CustomerID",
        "last_purchase_date",
        "reference_date",
        "recency_days",
        "frequency",
        "monetary_value_gross_gbp",
        "average_order_value_gbp",
        "observed_repeat_purchaser",
    ]
].sort_values("CustomerID")
customer_level.to_csv(CUSTOMER_OUTPUT, index=False)

summary = pd.DataFrame(
    [
        ["Original observations", rows_start],
        ["Original variables", variables],
        ["Exact duplicate rows flagged", exact_duplicate_rows],
        ["Exact duplicate groups", duplicate_groups],
        ["Exact duplicate extra rows retained", exact_duplicate_extra_rows],
        ["Rows with missing CustomerID", int(checks["missing_customer_ids"].sum())],
        ["Rows retained for customer analysis", len(customer_lines)],
        ["Canceled invoice rows in supplied file", int(checks["canceled_invoices"].sum())],
        ["Negative quantity rows in supplied file", int(checks["negative_quantities"].sum())],
        ["Zero unit-price rows retained", int(checks["zero_unit_prices"].sum())],
        ["Negative unit-price rows in supplied file", int(checks["negative_unit_prices"].sum())],
        ["Distinct qualifying invoices", invoice_level["InvoiceNo"].nunique()],
        ["Identifiable customers", customer_level["CustomerID"].nunique()],
        ["Observed repeat purchasers", int(customer_level["observed_repeat_purchaser"].sum())],
        ["Non-repeat purchasers observed", int((customer_level["observed_repeat_purchaser"] == 0).sum())],
    ],
    columns=["metric", "value"],
)
summary.to_csv(SUMMARY_OUTPUT, index=False)

removal_text = "\n".join(
    f"{row['step']}: {row['removed_at_step']:,} removed; "
    f"{row['remaining_after_step']:,} remaining"
    for row in removal_rows
)
report = f"""INITIAL DATA QUALITY CHECKS AND CUSTOMER-LEVEL DATASET

Source: {SOURCE.name}
Rows: {rows_start:,}; variables: {variables}
Date range: {df['InvoiceDate'].min()} through {df['InvoiceDate'].max()}
Unit of observation: one product line on an invoice.

DATA TYPES AND MISSINGNESS
See {MISSING_OUTPUT.name}. Identifiers are loaded as strings; InvoiceDate is datetime; Quantity, UnitPrice, and LineAmount are numeric.

DUPLICATES
Exact duplicate rows flagged: {exact_duplicate_rows:,}; duplicate groups: {duplicate_groups:,}; extra duplicate rows: {exact_duplicate_extra_rows:,}.
Duplicates were retained because repeated invoice lines can be legitimate and the file does not provide evidence that an exact repeat is an error. Invoice-level frequency counts distinct invoice numbers, so duplicate lines do not inflate purchase frequency.

TRANSACTION RULES
The supplied CSV is the group's prepared purchase-only dataset. Canceled invoices and negative quantities are absent from this file and therefore contribute zero rows to subsequent customer analysis. Negative unit prices are also absent. Zero-price rows are present and retained as valid zero-cost lines under the documented rules.
LineAmount is validated as Quantity * UnitPrice and is measured in British pounds (GBP).

SEQUENTIAL REMOVAL COUNTS
{removal_text}
The only removal from this supplied file for customer-level analysis is the exclusion of rows without CustomerID. These rows cannot be assigned to a unique customer or used to calculate customer-level repeat behavior.

CUSTOMER-LEVEL CALCULATIONS
Reference date: {reference_date.date()}, defined as one day after the last date in the supplied observation period.
Recency = reference date minus each customer's most recent qualifying invoice date, in calendar days.
Frequency = number of distinct qualifying invoice numbers associated with the customer.
Monetary value = sum of invoice line values across qualifying purchases, reported as gross qualifying spend in GBP. Returns/cancellations are not present in the supplied file, so no returns are netted against spending.
Average order value = gross monetary value divided by frequency.
Observed repeat purchaser = 1 when frequency >= 2, otherwise 0.

FINAL COUNTS
Qualifying invoices: {invoice_level['InvoiceNo'].nunique():,}
Identifiable customers: {customer_level['CustomerID'].nunique():,}
Observed repeat purchasers: {int(customer_level['observed_repeat_purchaser'].sum()):,}
Observed non-repeat purchasers: {int((customer_level['observed_repeat_purchaser'] == 0).sum()):,}
Invoices linked to multiple CustomerIDs: {ambiguous_invoices:,}

Outputs: {MISSING_OUTPUT.name}, {SUMMARY_OUTPUT.name}, and {CUSTOMER_OUTPUT.name}.
"""
REPORT_OUTPUT.write_text(report, encoding="utf-8")
print(report)
