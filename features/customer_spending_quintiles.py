"""Create customer spending quintiles and a presentation chart."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "features" / "customer_level.csv"
TABLE = ROOT / "features" / "customer_spending_quintiles_table.csv"
CHART = ROOT / "features" / "customer_spending_quintiles.png"
REPORT = ROOT / "features" / "customer_spending_quintiles_report.txt"

customers = pd.read_csv(SOURCE, dtype={"CustomerID": "string"})
if customers["CustomerID"].duplicated().any():
    raise ValueError("Customer summary must contain one row per customer.")

# Rank by spending; CustomerID is a deterministic tie-breaker. This keeps the
# five groups approximately equal in size. Equal-spend customers can therefore
# be split across a boundary only when needed to achieve the target sizes.
ranked = customers.sort_values(
    ["monetary_value_gross_gbp", "CustomerID"], ascending=[True, True]
).reset_index(drop=True)
ranked["spending_group_number"] = pd.qcut(
    ranked.index, q=5, labels=False
) + 1
labels = {
    1: "Group 1 (lowest)",
    2: "Group 2",
    3: "Group 3",
    4: "Group 4",
    5: "Group 5 (highest)",
}
ranked["spending_group"] = ranked["spending_group_number"].map(labels)

total_spending = ranked["monetary_value_gross_gbp"].sum()
table = ranked.groupby(["spending_group_number", "spending_group"], sort=True).agg(
    customers=("CustomerID", "size"),
    total_spending_gbp=("monetary_value_gross_gbp", "sum"),
    minimum_customer_spend_gbp=("monetary_value_gross_gbp", "min"),
    maximum_customer_spend_gbp=("monetary_value_gross_gbp", "max"),
).reset_index()
table["share_of_total_spending_pct"] = (
    table["total_spending_gbp"] / total_spending * 100
)
table.to_csv(TABLE, index=False)

if int(table["customers"].sum()) != len(customers):
    raise ValueError("Spending groups do not cover all customers.")
if abs(table["total_spending_gbp"].sum() - total_spending) > 0.01:
    raise ValueError("Spending groups do not reconcile to total spending.")

fig, ax = plt.subplots(figsize=(10, 6), dpi=300)
colors = ["#2b6cb0"] * 4 + ["#d95f02"]
bars = ax.bar(table["spending_group"], table["share_of_total_spending_pct"], color=colors)
ax.set_xlabel("Customer gross qualifying spending group")
ax.set_ylabel("Share of total spending (%)")
ax.set_title("Share of gross qualifying spending by customer spending group")
ax.set_ylim(0, max(table["share_of_total_spending_pct"]) * 1.2)
ax.grid(axis="y", alpha=0.25)
ax.set_axisbelow(True)
for bar, pct in zip(bars, table["share_of_total_spending_pct"]):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.6,
            f"{pct:.1f}%", ha="center", va="bottom", fontsize=10)
fig.tight_layout()
fig.savefig(CHART, dpi=300, bbox_inches="tight")
plt.close(fig)

report = f"""CUSTOMER SPENDING GROUPS

Included customers: {len(customers):,}
Total gross qualifying spending: £{total_spending:,.2f}
Grouping: customers ranked from lowest to highest gross qualifying monetary value and split into five approximately equal-sized groups.
Tie handling: CustomerID was used as a deterministic secondary sort key. Equal-spend customers may be split at a group boundary only when necessary to keep group sizes approximately equal.
Group counts: {table['customers'].tolist()}
Group spending total: £{table['total_spending_gbp'].sum():,.2f}
Highest-spending group share: {table.loc[table['spending_group_number'].eq(5), 'share_of_total_spending_pct'].iloc[0]:.2f}%
"""
REPORT.write_text(report, encoding="utf-8")
print(table.to_string(index=False, float_format=lambda x: f"{x:,.2f}"))
print(report)
