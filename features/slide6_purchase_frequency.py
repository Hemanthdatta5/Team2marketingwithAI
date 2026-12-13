"""Create the Slide 6 purchase-frequency table and chart."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "features" / "customer_level.csv"
TABLE = ROOT / "features" / "slide6_purchase_frequency_table.csv"
CHART = ROOT / "features" / "slide6_purchase_frequency.png"

customers = pd.read_csv(SOURCE, dtype={"CustomerID": "string"})
if customers["CustomerID"].duplicated().any():
    raise ValueError("Customer summary must contain one row per customer.")

groups = pd.cut(
    customers["frequency"],
    bins=[0, 1, 2, 3, 5, 10, float("inf")],
    labels=["1", "2", "3", "4-5", "6-10", "11+"],
    include_lowest=True,
)
table = groups.value_counts(sort=False).rename_axis("orders_per_customer").reset_index(name="customers")
table["percentage"] = table["customers"] / len(customers) * 100
table.to_csv(TABLE, index=False)

one_order = int((customers["frequency"] == 1).sum())
two_or_more = int((customers["frequency"] >= 2).sum())
if len(customers) != 5854 or one_order != 1620 or two_or_more != 4234:
    raise ValueError("Customer totals do not match the verified summary.")
if int(table["customers"].sum()) != len(customers):
    raise ValueError("The six frequency groups do not cover all customers.")

fig, ax = plt.subplots(figsize=(10, 6), dpi=300)
colors = ["#d95f02"] + ["#2b6cb0"] * 5
bars = ax.bar(table["orders_per_customer"], table["percentage"], color=colors, width=0.68)
ax.set_xlabel("Distinct qualifying orders per customer")
ax.set_ylabel("Customers (%)")
ax.set_title("Customer distribution by observed purchase frequency")
ax.set_ylim(0, max(table["percentage"]) * 1.2)
ax.grid(axis="y", alpha=0.25)
ax.set_axisbelow(True)
for bar, pct in zip(bars, table["percentage"]):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.6,
            f"{pct:.1f}%", ha="center", va="bottom", fontsize=10)
ax.text(0.01, 0.98, "One-order customers highlighted", transform=ax.transAxes,
        ha="left", va="top", fontsize=9, color="#d95f02")
fig.tight_layout()
fig.savefig(CHART, dpi=300, bbox_inches="tight")
plt.close(fig)

print(table.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
print(f"Total customers: {len(customers):,}")
print(f"One observed order: {one_order:,}")
print(f"Two or more observed orders: {two_or_more:,}")
