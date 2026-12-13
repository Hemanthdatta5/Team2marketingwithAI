"""Create recency comparison table and boxplot by observed order count."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "features" / "customer_level.csv"
TABLE = ROOT / "features" / "recency_by_purchase_group_table.csv"
CHART = ROOT / "features" / "recency_by_purchase_group.png"

customers = pd.read_csv(SOURCE, dtype={"CustomerID": "string"})
customers["purchase_group"] = customers["frequency"].ge(2).map(
    {False: "Exactly 1 order", True: "2+ orders"}
)
order = ["Exactly 1 order", "2+ orders"]
table = []
for group in order:
    values = customers.loc[customers["purchase_group"].eq(group), "recency_days"]
    table.append(
        {
            "purchase_group": group,
            "customers": len(values),
            "median_recency_days": values.median(),
            "p25_recency_days": values.quantile(0.25),
            "p75_recency_days": values.quantile(0.75),
        }
    )
table = pd.DataFrame(table)
table.to_csv(TABLE, index=False)

if int(table["customers"].sum()) != len(customers):
    raise ValueError("Purchase groups do not cover all customers.")
if table.loc[0, "customers"] != 1620 or table.loc[1, "customers"] != 4234:
    raise ValueError("Purchase-group counts do not match the customer summary.")

values = [
    customers.loc[customers["purchase_group"].eq(group), "recency_days"]
    for group in order
]
fig, ax = plt.subplots(figsize=(8, 6), dpi=300)
box = ax.boxplot(values, tick_labels=order, patch_artist=True, widths=0.55, showfliers=False)
for patch, color in zip(box["boxes"], ["#d95f02", "#2b6cb0"]):
    patch.set_facecolor(color)
    patch.set_alpha(0.85)
for i, median in enumerate(table["median_recency_days"], start=1):
    ax.text(i, median + 12, f"Median: {median:.0f} days", ha="center", va="bottom", fontsize=10)
ax.set_xlabel("Observed purchase group")
ax.set_ylabel("Days since most recent qualifying purchase")
ax.set_title("Recency by observed purchase frequency")
ax.grid(axis="y", alpha=0.25)
ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig(CHART, dpi=300, bbox_inches="tight")
plt.close(fig)

print(table.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
print(f"Saved: {CHART}")
