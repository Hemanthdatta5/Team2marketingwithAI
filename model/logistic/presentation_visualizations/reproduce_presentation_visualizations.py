"""Export six presentation figures from saved results, without fitting models.

Use --output-dir with a new directory to preserve the approved graphics.
"""
from pathlib import Path
import argparse
import os
import tempfile
from datetime import date

# Keep rendering caches outside the project.
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "logistic_mpl_cache"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
FINAL = ROOT / "model/logistic/final_model"
INTERACTION = ROOT / "model/logistic/interaction/results"
YELLOW, GRAY = "#FFBF00", "#D9D9D9"


def read_csv(path):
    return pd.read_csv(path, float_precision="round_trip")


def probability_figure(interaction=False):
    """Use saved probabilities and CIs, including the exact saved controls."""
    folder = (INTERACTION if interaction else FINAL) / "predicted_probabilities"
    data = read_csv(folder / "predicted_probabilities.csv")
    controls = read_csv(folder / "fixed_controls.csv")
    pd.testing.assert_frame_equal(controls, read_csv(FINAL / "predicted_probabilities/fixed_controls.csv"))
    data = data[data.recency.isin([30, 60, 90]) & data.frequency.isin([1, 3])]
    assert len(data) == 6
    for row in controls.itertuples():
        assert (data[row.variable] == row.median).all()
    fig, ax = plt.subplots(figsize=(6, 4), dpi=300)
    fig.subplots_adjust(left=.14, right=.95, top=.89, bottom=.28)
    for frequency, color, marker, label in [(1, "black", "o", "1 historical order"),
                                            (3, YELLOW, "s", "3 historical orders")]:
        q = data[data.frequency == frequency].sort_values("recency")
        y = q.probability.to_numpy()
        ax.errorbar(q.recency, y,
                    yerr=np.vstack([y-q.ci_lower, q.ci_upper-y]),
                    label=label, color=color, ecolor="black", marker=marker,
                    markeredgecolor="black", markeredgewidth=1, markersize=6,
                    linewidth=2, elinewidth=1.2, capsize=4)
        for row in q.itertuples():
            ax.annotate(f"{row.probability:.2%}",
                        (row.recency, row.ci_lower if frequency == 1 else row.ci_upper),
                        xytext=(0, -8 if frequency == 1 else 8), textcoords="offset points",
                        ha="center", va="top" if frequency == 1 else "bottom",
                        fontweight="bold", fontsize=10.5)
    ax.set(xlim=(24, 96), ylim=(0, 1), xticks=[30, 60, 90],
           xlabel="Days since the last purchase", ylabel="Predicted repeat purchase probability")
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.025), ncol=2,
              frameon=False, columnspacing=1.2, handlelength=2)
    medians = controls.set_index("variable")["median"]
    fig.text(.14, .105, f"Fixed medians: AOV {medians.average_order_value:.2f}; variety {medians.product_variety:g}; observed tenure {medians.customer_tenure:g} days.", fontsize=8.3)
    if interaction:
        notes = ["Pointwise 95% CIs. AOV rounded here; exact saved controls used.",
                 "Estimated 90-day repeat purchase probabilities, not observed rates."]
    else:
        notes = ["Pointwise 95% CIs. AOV label rounded; exact saved controls used.",
                 "Model-estimated conditional probabilities, not observed repeat rates."]
    for y, note in zip([.060, .016], notes):
        fig.text(.14, y, note, fontsize=8.3)
    return fig


def discrete_changes_figure():
    """Full-sample finite changes, preserving the agreed predictor order."""
    data = read_csv(FINAL / "marginal_effects/average_discrete_changes.csv")
    names = ["Recency +30 days", "Frequency +1 invoice", "AOV doubling",
             "Variety doubling", "Observed tenure +30 days"]
    q = data[data["sample"] == "Full sample"].set_index("contrast").loc[names]
    assert (q.n == 2807).all()
    labels = ["Recency\n+30 days", "Purchase frequency\n+1 order",
              "Average order value\nDoubling", "Product variety\nDoubling",
              "Observed tenure\n+30 days"]
    fig, ax = plt.subplots(figsize=(6, 4), dpi=300)
    fig.subplots_adjust(left=.35, right=.96, bottom=.27, top=.95)
    y = np.arange(5)
    ax.barh(y, q.estimate_pp, height=.48, color=[YELLOW, YELLOW, GRAY, YELLOW, YELLOW])
    ax.errorbar(q.estimate_pp, y,
                xerr=np.vstack([q.estimate_pp-q.ci_lower_pp, q.ci_upper_pp-q.estimate_pp]),
                fmt="none", ecolor="black", capsize=4, elinewidth=1.2)
    for i, row in enumerate(q.itertuples()):
        negative = row.estimate_pp < 0
        ax.text(row.ci_lower_pp-.3 if negative else row.ci_upper_pp+.3, i,
                f"{row.estimate_pp:+.2f} pp", ha="right" if negative else "left",
                va="center", fontweight="bold")
    ax.axvline(0, color="black", linewidth=.8)
    ax.set(yticks=y, yticklabels=labels, xlim=(-7, 13), xticks=[-5, 0, 5, 10],
           xlabel="Average probability change (percentage points)")
    ax.invert_yaxis()
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=8)
    for y, note in zip([.115, .070, .025], [
        "Error bars: 95% CIs · Full sample: 2,807 customers.",
        "Gray bar: average order value is uncertain (CI includes zero).",
        "Finite conditional changes, not causal effects. Support limitations apply."]):
        fig.text(.045, y, note, fontsize=9)
    return fig


def timeline_figure():
    """Fixed study dates from the agreed design; no analytical time windows change."""
    start, prediction, end = date(2011, 3, 1), date(2011, 9, 1), date(2011, 11, 29)
    observed_days = (prediction-start).days
    outcome_days = (end-prediction).days + 1
    assert observed_days == 184 and outcome_days == 90
    split = .018 + .964*observed_days/(observed_days+outcome_days)
    fig = plt.figure(figsize=(12, 3), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set(xlim=(0, 1), ylim=(0, 1)); ax.axis("off")
    ax.add_patch(Rectangle((.018, .467), split-.018, .163, color=YELLOW, linewidth=0))
    ax.add_patch(Rectangle((split, .467), .982-split, .163, color=GRAY, linewidth=0))
    ax.plot([split, split], [.44, .726], color="black", linewidth=1.5)
    ax.plot(split, .726, "o", color="black", markersize=3)
    ax.text(split, .91, "PREDICTION DATE", ha="center", va="center", fontsize=12, weight="bold")
    ax.text(split, .81, "September 1, 2011", ha="center", va="center", fontsize=17, weight="bold")
    for center, title, dates, description, size in [
        ((.018+split)/2, "OBSERVATION  ·  6 MONTHS", "March 1 – August 31, 2011", "Measure historical purchasing behavior", 17),
        ((split+.982)/2, "OUTCOME  ·  90 DAYS", "September 1 – November 29, 2011", "Identify repeat purchases", 13)]:
        ax.text(center, .55, title, ha="center", va="center", fontsize=size, weight="bold")
        ax.text(center, .36, dates, ha="center", va="center", fontsize=size)
        ax.text(center, .18, description, ha="center", va="center", fontsize=14)
    return fig


def distribution_figure():
    """Read eligible customers and outcomes instead of hardcoding chart counts."""
    data = read_csv(ROOT / "logistic_customer_outcomes.csv")
    assert data.CustomerID.is_unique and data.repeat_purchase.isin([0, 1]).all()
    counts = data.repeat_purchase.value_counts()
    total, repeat, nonrepeat = len(data), int(counts[1]), int(counts[0])
    assert (total, repeat, nonrepeat) == (2807, 1693, 1114)
    fig = plt.figure(figsize=(6, 3), dpi=300)
    ax = fig.add_axes([.03, .18, .415, .75])
    ax.pie([repeat, nonrepeat], colors=[YELLOW, GRAY], startangle=90, counterclock=False,
           wedgeprops={"width": .285, "linewidth": 0}, radius=1)
    ax.set(aspect="equal", xlim=(-1.05, 1.05), ylim=(-1.05, 1.05))
    ax.text(0, .12, f"{total:,}", ha="center", va="center", fontsize=25, weight="bold")
    ax.text(0, -.20, "eligible customers", ha="center", va="center", fontsize=10.5)
    for top, name, count, color in [(.76, "Repeat purchase", repeat, YELLOW),
                                   (.405, "No repeat purchase", nonrepeat, GRAY)]:
        fig.add_artist(Rectangle((.47, top-.025), .02, .04, transform=fig.transFigure, color=color, linewidth=0))
        fig.text(.51, top, name, fontsize=14, weight="bold", va="center")
        fig.text(.51, top-.105, f"{count:,} customers", fontsize=13, va="center")
        fig.text(.51, top-.205, f"{count/total:.2%}", fontsize=16, weight="bold", va="center")
    fig.text(.5, .04, "No repeat purchase = no observed qualifying purchase\nwithin the 90-day outcome period.", ha="center", fontsize=9.5)
    return fig

def supplementary_figure():
    """Render the five-panel chart from the saved supplementary table."""
    probs = read_csv(FINAL / 'predicted_probabilities/supplementary_all_predictors/predicted_probabilities.csv')
    sets = {k: q.selected_value.tolist() for k, q in probs.groupby('varied_predictor', sort=False)}
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.labelsize': 10, 'axes.titlesize': 12, 'svg.fonttype': 'none', 'text.color': 'black', 'axes.labelcolor': 'black', 'axes.edgecolor': 'black', 'xtick.color': 'black', 'ytick.color': 'black'})
    fig = plt.figure(figsize=(12, 5.5), dpi=300)
    gs = fig.add_gridspec(2, 6, left=0.06, right=0.98, top=0.94, bottom=0.27, wspace=1.25, hspace=0.7)
    positions = [(0, slice(0, 2)), (0, slice(2, 4)), (0, slice(4, 6)), (1, slice(1, 3)), (1, slice(3, 5))]
    titles = ['Recency', 'Purchase frequency', 'Average order value', 'Product variety', 'Observed customer tenure']
    xlabels = ['Days since last purchase', 'Qualifying invoices', 'Average order value (£)', 'Distinct products purchased', 'Days of observed history']
    axes = []
    for i, (term, vals) in enumerate(sets.items()):
        ax = fig.add_subplot(gs[positions[i]])
        axes.append(ax)
        q = probs[probs.varied_predictor == term]
        x = q.selected_value.to_numpy()
        y = q.predicted_probability.to_numpy()
        uncertain = term == 'average_order_value'
        ax.errorbar(x, y, yerr=np.vstack([y - q.ci_lower.to_numpy(), q.ci_upper.to_numpy() - y]), color='#777777' if uncertain else '#FFBF00', ecolor='black', marker='o', markeredgecolor='black', markersize=5, linewidth=2, elinewidth=1, capsize=3, linestyle='--' if uncertain else '-')
        for xx, yy, upper in zip(x, y, q.ci_upper):
            ax.annotate(f'{yy:.1%}', (xx, upper), xytext=(0, 5), textcoords='offset points', ha='center', va='bottom', fontsize=10)
        ax.set_title(titles[i], pad=9)
        ax.set_xlabel(xlabels[i], labelpad=4)
        ax.set_ylim(0, 1)
        ax.set_yticks([0, 0.5, 1])
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_xticks(x)
        ax.set_xticklabels(['200', '286.8', '400'] if uncertain else [str(int(t)) for t in x])
        ax.margins(x=0.17)
        ax.spines[['top', 'right']].set_visible(False)
        ax.spines[['left', 'bottom']].set_linewidth(0.6)
        ax.tick_params(length=3)
        ax.patch.set_alpha(0)
        if uncertain:
            ax.text(0.5, 0.13, 'Statistically uncertain', transform=ax.transAxes, ha='center', fontsize=9, color='black')
    fig.text(0.013, 0.58, 'Predicted repeat purchase probability', rotation=90, va='center', fontsize=10)
    fig.text(0.06, 0.105, 'Other predictors held at: recency 60 days; frequency 2 invoices; average order value £286.7967;\nproduct variety 26 products; observed tenure 463 days. Exact saved AOV median used in calculations.', fontsize=9, linespacing=1.4)
    fig.text(0.06, 0.035, 'Bars: pointwise 95% confidence intervals. Gray dashed line: uncertain AOV association. Local support is modest or sparse.', fontsize=9)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="New directory for regenerated PNG and SVG files")
    args = parser.parse_args()
    out = args.output_dir.resolve()
    if out.exists():
        parser.error("Output directory already exists; choose a new directory.")
    out.mkdir(parents=True)
    figures = {
        "analytical_timeline": timeline_figure,
        "repeat_purchase_distribution": distribution_figure,
        "original_predicted_probabilities": probability_figure,
        "original_average_discrete_changes": discrete_changes_figure,
        "interaction_predicted_probabilities": lambda: probability_figure(interaction=True),
        "original_supplementary_all_predictors": supplementary_figure,
    }
    for name, build in figures.items():
        plt.rcdefaults()
        plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                             "text.color": "black", "axes.labelcolor": "black",
                             "svg.fonttype": "none"})
        fig = build()
        for extension in ["png", "svg"]:
            fig.savefig(out / f"{name}.{extension}", dpi=300, transparent=True)
        plt.close(fig)
    print(f"Saved six PNG/SVG pairs to {out}")


if __name__ == "__main__":
    main()
