"""Run the Model B cleaning and subsampling sensitivities.

Run from the repository root: python model/kmeans_robustness.py
Requires numpy, pandas, scipy, scikit-learn, and threadpoolctl.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


root = Path(__file__).resolve().parents[1]
output = root / "model" / "kmeans_robustness"
features = ["recency", "frequency", "monetary"]
reference = pd.Timestamp("2011-09-01")
fit_seeds = [42, 101, 211, 307, 401, 503, 601, 701, 809, 907]
sample_seeds = range(1000, 1030)


def build_rfm(lines):
    """Apply the original positive-invoice and single-known-owner rules."""
    owners = lines.groupby("InvoiceNo")["CustomerID"].agg(["nunique", "count", "size"])
    if (owners["nunique"].gt(1) | (owners["count"].gt(0)
                                & owners["count"].lt(owners["size"]))).any():
        raise ValueError("An observation invoice has ambiguous customer ownership.")
    orders = lines.loc[lines["CustomerID"].notna()].groupby("InvoiceNo").agg(
        owner=("CustomerID", "first"), date=("InvoiceDate", "min"),
        value=("LineAmount", "sum"),
    )
    customers = orders.loc[orders["value"].gt(0)].groupby("owner").agg(
        recency=("date", "max"), frequency=("value", "size"), monetary=("value", "sum"),
    )
    customers.index.name = "CustomerID"
    customers["recency"] = (reference - customers["recency"].dt.normalize()).dt.days
    return customers


def fit_kmeans(values, k, seed):
    return KMeans(n_clusters=k, init="k-means++", n_init=20, random_state=seed,
                  max_iter=500, algorithm="lloyd").fit(values)


def match_clusters(baseline, fitted):
    """Match numeric labels by maximum shared-customer overlap."""
    shared = baseline.index.intersection(fitted.index)
    overlap = pd.crosstab(baseline.loc[shared], fitted.loc[shared])
    rows, columns = linear_sum_assignment(overlap.to_numpy(), maximize=True)
    return fitted.map(dict(zip(overlap.columns[columns], overlap.index[rows])))


columns = ["InvoiceNo", "InvoiceDate", "CustomerID", "StockCode", "Description_original",
           "Quantity", "UnitPrice", "Country", "LineAmount", "purchase_eligible",
           "purchase_exclusion_reason"]
master = pd.read_csv(root / "cleaned_outputs" / "online_retail_extended.csv",
                     usecols=columns, dtype={"InvoiceNo": "string", "CustomerID": "string",
                                             "StockCode": "string"},
                     keep_default_na=False, na_values=[""], parse_dates=["InvoiceDate"])
start = pd.Timestamp("2011-03-01")
in_window = master["InvoiceDate"].between(start, reference, inclusive="left")
if master.loc[master["InvoiceNo"].isin(master.loc[in_window, "InvoiceNo"]), "InvoiceDate"].pipe(
        lambda dates: ~dates.between(start, reference, inclusive="left")).any():
    raise ValueError("An invoice spans an observation window boundary.")
obs = master.loc[in_window]
base_lines = obs.loc[obs["purchase_eligible"]]
clear_products = (
    "COFFEE|TOFFEE|BIRDFEEDER|BIRD FEEDER|LATTICE CHARGER|CARRIAGE LANTERN|"
    "CARRIAGE CLOCK|MUG *, DOTCOMGIFTSHOP|DOTCOMGIFTSHOP TEA TOWEL|"
    "TRAVEL CARD WALLET DOTCOMGIFTSHOP"
)
restored_lines = obs.loc[
    obs["purchase_exclusion_reason"].eq("possible_non_merchandise")
    & obs["Description_original"].str.contains(clear_products, case=False, na=False)
]
restored = pd.concat([base_lines, restored_lines])
duplicate_key = ["InvoiceNo", "StockCode", "Description_original", "Quantity",
                 "InvoiceDate", "UnitPrice", "CustomerID", "Country"]
combined = restored.drop_duplicates(duplicate_key).loc[lambda d: d["UnitPrice"].ne(0)]
scenarios = {
    "baseline": base_lines,
    "restore_merchandise": restored,
    "remove_duplicates": base_lines.drop_duplicates(duplicate_key),
    "remove_zero_price": base_lines.loc[base_lines["UnitPrice"].ne(0)],
    "omit_wicker_invoice": base_lines.loc[base_lines["InvoiceNo"].ne("556444")],
    "restore_deduplicate_remove_zero": combined,
    "combined_omit_wicker_invoice": combined.loc[combined["InvoiceNo"].ne("556444")],
}
baseline_rfm = pd.read_csv(root / "features" / "kmeans_customer_segmentation.csv",
                           usecols=["CustomerID", *features], dtype={"CustomerID": "string"}
                           ).set_index("CustomerID").sort_index()
pd.testing.assert_frame_equal(build_rfm(base_lines), baseline_rfm, check_dtype=False,
                              rtol=1e-12, atol=1e-10)
if len(restored_lines) != 1707:
    raise ValueError("Merchandise restoration does not match the prior sensitivity.")
expected = [(2807, 7970, 3546175.38), (2809, 7973, 3583803.36),
            (2807, 7970, 3539186.39), (2807, 7970, 3546175.38),
            (2807, 7969, 3507205.38), (2809, 7973, 3576730.31),
            (2809, 7972, 3537760.31)]

baseline_labels = {}
comparisons, profiles, transitions, subsamples = [], [], [], []
with threadpool_limits(limits=1):
    for (scenario, lines), totals in zip(scenarios.items(), expected):
        rfm = build_rfm(lines)
        actual = (len(rfm), rfm["frequency"].sum(), round(rfm["monetary"].sum(), 2))
        if actual != totals:
            raise ValueError(f"{scenario} does not match the prior audit: {actual}")
        transformed = rfm.assign(frequency=np.log1p(rfm["frequency"]),
                                 monetary=np.log(rfm["monetary"])).to_numpy()
        values = StandardScaler().fit_transform(transformed)
        for k in [3, 4]:
            fits = [fit_kmeans(values, k, seed) for seed in fit_seeds]
            best = min(fits, key=lambda fit: fit.inertia_)
            labels = pd.Series(best.labels_, index=rfm.index, name="cluster")
            if scenario == "baseline":
                order = rfm.groupby(labels)["monetary"].median().sort_values(kind="stable").index
                labels = labels.map(dict(zip(order, range(1, k + 1))))
                baseline_labels[k] = labels
            else:
                labels = match_clusters(baseline_labels[k], labels)

            baseline = baseline_labels[k]
            shared = baseline.index.intersection(labels.index)
            changed = baseline.loc[shared].ne(labels.loc[shared])
            comparisons.append({
                "scenario": scenario, "k": k, "customers": actual[0],
                "observation_invoices": actual[1], "observation_spend": actual[2],
                "shared_customers": len(shared), "added_customers": len(labels) - len(shared),
                "lost_customers": len(baseline) - len(shared),
                "best_seed": best.random_state,
                "ari_vs_baseline": adjusted_rand_score(baseline.loc[shared], labels.loc[shared]),
                "changed_shared_customers": changed.sum(),
                "changed_shared_share": changed.mean(),
            })
            moves = pd.crosstab(baseline.loc[shared].rename("baseline_cluster"),
                                labels.loc[shared].rename("matched_cluster"))
            transitions.append(moves.stack().rename("shared_customers").reset_index()
                               .assign(scenario=scenario, k=k))
            profile = rfm.groupby(labels).agg(
                customers=("recency", "size"),
                recency_mean=("recency", "mean"), recency_median=("recency", "median"),
                frequency_mean=("frequency", "mean"), frequency_median=("frequency", "median"),
                monetary_mean=("monetary", "mean"), monetary_median=("monetary", "median"),
                spend=("monetary", "sum"),
            )
            profile["customer_share"] = profile["customers"] / len(rfm)
            profile["spend_share"] = profile["spend"] / rfm["monetary"].sum()
            profiles.append(profile.reset_index().assign(scenario=scenario, k=k))

            for seed in sample_seeds:
                rng = np.random.default_rng(seed)
                selected = np.sort(rng.choice(len(rfm), round(.8 * len(rfm)), replace=False))
                held_out = np.ones(len(rfm), dtype=bool)
                held_out[selected] = False
                scaler = StandardScaler().fit(transformed[selected])
                sample_fit = fit_kmeans(scaler.transform(transformed[selected]), k, seed)
                predicted = sample_fit.predict(scaler.transform(transformed))
                subsamples.append({
                    "scenario": scenario, "k": k, "seed": seed,
                    "training_customers": len(selected), "held_out_customers": held_out.sum(),
                    "ari_all": adjusted_rand_score(labels, predicted),
                    "ari_held_out": adjusted_rand_score(labels.iloc[held_out], predicted[held_out]),
                })

comparison = pd.DataFrame(comparisons)
profile_table = pd.concat(profiles, ignore_index=True)
trials = pd.DataFrame(subsamples)
summary = trials.groupby(["scenario", "k"]).agg(
    trials=("seed", "size"),
    mean_ari_all=("ari_all", "mean"), median_ari_all=("ari_all", "median"),
    min_ari_all=("ari_all", "min"),
    mean_ari_held_out=("ari_held_out", "mean"), median_ari_held_out=("ari_held_out", "median"),
    min_ari_held_out=("ari_held_out", "min"),
).reset_index()
if len(comparison) != 14 or len(trials) != 420:
    raise ValueError("A requested scenario, k, or subsample trial is missing.")
output.mkdir(parents=True, exist_ok=True)
comparison.to_csv(output / "cleaning_comparison.csv", index=False)
profile_table.to_csv(output / "matched_cluster_profiles.csv", index=False)
pd.concat(transitions, ignore_index=True).to_csv(output / "assignment_transitions.csv", index=False)
trials.to_csv(output / "subsample_trials.csv", index=False)
summary.to_csv(output / "subsample_summary.csv", index=False)
print(comparison.round(4).to_string(index=False))
print(summary.round(4).to_string(index=False))
