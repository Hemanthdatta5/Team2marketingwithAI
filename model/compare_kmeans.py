"""Compare RFM-only K-Means specifications. Run: python model/compare_kmeans.py

Requires numpy, pandas, matplotlib, scikit-learn, and threadpoolctl.
"""

from itertools import combinations
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

matplotlib.use("Agg")
import matplotlib.pyplot as plt


root = Path(__file__).resolve().parents[1]
destination = root / "model" / "kmeans_comparison"
features = ["recency", "frequency", "monetary"]
customers = pd.read_csv(root / "features" / "kmeans_customer_segmentation.csv",
                        usecols=["CustomerID", *features], dtype={"CustomerID": "string"})
customers = customers.set_index("CustomerID").sort_index()
if (len(customers) != 2807 or not customers.index.is_unique or customers.index.hasnans
        or not np.isfinite(customers.to_numpy()).all()
        or not customers[features].gt(0).all().all()
        or customers["frequency"].sum() != 7970
        or round(customers["monetary"].sum(), 2) != 3546175.38):
    raise ValueError("Segmentation input does not match the complete positive RFM baseline.")

transformed = customers.assign(frequency=np.log1p(customers["frequency"]),
                               monetary=np.log(customers["monetary"]))
seeds = [42, 101, 211, 307, 401, 503, 601, 701, 809, 907]
initializations_per_seed = 20
comparison_rows = []
seed_rows = []
profiles = []

# One thread avoids oversubscribing numerical libraries on this small dataset.
with threadpool_limits(limits=1):
    for model, inputs in [("A", customers), ("B", transformed)]:
        values = StandardScaler().fit_transform(inputs[features])
        for k in range(2, 11):
            fits = [KMeans(n_clusters=k, init="k-means++", n_init=initializations_per_seed,
                           random_state=seed, max_iter=500, algorithm="lloyd").fit(values)
                    for seed in seeds]
            best = min(fits, key=lambda fit: fit.inertia_)
            stability = np.array([adjusted_rand_score(left.labels_, right.labels_)
                                  for left, right in combinations(fits, 2)])
            # Number clusters within each solution by increasing median spend.
            # Cluster numbers are local to each model and k.
            ordering = (customers.assign(label=best.labels_).groupby("label")["monetary"]
                        .median().sort_values(kind="stable").index)
            cluster_numbers = {label: number for number, label in enumerate(ordering, start=1)}
            labels = pd.Series(best.labels_, index=customers.index).map(cluster_numbers)
            profile = customers.assign(cluster=labels).groupby("cluster").agg(
                customers=("recency", "size"),
                recency_mean=("recency", "mean"), recency_median=("recency", "median"),
                frequency_mean=("frequency", "mean"), frequency_median=("frequency", "median"),
                monetary_mean=("monetary", "mean"), monetary_median=("monetary", "median"),
            )
            profile["customer_share"] = profile["customers"] / len(customers)
            profile.insert(0, "k", k)
            profile.insert(0, "model", model)
            profiles.append(profile.reset_index())
            sizes = profile["customers"]
            comparison_rows.append({
                "model": model, "k": k, "best_seed": best.random_state,
                "inertia": best.inertia_, "silhouette": silhouette_score(values, best.labels_),
                "davies_bouldin": davies_bouldin_score(values, best.labels_),
                "min_cluster_size": sizes.min(), "max_cluster_size": sizes.max(),
                "min_cluster_share": sizes.min() / len(customers),
                "cluster_sizes_in_profile_order": " / ".join(sizes.astype(str)),
                "mean_pairwise_ari": stability.mean(), "min_pairwise_ari": stability.min(),
                "sd_pairwise_ari": stability.std(),
            })
            for fit in fits:
                fit_sizes = np.bincount(fit.labels_, minlength=k)
                seed_rows.append({
                    "model": model, "k": k, "seed": fit.random_state,
                    "n_init": initializations_per_seed, "inertia": fit.inertia_,
                    "ari_to_best": adjusted_rand_score(best.labels_, fit.labels_),
                    "smallest_cluster": fit_sizes.min(),
                })

comparison = pd.DataFrame(comparison_rows)
profiles = pd.concat(profiles, ignore_index=True)
if (len(comparison) != 18
        or not profiles.groupby(["model", "k"])["customers"].sum().eq(len(customers)).all()
        or not profiles.groupby(["model", "k"]).size().eq(comparison.set_index(["model", "k"])
                                                        .index.get_level_values("k")).all()):
    raise ValueError("Comparison or cluster profiles do not cover all requested solutions.")

destination.mkdir(parents=True, exist_ok=True)
comparison.to_csv(destination / "model_comparison.csv", index=False)
profiles.to_csv(destination / "cluster_profiles.csv", index=False)
pd.DataFrame(seed_rows).to_csv(destination / "seed_stability.csv", index=False)

colors = {"A": "#225B85", "B": "#A45231"}
for metric, title, ylabel, filename in [
    ("inertia", "K-Means elbow curves", "Within-cluster sum of squares", "elbow.png"),
    ("silhouette", "K-Means silhouette scores", "Mean silhouette coefficient", "silhouette.png"),
]:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, layout="constrained")
    for ax, (model, group) in zip(axes, comparison.groupby("model")):
        ax.plot(group["k"], group[metric], marker="o", color=colors[model])
        ax.set(title=f"Model {model}", xlabel="Number of clusters", xticks=range(2, 11))
        ax.grid(axis="y", alpha=.25)
    axes[0].set_ylabel(ylabel)
    fig.suptitle(title)
    fig.savefig(destination / filename, dpi=170)
    plt.close(fig)

print(comparison.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
print(f"Saved 18 solutions and corresponding profiles to {destination}")
