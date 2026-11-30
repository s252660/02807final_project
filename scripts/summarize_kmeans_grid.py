"""Summarise the k-means grid, choose k, and evaluate the chosen clustering against controls.

Command (from the repository root, after scripts/run_kmeans_grid.py has run):
    python scripts/summarize_kmeans_grid.py

Steps
1. Collect data/clustering/grid/runs/*.json: mean and standard deviation of the validation hit rate over seeds,
   for every (weighting, k), plus Davies-Bouldin, largest cluster, run time.
2. Stability: mean adjusted Rand index between the seeds of each (weighting, k).
3. Choice ("one standard error" rule): take the configuration with the best mean validation hit rate; choose the
   smallest k with the same weighting whose mean is within one standard error of it. The standard error
   combines the spread over seeds and the sampling noise of the validation users:
   se = sqrt(std_seeds^2 / n_seeds + p (1 - p) / n_val). Of its seeds, the run with the lowest squared error is kept.
4. Final evaluation on the 10,000 evaluation users (never used for choosing), same recommender for all:
   most popular | chosen k-means | random clusters with the same sizes | tagtraum genre as clusters.

Output in data/clustering/grid/summary/ (small; copy this folder back from the HPC):
    grid_summary.csv       one row per (weighting, k)
    final_eval.csv         hit rate / precision / recall @10 and coverage per method
    choice.json            the chosen configuration and why
    kmeans_selected.parquet  song, cluster of the chosen run (load in notebooks/clustering.ipynb)
    grid.png               validation hit rate (mean +- sd) and stability against k
"""

import argparse
import itertools
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import clustering_lib as cl

COLORS = {"binary": "#2a78d6", "idf": "#eb6834"}


def load_runs(runs_dir):
    rows = [json.loads(p.read_text()) for p in sorted(runs_dir.glob("*.json"))]
    if not rows:
        sys.exit(f"no finished runs in {runs_dir}")
    return pd.DataFrame(rows)


def stability(runs_dir, names):
    """Mean adjusted Rand index between the label vectors of `names` (nan if fewer than 2)."""
    labels = [pd.read_parquet(runs_dir / f"{n}.parquet")["cluster"].to_numpy() for n in names]
    pairs = [adjusted_rand_score(a, b) for a, b in itertools.combinations(labels, 2)]
    return float(np.mean(pairs)) if pairs else float("nan")


def summarise(runs, runs_dir):
    g = runs.groupby(["weighting", "k"])
    summary = g.agg(n_seeds=("seed", "size"), val_hit_rate=("val_hit_rate", "mean"),
                    val_hit_rate_std=("val_hit_rate", "std"), val_precision=("val_precision", "mean"),
                    val_recall=("val_recall", "mean"), val_coverage=("val_coverage", "mean"),
                    davies_bouldin=("davies_bouldin", "mean"), largest_cluster=("largest_cluster", "mean"),
                    fit_minutes=("fit_seconds", lambda s: s.mean() / 60), n_val=("n_val", "first")).reset_index()
    summary["val_hit_rate_std"] = summary["val_hit_rate_std"].fillna(0.0)
    p = summary["val_hit_rate"]
    summary["se"] = np.sqrt(summary["val_hit_rate_std"] ** 2 / summary["n_seeds"] + p * (1 - p) / summary["n_val"])
    summary["stability_ari"] = [stability(runs_dir, runs.loc[(runs.weighting == w) & (runs.k == k), "name"])
                                for w, k in zip(summary.weighting, summary.k)]
    return summary


def choose(summary, runs):
    best = summary.loc[summary["val_hit_rate"].idxmax()]
    same_w = summary[summary.weighting == best.weighting]
    ok = same_w[same_w["val_hit_rate"] >= best["val_hit_rate"] - best["se"]]
    chosen = ok.loc[ok["k"].idxmin()]
    cand = runs[(runs.weighting == chosen.weighting) & (runs.k == chosen.k)]
    run = cand.loc[cand["inertia"].idxmin()]
    return {"weighting": chosen.weighting, "k": int(chosen.k), "seed": int(run.seed), "run": run["name"],
            "val_hit_rate": float(chosen.val_hit_rate), "val_hit_rate_std": float(chosen.val_hit_rate_std),
            "best_k": int(best.k), "best_val_hit_rate": float(best.val_hit_rate), "best_se": float(best.se),
            "rule": "smallest k within one standard error of the best mean validation hit rate"}


def plot(summary, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for w, part in summary.groupby("weighting"):
        part = part.sort_values("k")
        axes[0].errorbar(part.k, part.val_hit_rate, yerr=part.val_hit_rate_std, marker="o", capsize=3,
                         color=COLORS.get(w), label=w)
        axes[1].plot(part.k, part.stability_ari, marker="o", color=COLORS.get(w), label=w)
    axes[0].set(title="Validation hit rate@10 (mean ± sd over seeds)", xlabel="k")
    axes[1].set(title="Stability: ARI between seeds", xlabel="k", ylim=(0, 1))
    ks = sorted(summary.k.unique())
    for ax in axes:
        ax.set_xscale("log")
        ax.minorticks_off()
        ax.set_xticks(ks, [str(k) for k in ks])
        ax.set_xlim(ks[0] * 0.85, ks[-1] * 1.15)
        ax.grid(alpha=0.3)
        ax.legend(title="weighting")
    fig.savefig(path, dpi=150)


def final_eval(choice, runs_dir, n_eval):
    user, song, n_users, n_songs, _ = cl.load_interactions()
    test = cl.holdout_split(user)
    ev = cl.eval_data(user, song, test, n_users, n_songs)
    users = ev.eval_users[:n_eval]

    chosen = pd.read_parquet(runs_dir / f"{choice['run']}.parquet")["cluster"].to_numpy()
    shuffled = np.random.default_rng(cl.SEED).permutation(chosen)          # same sizes, random membership
    genre = pd.read_parquet(cl.DATA / "song_meta.parquet")["genre"]
    genre_groups = pd.factorize(genre.fillna("unknown"))[0]
    methods = {
        "most popular": (np.zeros(n_songs, dtype=np.int64), 1),
        f"k-means ({choice['weighting']}, k={choice['k']})": (chosen, choice["k"]),
        f"random clusters (same sizes, k={choice['k']})": (shuffled, choice["k"]),
        "genre as clusters (tagtraum)": (genre_groups, genre_groups.max() + 1),
    }
    rows = {}
    for name, (groups, n_groups) in methods.items():
        rows[name] = cl.evaluate(groups, n_groups, ev, users)
        print(f"{name:45s} {rows[name]}", flush=True)
    return pd.DataFrame(rows).T.assign(users=len(users)), chosen


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, default=cl.DATA / "clustering" / "grid" / "runs")
    ap.add_argument("--out", type=Path, default=cl.DATA / "clustering" / "grid" / "summary")
    ap.add_argument("--n-eval", type=int, default=cl.N_EVAL_USERS, help="evaluation users (fewer: faster test)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    runs = load_runs(args.runs)
    print(f"{len(runs)} finished runs")
    summary = summarise(runs, args.runs)
    summary.to_csv(args.out / "grid_summary.csv", index=False)
    print(summary.round(4).to_string(index=False))
    plot(summary, args.out / "grid.png")

    choice = choose(summary, runs)
    (args.out / "choice.json").write_text(json.dumps(choice, indent=1))
    print("chosen:", json.dumps(choice, indent=1))

    final, chosen = final_eval(choice, args.runs, args.n_eval)
    final.to_csv(args.out / "final_eval.csv")
    pd.DataFrame({"song": np.arange(len(chosen)), "cluster": chosen}).to_parquet(
        args.out / "kmeans_selected.parquet", index=False)
    print(final.round(4).to_string())


if __name__ == "__main__":
    main()
