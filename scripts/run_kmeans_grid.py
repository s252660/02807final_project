"""Run one configuration of the spherical k-means grid and save its labels and validation scores.

Commands (from the repository root):
    python scripts/run_kmeans_grid.py --task 7              task 7 of the grid (1-based, as LSB_JOBINDEX)
    python scripts/run_kmeans_grid.py --k 300 --seed 0 --weighting binary
    python scripts/run_kmeans_grid.py --list                print the grid

Grid: K_VALUES x WEIGHTINGS x N_SEEDS = 12 x 1 x 5 = 60 tasks, ordered by k (tasks 1-45: k <= 1000, 46-60: larger k,
which need more memory). Seed s means k-means seed SEED + s; the train/test split is final_project.ipynb's
(seed 2807), so every task is evaluated on the same held-out songs. Data: data/processed/filtered_100_10.npz.

Output in data/clustering/grid_lyrics/runs/ (or --out):
    {name}.json      k, weighting, seed, validation hit rate etc., Davies-Bouldin, largest cluster, inertia, time
    {name}.parquet   cluster label of every song (column `cluster`, row i = song i)
A task whose .json already exists is skipped, so a failed array can simply be resubmitted.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import clustering_lib as cl

K_VALUES = [50, 100, 150, 200, 300, 400, 500, 750, 1000, 1500, 2000, 3000]
WEIGHTINGS = ["binary"]          # IDF weighting gave the same hit rate on the full catalogue
N_SEEDS = 5


def grid():
    return [(w, k, s) for w in WEIGHTINGS for k in K_VALUES for s in range(N_SEEDS)]


def run_name(weighting, k, seed):
    return f"k{k}_{weighting}_s{seed}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", type=int, help="1-based task index into the grid")
    ap.add_argument("--k", type=int)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--weighting", choices=["binary", "idf"], default="binary")
    ap.add_argument("--n-val", type=int, default=10_000, help="validation users")
    ap.add_argument("--out", type=Path, default=cl.GRID / "runs")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    if args.list:
        for i, cfg in enumerate(grid(), 1):
            print(i, run_name(*cfg))
        return
    if args.task is not None:
        weighting, k, seed = grid()[args.task - 1]
    elif args.k is not None:
        weighting, k, seed = args.weighting, args.k, args.seed
    else:
        ap.error("give --task or --k")

    name = run_name(weighting, k, seed)
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / f"{name}.json").exists():
        print(f"{name}: already done, skipping")
        return

    t0 = time.time()
    user, song, n_users, n_songs, _ = cl.load_interactions()
    test = cl.holdout_split(user)
    train = ~test
    X = cl.song_user_matrix(user[train], song[train], n_users, n_songs, weighting)
    ev = cl.eval_data(user, song, test, n_users, n_songs, n_val=args.n_val)
    print(f"{name}: data ready in {time.time() - t0:.0f}s, X {X.shape}, {X.nnz:,} non-zeros", flush=True)

    t1 = time.time()
    labels, C, inertia, n_iter = cl.kmeans(X, k, seed=cl.SEED + seed, spherical=True)
    fit_seconds = time.time() - t1
    val = cl.evaluate(labels, k, ev, ev.val_users)
    sizes = np.bincount(labels, minlength=k)
    result = {"name": name, "k": k, "weighting": weighting, "seed": seed,
              **{f"val_{m}": v for m, v in val.items()},
              "n_val": len(ev.val_users),
              "davies_bouldin": float(cl.davies_bouldin(X, labels, C)),
              "inertia": float(inertia), "iterations": int(n_iter),
              "largest_cluster": float(sizes.max() / n_songs), "empty_clusters": int((sizes == 0).sum()),
              "fit_seconds": fit_seconds, "total_seconds": time.time() - t0}

    pd.DataFrame({"cluster": labels.astype(np.int32)}).to_parquet(args.out / f"{name}.parquet", index=False)
    (args.out / f"{name}.json").write_text(json.dumps(result, indent=1))   # written last: marks the task done
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
