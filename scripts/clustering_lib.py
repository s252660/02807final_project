"""Shared code for the clustering recommender (notebooks/clustering.ipynb and the HPC grid).

Everything here works on the project's dataset, data/processed/filtered_100_10.npz (songs with lyrics,
>= 100 listeners, users with >= 10 songs; built by part 1 of final_project.ipynb), where songs and users are
numbered 0..n-1. Songs are rows of a sparse song x user matrix with unit-length rows, so Euclidean distance between rows
follows cosine distance.

Contents
    load_interactions, holdout_split     data and the 80/20 hold-out of each user's songs
    song_user_matrix                     sparse song x user matrix (binary or IDF-weighted), unit-length rows
    kmeans, centroids, davies_bouldin    own k-means (standard or spherical) and the Davies-Bouldin index
    EvalData, evaluate                   hit rate / precision / recall @N and coverage on held-out songs
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from sklearn.preprocessing import normalize

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
PROCESSED = DATA / "processed"                # built by final_project.ipynb, part 1
DATASET = PROCESSED / "filtered_100_10.npz"
SONG_META = PROCESSED / "song_meta.parquet"
GRID = DATA / "clustering" / "grid_lyrics"    # runs/ and summary/ of the HPC grid on this dataset
SEED = 2807            # split seed and base seed; must match final_project.ipynb
TEST_FRAC = 0.2        # share of each user's songs that is held out
N_EVAL_USERS = 10_000  # users for the final numbers (same draw as final_project.ipynb)


# 1. Data and split

def load_interactions(path=DATASET):
    """Return (user, song, n_users, n_songs, npz) from the filtered dataset."""
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} is missing: build it with part 1 of final_project.ipynb")
    d = np.load(path)
    user, song = d["user"], d["song"]
    return user, song, int(user.max()) + 1, int(song.max()) + 1, d


def holdout_split(user, frac=TEST_FRAC, seed=SEED):
    """Boolean mask marking `frac` of each user's rows (at least one) as test."""
    n_users = int(user.max()) + 1
    rng = np.random.default_rng(seed)
    order = np.lexsort((rng.random(len(user)), user))            # rows grouped by user, shuffled within user
    counts = np.bincount(user, minlength=n_users)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    pos = np.empty(len(user), dtype=np.int64)
    pos[order] = np.arange(len(user)) - np.repeat(starts, counts)  # position of each row within its user
    n_test = np.maximum(1, np.round(frac * counts)).astype(np.int64)
    return pos < n_test[user]


def song_user_matrix(user, song, n_users, n_songs, weighting="binary"):
    """Sparse song x user matrix from training rows, rows scaled to length 1.

    binary: 1 if the user played the song.
    idf:    1 * log(n_songs / songs played by the user), so users who play everything count less (TF.IDF, Week 1).
    """
    X = sp.csr_matrix((np.ones(len(user), dtype=np.float32), (song, user)), shape=(n_songs, n_users))
    if weighting == "idf":
        songs_per_user = np.bincount(user, minlength=n_users)
        idf = np.log(n_songs / np.maximum(songs_per_user, 1)).astype(np.float32)
        X = X @ sp.diags(idf)
    elif weighting != "binary":
        raise ValueError(f"unknown weighting {weighting!r}")
    return normalize(sp.csr_matrix(X, dtype=np.float32))


# 2. k-means (Week 6), written for a sparse matrix with unit-length rows

def sq_dists(X, C):
    """Squared Euclidean distances from every (unit-length) row of X to every row of C."""
    return np.maximum(1.0 + (C ** 2).sum(axis=1) - 2.0 * (X @ C.T), 0.0)


def init_kmeanspp(X, k, rng):
    """k-means++: next centroid drawn with probability proportional to its squared distance."""
    n = X.shape[0]
    C = np.empty((k, X.shape[1]), dtype=np.float32)
    C[0] = X[rng.integers(n)].toarray()
    d2 = sq_dists(X, C[:1]).ravel()
    for j in range(1, k):
        C[j] = X[rng.choice(n, p=d2 / d2.sum())].toarray()
        d2 = np.minimum(d2, sq_dists(X, C[j:j + 1]).ravel())
    return C


def centroids(X, labels, k, spherical=True):
    """Mean of the rows of X in each cluster; rescaled to length 1 for spherical k-means."""
    A = sp.csr_matrix((np.ones(len(labels), dtype=np.float32), (labels, np.arange(len(labels)))),
                      shape=(k, len(labels)))
    C = ((A @ X).toarray() / np.maximum(np.bincount(labels, minlength=k), 1)[:, None]).astype(np.float32)
    return normalize(C) if spherical else C


def kmeans(X, k, seed=0, max_iter=100, tol=1e-4, spherical=True):
    """Lloyd's k-means. Returns labels, centroids, squared error (inertia) and the number of iterations."""
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    C = init_kmeanspp(X, k, rng)
    prev = np.inf
    for it in range(1, max_iter + 1):
        D = sq_dists(X, C)
        labels = D.argmin(axis=1)
        dist = D[np.arange(n), labels]
        inertia = dist.sum()
        counts = np.bincount(labels, minlength=k)
        C = centroids(X, labels, k, spherical)       # new centroids = means (unit length if spherical)
        for j in np.flatnonzero(counts == 0):        # empty cluster: restart it at the worst-fitting song
            far = dist.argmax()
            C[j], dist[far] = X[far].toarray(), 0
        if prev - inertia < tol * prev:
            break
        prev = inertia
    D = sq_dists(X, C)
    labels = D.argmin(axis=1)
    return labels, C, D[np.arange(n), labels].sum(), it


def davies_bouldin(X, labels, C):
    """Davies-Bouldin index (Week 6): mean over clusters of max_j (S_i + S_j) / d(c_i, c_j)."""
    k = len(C)
    dist = np.sqrt(sq_dists(X, C)[np.arange(X.shape[0]), labels])
    S = np.bincount(labels, weights=dist, minlength=k) / np.maximum(np.bincount(labels, minlength=k), 1)
    G = C @ C.T
    sq = np.diag(G)
    M = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2 * G, 0))
    R = (S[:, None] + S[None, :]) / np.where(M > 0, M, np.inf)   # diagonal -> 0
    return R.max(axis=1).mean()


# 3. Recommendation and evaluation

@dataclass
class EvalData:
    """Per-user training and held-out songs, popularity, and the user samples."""
    train_u: sp.csr_matrix   # users x songs, training rows
    test_u: sp.csr_matrix    # users x songs, held-out rows
    pop: np.ndarray          # training listeners per song
    eval_users: np.ndarray   # final numbers (same draw as the notebook)
    val_users: np.ndarray    # choosing k (disjoint from eval_users)


def eval_data(user, song, test, n_users, n_songs, n_val=10_000, seed=SEED):
    train = ~test
    train_u = sp.csr_matrix((np.ones(train.sum(), dtype=np.int8), (user[train], song[train])),
                            shape=(n_users, n_songs))
    test_u = sp.csr_matrix((np.ones(test.sum(), dtype=np.int8), (user[test], song[test])),
                           shape=(n_users, n_songs))
    pop = np.bincount(song[train], minlength=n_songs)
    eval_users = np.random.default_rng(seed).choice(n_users, N_EVAL_USERS, replace=False)
    rest = np.setdiff1d(np.arange(n_users), eval_users)
    val_users = np.random.default_rng(seed + 2).choice(rest, n_val, replace=False)
    return EvalData(train_u, test_u, pop, eval_users, val_users)


def group_scores(groups, n_groups, heard, pop):
    """score(u, s) = user's share of songs in group(s) x popularity(s); heard songs get -inf.

    With one group for every song this is the "most popular" baseline.
    """
    s = (np.bincount(groups[heard], minlength=n_groups) / len(heard))[groups] * pop.astype(np.float64)
    s[heard] = -np.inf
    return s


def evaluate(groups, n_groups, ev, users, n=10):
    """hit rate / precision / recall @n and coverage of the group recommender on `users`."""
    hits = prec = rec = 0.0
    seen = set()
    for u in users:
        heard = ev.train_u[u].indices
        held = ev.test_u[u].indices
        s = group_scores(groups, n_groups, heard, ev.pop)
        top = np.argpartition(-s, n)[:n]
        h = np.intersect1d(top, held).size
        hits += h > 0
        prec += h / n
        rec += h / len(held)
        seen.update(top.tolist())
    m = len(users)
    return {"hit_rate": hits / m, "precision": prec / m, "recall": rec / m,
            "coverage": len(seen) / len(groups)}
