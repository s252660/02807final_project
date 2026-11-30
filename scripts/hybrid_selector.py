"""Dynamic final-output selector: Apriori vs. k-means clustering, chosen per user by lyrics content.
For every user each of the recommenders produce a top-10. 
Each list gets a content score by computing its mean LDA topic mix, then take the cosine similarity between that and the mean of the user's heard song's topic mixes
The list with the highest similarity with the user's profile is chosen. 

Inputs (all in data/):
    filtered_100_10.npz                                     from testing_data.ipynb
    clustering/kmeans_k{K}_sph.parquet                      notebooks/clustering.ipynb (section 5)

    song_meta.parquet                                       scripts/build_song_metadata.py (--user only)

    lda_grid_search/k7_a0.143_b0.1_seed0/model.npz          LDA K=7, alpha = 1/K: the model whose topics are named
                                                            in analyze_apriori_lda.TOPIC_NAMES

Outputs (data/hybrid/):
    selector_per_user.csv          per eval user: both scores, the choice, and the hits of each list
    selector_results.csv           hit rate / precision / recall / content score per method

Run from the repository root:
    python scripts/hybrid_selector.py                 evaluate on the clustering notebook's 10,000 eval users
    python scripts/hybrid_selector.py --user 123      show both lists, their scores and the choice for one user
    python scripts/hybrid_selector.py --user 123 --all-songs
                                                      the same, recommending from all of the user's songs (no hold-out)

Everything uses the train/test split from notebooks/clustering.ipynb (20% of each user's songs held out, seed 2807), 
Apriori is mined here on that training split (restricted to songs with lyrics), with the settings of apriori/apriori_songs_ids.ipynb. 
Clustering is also restricted to songs with lyrics.
"""
# 1. Imports and inits
import argparse
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

try:                                                    # run as a script from scripts/ or imported from the root
    from analyze_apriori_lda import TOPIC_NAMES
except ImportError:
    from scripts.analyze_apriori_lda import TOPIC_NAMES

ROOT = Path(__file__).resolve().parent.parent

SEED = 2807          
HOLDOUT = 0.2         # Proportion of test set
N = 10                # Recommendations per user
N_EVAL, N_VAL = 10_000, 3_000

# Apriori settings
SUPPORT = 0.001       
MIN_CONF = 0.05
MIN_LIFT = 1.0

MARGIN = 0.01         # Content scores closer than this count as a tie. In that case, we use the fallback method, which is the one with the best validation hit rate (or --fallback).

METHODS = ("clustering", "apriori")
# LDA: the K=7, alpha = 1/K Gibbs run whose topics were named by hand (analyze_apriori_lda.py). The names
# only fit this run: another run numbers its topics differently.
# Gibbs, seed 0, alpha = 1/7, beta = 0.1, 200 sweeps; saved by LDA.save (scripts/lda_gibbs.py).
DEFAULT_LDA = Path("lda_grid_search") / "k7_a0.143_b0.1_seed0" / "model.npz"


# 2. Data loading and processing functions
def holdout_split(user, n_users, frac, seed): # Copied from clustering.ipynb
    """Return a boolean mask marking `frac` of each user's rows (at least one) as test."""
    rng = np.random.default_rng(seed)
    order = np.lexsort((rng.random(len(user)), user))
    counts = np.bincount(user, minlength=n_users)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    pos = np.empty(len(user), dtype=np.int64)
    pos[order] = np.arange(len(user)) - np.repeat(starts, counts)
    n_test = np.maximum(1, np.round(frac * counts)).astype(np.int64)
    return pos < n_test[user]

def find_cluster_file(data):
    files = sorted((data / "clustering").glob("kmeans_k*_sph.parquet"))
    if len(files) != 1:
        raise FileNotFoundError(
            f"expected one data/clustering/kmeans_k*_sph.parquet, found {len(files)}; pass --clusters")
    return files[0]

def load_theta(path, old_song, n_songs):
    """Topic mix of every song (zeros if it has no lyrics) and a has_lyrics mask, in filtered numbering.

    n_song: number of songs in the filtered dataset (filtered_100_10.npz)
    """
    # 1. Load model, sanity check
    if not path.is_file():
        raise FileNotFoundError(f"Saved LDA model not found: {path}")

    with np.load(path) as model:
        phi = model["topic_word"]           # topic distribution (keys as written by LDA.save in lda_gibbs.py)
        theta_model = model["doc_topic"]    # song mixture
        songs = model["songs"]

    if phi.shape[0] != len(TOPIC_NAMES) or theta_model.shape[1] != len(TOPIC_NAMES):
        raise ValueError(
            "The saved model dimensions do not match the seven configured topic names."
        )

    # 2. Place rows in filtered numbering
    # Old song: the translation table from filtered_100_10.npz numbering to id_maps.pkl numbering
    pos = np.searchsorted(old_song, songs) # Find the position of each song in the old_song array (which is sorted). This gives us the index in old_song where each song from the LDA model is located.
    ok = (pos < n_songs) & (old_song[np.minimum(pos, n_songs - 1)] == songs)
    if not ok.all():
        raise ValueError(f"{(~ok).sum()} LDA songs are not in filtered_100_10.npz")

    # 2.2 Place the LDA model's data in the filtered numbering
    theta = np.zeros((n_songs, theta_model.shape[1]))

    # Copy each LDA row to its filtered song's row. Same as, but faster than:
    #     for i, s in enumerate(pos):        # i = row in the LDA model, s = filtered song number
    #         theta[s] = theta_model[i]
    theta[pos] = theta_model

    has_lyrics = np.zeros(n_songs, dtype=bool)
    has_lyrics[pos] = True # Mark song to have lyrics

    return theta, has_lyrics

# 3. The 2 recommender classes
class ClusterRecommender:
    def __init__(self, labels, pop, allowed):
        """
        labels: clustering labels for each song. labels is the internal cluster id
        pop: popularity of each song (number of users who heard it)
        
        allowed: boolean mask of songs that have lyrics
        """
        self.labels, self.pop, self.allowed = labels, pop.astype(float), allowed
        self.k = labels.max() + 1

    def recommend(self, heard, n=N):
        # 1. No heard songs scenario
        if len(heard) == 0:
            return np.array([], dtype=np.int64)

        # 2. Compute score - see clustering.ipynb 
        s = (np.bincount(self.labels[heard], minlength=self.k) / len(heard))[self.labels] * self.pop 

        # 3. Filter out songs that are not allowed or already heard, and return the top n
        s[~self.allowed] = -np.inf
        s[heard] = -np.inf

        top = np.argpartition(-s, n)[:n]
        top = top[np.isfinite(s[top])]
        return top[np.argsort(-s[top])]

# ---------------------------------------------------------------- Apriori
# Copied verbatim from apriori/apriori_songs_ids.ipynb (cells 3, 5, 6, 9, 11 and 13); only the code that ran
# in those cells around the functions is left out, and the notebook's Recommender is renamed AprioriRecommender.
# Do not edit here without editing the notebook.

def iter_baskets(X):
    ind, ptr = X.indices, X.indptr
    for u in range(X.shape[0]):
        yield ind[ptr[u]:ptr[u + 1]]

def pass1_items(X, s_count):
    counts = np.bincount(X.indices, minlength=X.shape[1])
    freq = np.flatnonzero(counts >= s_count)
    table = np.zeros(X.shape[1], dtype=np.int32)                    # 0 = not frequent
    table[freq] = np.arange(1, len(freq) + 1, dtype=np.int32)
    return counts, freq, table

def pass2_pairs(X, table, m, s_count, method="triangular", max_gb=1.0):
    size = m * (m - 1) // 2
    use_tri = method == "triangular" and size * 4 / 1e9 <= max_gb
    print("method:", "upper triangular matrix" if use_tri else "triples")
    if use_tri:
        counts = np.zeros(size, dtype=np.int32)
    else:
        triples, buf, buf_n = {}, [], 0

    def flush():
        nonlocal buf, buf_n
        if buf:
            keys, c = np.unique(np.concatenate(buf), return_counts=True)
            for key, cnt in zip(keys.tolist(), c.tolist()):
                triples[key] = triples.get(key, 0) + cnt
        buf, buf_n = [], 0

    tri_cache = {}
    for items in iter_baskets(X):
        b = table[items]
        b = np.sort(b[b > 0]) - 1
        L = len(b)
        if L < 2:
            continue
        if L not in tri_cache:
            tri_cache[L] = np.triu_indices(L, 1)
            if L > 200:
                tri_cache.pop(L)
        I, J = tri_cache.get(L) or np.triu_indices(L, 1)
        ii, jj = b[I].astype(np.int64), b[J].astype(np.int64)
        if use_tri:
            counts[ii * m - ii * (ii + 1) // 2 + (jj - ii - 1)] += 1
        else:
            buf.append(ii * m + jj); buf_n += len(ii)
            if buf_n > 5_000_000:
                flush()

    if use_tri:
        ks = np.flatnonzero(counts >= s_count)
        rows = np.arange(m, dtype=np.int64)
        starts = rows * m - rows * (rows + 1) // 2
        i = np.searchsorted(starts, ks, side="right") - 1
        j = ks - starts[i] + i + 1
        return i, j, counts[ks]
    flush()
    keys = np.array([k for k, v in triples.items() if v >= s_count], dtype=np.int64)
    c = np.array([triples[k] for k in keys.tolist()], dtype=np.int64)
    return keys // m, keys % m, c

def make_rules(itemsets, n, min_conf, min_lift):
    rows = []
    for iset, c in itemsets.items():
        if len(iset) < 2:
            continue
        for j in iset:
            ant = tuple(x for x in iset if x != j)
            conf = c / itemsets[ant]
            sup_j = itemsets[(j,)] / n
            lift = conf / sup_j
            if conf >= min_conf and lift >= min_lift:
                rows.append((ant, j, c / n, conf, lift, conf - sup_j))
    return pd.DataFrame(rows, columns=["antecedent", "consequent", "support", "confidence", "lift", "interest"])

class AprioriRecommender:                                             # called Recommender in the notebook
    def __init__(self, rules, n_songs):
        self.n_songs = n_songs
        size = rules["antecedent"].map(len).to_numpy()
        s = rules[size == 1]                                          # rules with 1 song in antecedent
        a0 = np.array([a[0] for a in s["antecedent"]], dtype=np.int64)
        cons = s["consequent"].to_numpy(np.int64)
        conf = s["confidence"].to_numpy(np.float32)
        order = np.argsort(a0, kind="stable")
        a0, cons, conf = a0[order], cons[order], conf[order]
        keys, start = np.unique(a0, return_index=True)
        end = np.append(start[1:], len(a0))
        self.single = {int(k): (cons[a:b], conf[a:b]) for k, a, b in zip(keys, start, end)}
        mu = rules[size > 1]                                          # rules with 2+ songs
        self.m_ant, self.m_cons, self.m_conf = mu["antecedent"].tolist(), mu["consequent"].tolist(), mu["confidence"].tolist()
        self.by_item = defaultdict(list)
        for r, ant in enumerate(self.m_ant):
            for x in ant:
                self.by_item[x].append(r)

    def recommend(self, basket, k=10):
        S = set(np.asarray(basket).tolist())
        scores = np.zeros(self.n_songs, dtype=np.float32)
        for x in S:
            if x in self.single:
                c, w = self.single[x]
                scores[c] += w
        seen = set()
        for x in S:
            for r in self.by_item.get(x, ()):
                if r not in seen:
                    seen.add(r)
                    if all(a in S for a in self.m_ant[r]):
                        scores[self.m_cons[r]] += self.m_conf[r]
        if S:
            scores[list(S)] = 0                                       # not recommending what they already have
        k = min(k, self.n_songs - 1)
        top = np.argpartition(-scores, k)[:k]
        top = top[np.argsort(-scores[top])]
        return [(int(t), float(scores[t])) for t in top if scores[t] > 0]

def mine(X_train):
    n = X_train.shape[0]
    s = math.ceil(SUPPORT * n)

    cnt, fq, tb = pass1_items(X_train, s)
    mm = len(fq)
    its = {(int(x),): int(cnt[x]) for x in fq}

    a, b, c = pass2_pairs(X_train, tb, mm, s)
    lvl = {(i, j): cc for i, j, cc in zip(a.tolist(), b.tolist(), c.tolist())}
    for t, cc in lvl.items():
        its[(int(fq[t[0]]), int(fq[t[1]]))] = cc

    return make_rules(its, n, MIN_CONF, MIN_LIFT), fq, its

# 4. The dynamic selector
def user_profile(theta, heard, has_lyrics):
    """
    Mean topic mix of the user's songs with lyrics, scaled to length 1.
    None if they have none.
    """
    song_with_lyrics = heard[has_lyrics[heard]]

    # 1. No heard songs with lyrics
    if len(song_with_lyrics) == 0:
        return None

    # 2. Mean topic mix of the user's heard songs with lyrics
    p = theta[song_with_lyrics].mean(axis=0)
    return p / np.linalg.norm(p)

def content_score(theta_n, profile, recs):
    """
    Mean cosine similarity between each recommended song's topic mix and the user's profile.
    """
    return float((theta_n[recs] @ profile).mean()) if len(recs) else np.nan

# Dynamic selector
def select(score_c, score_a, fallback, margin=MARGIN):
    """Return (method, reason). Higher content score wins; near-ties and missing lists go to `fallback`."""
    if np.isnan(score_c) and np.isnan(score_a):
        return fallback, "no lists"
    if np.isnan(score_a):
        return "clustering", "apriori empty"
    if np.isnan(score_c):
        return "apriori", "clustering empty"
    if abs(score_c - score_a) < margin:
        return fallback, "tie"
    return ("clustering" if score_c > score_a else "apriori"), "content"

# 5. The pipeline
class Pipeline:
    def __init__(self, data, lda_path, cluster_path, n_eval=N_EVAL):
        t0 = time.time()

        # 1. Load dataset
        d = np.load(data / "filtered_100_10.npz")
        user, song, self.old_song = d["user"], d["song"], d["old_song"]
        self.n_users, self.n_songs = int(user.max()) + 1, int(song.max()) + 1

        # 2. Load theta: song mixture
        self.theta, self.has_lyrics = load_theta(lda_path, self.old_song, self.n_songs)

        # Handle mismatched lyrics: some songs have lyrics that come from a different song, so we are excluding them
        meta = pd.read_parquet(data / "song_meta.parquet", columns=["song", "mismatched"]).sort_values("song")
        wrong_lyrics = meta["mismatched"].to_numpy(dtype=bool) & self.has_lyrics
        self.has_lyrics &= ~wrong_lyrics
        self.theta[wrong_lyrics] = 0
        print(f"excluded {wrong_lyrics.sum():,} songs whose lyrics come from mismatched tracks")

        norms = np.linalg.norm(self.theta, axis=1, keepdims=True)
        self.theta_n = self.theta / np.maximum(norms, 1e-12)

        print(f"LDA: {lda_path.name}, K={self.theta.shape[1]}, " f"{self.has_lyrics.sum():,} of {self.n_songs:,} songs have lyrics")

        # 3. Train/test split
        test = holdout_split(user, self.n_users, HOLDOUT, SEED)
        train = ~test
        shape = (self.n_users, self.n_songs)

        # 4. Clustering
        if (np.diff(user) < 0).any(): # Difference between i and i+1 item
            raise ValueError("filtered_100_10.npz is not sorted by user")

        self.song = song
        self.test = test
        self.user_start = np.searchsorted(user, np.arange(self.n_users + 1))
        pop = np.bincount(song[train], minlength=self.n_songs)

        labels = pd.read_parquet(cluster_path).sort_values("song")["cluster"].to_numpy()
        if len(labels) != self.n_songs:
            raise ValueError(f"{cluster_path.name} has {len(labels)} songs, expected {self.n_songs}")
        
        print(f"clusters: {cluster_path.name}, k={labels.max() + 1}")
        self.recs = {"clustering": ClusterRecommender(labels, pop, self.has_lyrics)}

        # 5. Apriori
        basket_rows = train & self.has_lyrics[song]       # training listens of songs with lyrics
        X = sp.csr_matrix((np.ones(basket_rows.sum(), dtype=np.int8), (user[basket_rows], song[basket_rows])), shape=shape)
        rules, _, _ = mine(X)
        print(f"apriori: {X.shape[0]:,} baskets, {len(rules):,} rules")
        self.recs["apriori"] = AprioriRecommender(rules, self.n_songs)

        # 6. Eval and validation users
        self.eval_users = np.random.default_rng(SEED).choice(self.n_users, min(n_eval, self.n_users), replace=False)
        
        rest = np.setdiff1d(np.arange(self.n_users), self.eval_users)
        self.val_users = np.random.default_rng(SEED + 1).choice(rest, min(N_VAL, len(rest)), replace=False)
        print(f"ready in {time.time() - t0:.0f} s")

    def topic_name(self, t):
        return TOPIC_NAMES[t]

    def user_lists(self, u, all_songs=False):
        """Recomendations and content scores for one user. Returns (heard, held, profile, lists, scores).

        all_songs=False: evaluation. The methods see the training songs; the held-out songs are kept to count hits.
        all_songs=True:  a real recommendation. The methods see all of the user's songs; nothing is held out.
        """
        # 1. Get the user's heard and held-out songs
        start, end = self.user_start[u], self.user_start[u + 1] # Get all the songs for user u from the 1d array

        songs = self.song[start:end]                  # all of user u's songs

        if all_songs:
            heard = songs                             # everything the user has listened to
            held = np.array([], dtype=songs.dtype)    # no hidden songs
        else:
            is_test = self.test[start:end]            # Boolean array. True for heldout listened to song that is hidden
            heard = songs[~is_test]                   # Remove held-out songs, so we have the training songs
            held = songs[is_test]                     # held-out (test) songs
            held = held[self.has_lyrics[held]]

        # 2. Get user profile
        prof = user_profile(self.theta, heard, self.has_lyrics)

        # 3. Get the list of recommendation and content score for each method
        lists, scores = {}, {}
        for mth in METHODS:
            # 3.1 List of recommendations
            if mth == "apriori":                      # AprioriRecommender returns (song, score) pairs
                recs = self.recs[mth].recommend(heard, N)
                lists[mth] = np.array([s for s, _ in recs], dtype=np.int64) # Extract the song IDs only from the output list
            else:
                lists[mth] = self.recs[mth].recommend(heard)

            # 3.2 Score through cosine similarity
            scores[mth] = content_score(self.theta_n, prof, lists[mth]) if prof is not None else np.nan
        
        return heard, held, prof, lists, scores

    def run_users(self, users, fallback, margin=MARGIN):
        """
        Runs dynamic hybrid selector on a whole group of users, defined in users, as long as they have at least one held-out song with lyrics and at least one heard song with lyrics.
        """
        rows = []

        for u in users:
            # 1. Get user's profile and held out list
            heard, held, prof, lists, content_scores = self.user_lists(u)
            if prof is None or len(held) == 0:
                continue

            # 2. Get dynamic selector output. Choose based on content score. 
            choice, reason = select(content_scores["clustering"], content_scores["apriori"], fallback, margin)

            # 3. Record the results for this user
            row = {"user": int(u), "n_held": len(held), "choice": choice, "reason": reason}
            for mth in METHODS:
                row[f"{mth}_score"] = content_scores[mth]
                row[f"{mth}_n_recs"] = len(lists[mth])
                row[f"{mth}_hits"] = int(np.isin(lists[mth], held).sum()) # number of recoomended songs in the held list
            
            rows.append(row)

        return pd.DataFrame(rows)

def recommendation_topics(pipeline, data, lists, prof, held):
    """
    To visualize the recommended topics: one row per recommended song of both methods, with its artist, title, song ID, cosine with the user's profile, whether it is a held-out song, and its topics.

    Based on analyze() in analyze_apriori_lda.py
    
    """
    # 1. Load song metadata
    meta = pd.read_parquet(data / "song_meta.parquet", columns=["song", "song_id", "artist", "title"]).set_index("song")
    meta = meta.fillna("?")      

    rows = []
    for mth in METHODS:
        for rank, s in enumerate(lists[mth], start=1):
            # 2.1 Get song metadata
            # s: song id
            artist, title, song_id = meta.artist.get(s, "?"), meta.title.get(s, "?"), meta.song_id.get(s, "?")

            # 2.2 Get song topic mixture - See analyze_apriori_lda.analyze() for the same code
            mixture = pipeline.theta[s]

            topic_id = int(np.argmax(mixture)) 
            other_topics = np.argsort(mixture)[::-1]
            runner_up_id = int(other_topics[1])

            row = {
                "method": mth,

                "rank": rank,
                "song": int(s),
                "artist": artist,
                "title": title,

                "cosine": float(pipeline.theta_n[s] @ prof) if prof is not None else np.nan,
                
                "held_out": bool(s in held),
                
                "song_id": song_id,
                "topic_id": topic_id,
                "topic": TOPIC_NAMES[topic_id],
                "topic_share": float(mixture[topic_id]),
                "runner_up_topic": TOPIC_NAMES[runner_up_id],
                "runner_up_share": float(mixture[runner_up_id]),
            }
            row.update(
                {f"topic_{i}_share": float(value) for i, value in enumerate(mixture)}
            )
            rows.append(row)

    return pd.DataFrame(rows)

def summarize(per_user):
    """Hit rate, precision, recall and mean content score of each method, the selector and the oracle."""
    df = per_user.copy()

    # 1. Compute the selector's hits and score (after dynamically selecting the method based on cosine similarity with content), and the oracle's hits
    df["selector_hits"] = np.where(df.choice == "apriori", df.apriori_hits, df.clustering_hits)
    df["selector_score"] = np.where(df.choice == "apriori", df.apriori_score, df.clustering_score)  # Refer to cosine similarity score of the selected method
    
    df["oracle_hits"] = df[["clustering_hits", "apriori_hits"]].max(axis=1)   # Expected output / best performance as a reference

    # 2. For each of the methods
    out = {}
    for name in ["clustering", "apriori", "selector", "oracle"]:
        # 2.1 Get hits for the method
        hits = df[f"{name}_hits"]

        # 2.2 Define the output dictionary for the method
        out[name] = {"hit rate": (hits > 0).mean(), 
                     "precision": (hits / N).mean(),
                     "recall": (hits / df.n_held).mean(),
                     "content score": df[f"{name}_score"].mean() if f"{name}_score" in df else np.nan,
                     "chosen": (df.choice == name).mean() if name in METHODS else np.nan
                    }
        
    return pd.DataFrame(out).T.assign(users=len(df))

def main():
    # Boilerplate main
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--user", type=int, help="show the two lists and the choice for this user")
    parser.add_argument("--all-songs", action="store_true",
                        help="with --user: recommend from all of the user's songs (no hold-out, so no hits)")
    parser.add_argument("--output", type=Path, help="with --user: also save both lists and their topic mixtures as CSV")
    parser.add_argument("--data", type=Path, default=ROOT / "data", help="data folder (default: data/)")
    parser.add_argument("--lda", type=Path, help=f"LDA K=7 model.npz whose topics match TOPIC_NAMES (default: data/{DEFAULT_LDA.as_posix()})")
    parser.add_argument("--clusters", type=Path, help="cluster labels (default: data/clustering/kmeans_k*_sph.parquet)")
    parser.add_argument("--margin", type=float, default=MARGIN, help="content scores closer than this are a tie")
    parser.add_argument("--fallback", choices=METHODS, help="method used on ties (default: best validation hit rate)")
    parser.add_argument("--n-eval", type=int, default=N_EVAL,
                        help=f"eval users (default {N_EVAL:,}, the clustering notebook's; other values give other users)")
    
    args = parser.parse_args()
    if args.all_songs and args.user is None:
        parser.error("--all-songs only works together with --user")

    # 1. Init the pipeline
    data = args.data
    pipeline = Pipeline(data, args.lda or data / DEFAULT_LDA, args.clusters or find_cluster_file(data), args.n_eval)

    # 2. Define fallback method
    fallback = args.fallback
    if fallback is None:
        val = pipeline.run_users(pipeline.val_users, "clustering", args.margin) # Default into clustering as fall back
        if val.empty:
            raise ValueError("no usable validation users!")
        
        hit_rate = {method: (val[f"{method}_hits"] > 0).mean() for method in METHODS}
        fallback = max(hit_rate, key=hit_rate.get) # method with the highest hit rate on validation users. Similar concept as in machine learning
        print(f"validation hit rate ({len(val):,} users): " + ", ".join(f"{method} {rate:.3f}" for method, rate in hit_rate.items()) + f" -> ties go to {fallback}")

    # 3. Run for one user or all eval users
    if args.user is not None:
        # 3.1 Run for user
        heard, held, prof, lists, content_scores = pipeline.user_lists(args.user, all_songs=args.all_songs)
        choice, reason = select(content_scores["clustering"], content_scores["apriori"], fallback, args.margin)

        if args.all_songs:
            # Actual prediction scenario
            print(f"\nuser {args.user}: all {len(heard)} songs used, nothing held out")
        else:
            # Evaluation scenario
            print(f"\nuser {args.user}: {len(heard)} training songs, {len(held)} held-out songs with lyrics")

        # 3.2 Show the user's profile and the topic distribution of the recommended songs
        if prof is None:
            print(f"no heard songs with lyrics, so no content score; using {fallback}")
        else:
            # Calculate the topic distribution for the user's profile
            share = prof / prof.sum()                      # back to the mean topic mix

            top = np.argsort(-share)                       # all 7 topics, largest share first
            print("profile: " + ", ".join(f"{pipeline.topic_name(t)} {share[t]:.2f}" for t in top))

        # 3.3 Show the recommended songs and their topic distribution. Print the content score for each method, and the final choice made by the selector.
        table = recommendation_topics(pipeline, data, lists, prof, held)
        if args.all_songs:
            table = table.drop(columns="held_out")       # nothing was held out

        # 3.3.1 Display the recommended songs and their topic distribution
        display_columns = ["method", "rank", "artist", "title", "cosine"] + ([] if args.all_songs else ["held_out"]) + \
                          ["topic", "topic_share", "runner_up_topic", "runner_up_share"]
        print("\ncontent score: " + ", ".join(f"{method} {content_scores[method]:.3f}" for method in METHODS))
        print(table[display_columns].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
        print(f"\nrecommend: {choice} ({reason})")

        # 4. Save the recommended songs and their topic distribution to a CSV file if an output path is provided
        if args.output:                                   # as in analyze_apriori_lda.py
            output_path = args.output if args.output.is_absolute() else ROOT / args.output
            output_path.parent.mkdir(parents=True, exist_ok=True)
            table.assign(user=args.user, chosen=table.method == choice).to_csv(output_path, index=False)
            print(f"\nSaved both lists with full topic mixtures to {output_path}")
        return

    # 5. Full evaluation 
    t0 = time.time()

    per_user = pipeline.run_users(pipeline.eval_users, fallback, args.margin)
    out = data / "hybrid"
    out.mkdir(exist_ok=True)
    per_user.to_csv(out / "selector_per_user.csv", index=False)

    results = summarize(per_user)
    results.to_csv(out / "selector_results.csv")

    print(f"\n{len(per_user):,} of {len(pipeline.eval_users):,} eval users usable ({time.time() - t0:.0f} s); " f"reasons: {per_user.reason.value_counts().to_dict()}")
    print(results.drop(columns="users").to_string(float_format=lambda x: f"{x:.3f}"))
    print(f"\nwrote {out / 'selector_per_user.csv'} and {out / 'selector_results.csv'}")


if __name__ == "__main__":
    main()
