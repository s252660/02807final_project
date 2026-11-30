# 02807final_project

## Getting the data

The data is not in git (`data/` is ignored). Download it once into `data/` in the repo root. The
commands below are run from the repo root and download about 4.5 GB in total.

### 1. Play counts (Taste Profile / Echo Nest triplets)

`train_triplets.txt` has one row per `user  song  play_count` (48M rows, ~3 GB unzipped).

```bash
mkdir -p data
curl -L -o data/train_triplets.txt.zip http://millionsongdataset.com/sites/default/files/challenge/train_triplets.txt.zip
unzip data/train_triplets.txt.zip -d data/ && rm data/train_triplets.txt.zip
```

### 2. Song metadata

Used by `scripts/build_song_metadata.py`. Each file goes into its own folder under `data/external/`.

```bash
B=http://millionsongdataset.com/sites/default/files
mkdir -p data/external/{unique_tracks,sid_mismatches,track_metadata,lastfm_tags,tagtraum}

curl -L -o data/external/unique_tracks/unique_tracks.txt   $B/AdditionalFiles/unique_tracks.txt
curl -L -o data/external/sid_mismatches/sid_mismatches.txt $B/tasteprofile/sid_mismatches.txt
curl -L -o data/external/track_metadata/track_metadata.db  $B/AdditionalFiles/track_metadata.db
curl -L -o data/external/lastfm_tags/lastfm_tags.db        $B/lastfm/lastfm_tags.db
curl -L -o data/external/tagtraum/msd_tagtraum_cd2.cls.zip https://www.tagtraum.com/genres/msd_tagtraum_cd2.cls.zip
unzip data/external/tagtraum/msd_tagtraum_cd2.cls.zip -d data/external/tagtraum/
```

| File | What it is |
|---|---|
| `unique_tracks.txt` | Maps track IDs (`TR…`) to the song IDs (`SO…`) used in the triplets |
| `sid_mismatches.txt` | Song–track pairs known to be matched wrongly; these are removed |
| `track_metadata.db` | Title, artist, album, year, duration, artist popularity (SQLite) |
| `lastfm_tags.db` | Last.fm user tags per track (SQLite) |
| `msd_tagtraum_cd2.cls` | One genre label per track (tagtraum) |

The two `.db` files are 600–750 MB each and the server is slow, so expect them to take 15–20 minutes.

### 3. Lyrics (musiXmatch bag of words)

Used by `scripts/build_song_bow.py`. `mxm_dataset.db` is the [musiXmatch dataset](http://millionsongdataset.com/musixmatch/)
as SQLite: word counts over the top 5,000 stemmed words for about 237k MSD tracks (table `lyrics`:
`track_id, mxm_tid, word, count, is_test`). The script reads both files directly from `data/`.

```bash
curl -L -o data/mxm_dataset.db http://millionsongdataset.com/sites/default/files/AdditionalFiles/mxm_dataset.db
cp data/external/unique_tracks/unique_tracks.txt data/unique_tracks.txt
```

The file is about 2.4 GB. If the download breaks off, run the same `curl` command again with `-C -` to resume it.

### 4. Generated files

Run these in order to build the rest of `data/`:

1. `testing_data.ipynb` creates `triplets_int.npz`, `id_maps.pkl` and `filtered_100_10.npz`.
2. `python scripts/build_song_metadata.py` (~10 s) creates:
   - `song_meta.parquet`: one row per song. Row `song = i` is song `i` in `filtered_100_10.npz`. It has
     title, artist, album, year, duration, artist popularity, genre, the top 5 Last.fm tags, listeners and plays.
   - `song_tags.parquet`: all Last.fm tags per song, as `song, tag, weight` (weight 0–100).
3. `python scripts/build_song_bow.py` creates:
   - `song_bow.parquet`: lyrics bag of words per song, as `song, word, count, n_tracks`. Counts are
     summed over all of the song's tracks.
   - `song_bow_coverage.parquet`: for each song, how many tracks it has, how many of them have lyrics, and `has_bow`.
   - `filtered_100_10_track_song_mapping.csv`: every song–track pair, with a flag for whether the track has lyrics.

```python
import pandas as pd
songs = pd.read_parquet("data/song_meta.parquet")
tags = pd.read_parquet("data/song_tags.parquet")
bow = pd.read_parquet("data/song_bow.parquet")
```

## Final recommendation: dynamic selector

`python scripts/hybrid_selector.py` chooses, for each user, between the Apriori and the k-means clustering
top-10. Both lists are scored by **mean cosine similarity** between each recommended song's LDA (K=7) topic mix and
the user's lyrics profile (the mean topic mix of the songs they have heard); the higher score wins. Scores within
`--margin` (0.01) are a tie and go to the method with the better validation hit rate.

It needs the K=7, α = 1/K LDA model `data/k7_a0.143_b0.1_seed0/model.npz` (Gibbs, seed 0, β = 0.1, 200 sweeps), the run whose
topics are named in `scripts/analyze_apriori_lda.py` (`TOPIC_NAMES`), and the cluster labels from
`notebooks/clustering.ipynb` in `data/clustering/kmeans_k*_sph.parquet` (or `--clusters`). It uses the clustering
notebook's split and eval users, mines the Apriori rules on that split on every run (~1 min), and writes
`data/hybrid/selector_results.csv` (clustering vs. Apriori vs. selector vs. oracle). `--user 123` shows both lists
and the choice for one user.

## Clustering grid on the DTU HPC

`notebooks/clustering.ipynb` and the HPC grid share their code in `scripts/clustering_lib.py`. The grid runs
spherical k-means for k = 50…1000, binary vs IDF weighting and 5 seeds (90 tasks), chooses k by the
one-standard-error rule on 10,000 validation users, and evaluates the choice against controls (most popular,
random clusters with the same sizes, genre as clusters).

1. On the HPC, clone the repository. On your laptop, from the repository root, copy the two input files
   (`<user>` = your DTU user name, `<repo>` = the path of the clone on the HPC):

   ```bash
   scp data/filtered_100_10.npz data/song_meta.parquet <user>@transfer.gbar.dtu.dk:<repo>/data/
   ```

2. On an HPC login node, run one script. It creates `.venv` if needed, checks the data, and submits the grid
   (`hpc/kmeans_grid.sh`) and the summary job that waits for it (`hpc/kmeans_grid_summary.sh`):

   ```bash
   bash hpc/run_clustering_grid.sh        # if Python is too old: module load python3/<version> first
   ```

   `bjobs` shows progress; logs are in `hpc/logs/`. Running the script again only redoes unfinished tasks.
   One e-mail is sent when everything is done (default s224343@dtu.dk; another address:
   `NOTIFY_EMAIL=you@dtu.dk bash hpc/run_clustering_grid.sh`).

3. Copy the summary back (on your laptop) and open section 9 of the notebook:

   ```bash
   scp -r <user>@transfer.gbar.dtu.dk:<repo>/data/clustering/grid/summary data/clustering/grid/
   ```

One task by hand: `python scripts/run_kmeans_grid.py --k 300 --seed 0 --weighting binary`;
the task list: `python scripts/run_kmeans_grid.py --list`.

### Extension to larger k

The first grid's hit rate was still rising at k = 1000, so `bash hpc/run_clustering_grid_ext.sh` (after the first
grid, same `.venv`) adds k = 1500, 2000, 3000 (binary, 5 seeds, 15 tasks of 72 GB). It does not overwrite anything:
the new runs are added to `data/clustering/grid/runs/`, and the summary of all runs goes to
`data/clustering/grid/summary_ext/` (copy that folder back the same way). Training needs the HPC (the dense
centroids alone are 11.5 GB at k = 3000); recommending with the finished labels runs on a laptop.
