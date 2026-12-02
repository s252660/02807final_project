#!/bin/bash
# Run the clustering grid on the DTU HPC with one command (on a login node, from anywhere):
#
#     bash hpc/run_clustering_grid.sh
#
# 1. loads the python3 module and creates .venv with the packages the grid needs (or rebuilds a broken one)
# 2. checks the input data: data/processed/ from part 1 of final_project.ipynb
# 3. submits the grid (hpc/kmeans_grid.sh) as two arrays, k <= 1000 (45 tasks, 24 GB) and k = 1500-3000
#    (15 tasks, 72 GB), and the summary (hpc/kmeans_grid_summary.sh), which starts when both have ended.
#
# Finished tasks are skipped, so running this script again only redoes what is missing.
# Results: data/clustering/grid_lyrics/summary/ (copy back to your laptop). Logs: hpc/logs/. Progress: bjobs
#
# One e-mail is sent when everything is done (when the summary job ends).
# Another address: NOTIFY_EMAIL=you@dtu.dk bash hpc/run_clustering_grid.sh
set -euo pipefail
trap 'echo "run_clustering_grid.sh stopped at line $LINENO (exit code $?)" >&2' ERR
cd "$(dirname "$0")/.."
NOTIFY_EMAIL="${NOTIFY_EMAIL:-s224343@dtu.dk}"
RUNS=data/clustering/grid_lyrics/runs

# 1. Python environment
# The module is always loaded: the venv's python needs it, and the jobs inherit this environment from bsub.
if command -v module >/dev/null 2>&1; then
    set +u   # module scripts use unset variables
    module load "${PYTHON_MODULE:-python3}" || true   # e.g. PYTHON_MODULE=python3/3.12.4; see `module avail python3`
    set -u
fi
# The DTU python3 module sets PYTHONPATH to its own site-packages. Inside the venv that mixes the module's pip and
# packages with the venv's ("cannot import name 'cli'"), so it must be unset here and in the jobs.
unset PYTHONPATH
PACKAGES="numpy scipy scikit-learn pandas pyarrow matplotlib"   # all the grid needs

if ! .venv/bin/python -c "import numpy, scipy, sklearn, pandas, pyarrow, matplotlib" 2>/dev/null; then
    python3 -c 'import sys; assert sys.version_info >= (3, 10), sys.version' || {
        echo "Need Python >= 3.10. Load one first, e.g.: module load python3/3.12.4  (list: module avail python3)"; exit 1; }
    echo "Creating .venv with $(python3 --version) (this takes a few minutes)"
    rm -rf .venv                                   # also replaces a broken venv from an earlier attempt
    python3 -m venv .venv
    .venv/bin/python -m pip install --quiet --upgrade pip
    .venv/bin/python -m pip install --quiet $PACKAGES
    .venv/bin/python -c "import numpy, scipy, sklearn, pandas, pyarrow, matplotlib" \
        || { echo "Installing packages into .venv failed; see the pip output above"; exit 1; }
fi
echo "Python environment ok: $(.venv/bin/python --version)"

# 2. Input data: built by part 1 of final_project.ipynb (not in git)
missing=0
for f in data/processed/filtered_100_10.npz data/processed/song_meta.parquet; do
    [ -f "$f" ] || { echo "missing: $f"; missing=1; }
done
if [ "$missing" = 1 ]; then
    cat <<EOF

Build data/processed/ with part 1 of final_project.ipynb (on a machine with the raw data), then copy the two
files here (run on that machine, from the repository root):
    scp data/processed/filtered_100_10.npz data/processed/song_meta.parquet ${USER}@transfer.gbar.dtu.dk:$(pwd)/data/processed/
EOF
    exit 1
fi

# 3. Submit
mkdir -p hpc/logs data/processed "$RUNS"
echo "Finished grid runs so far: $(find "$RUNS" -name "*.json" | wc -l) / 60"

submit() { bsub "$@" < hpc/kmeans_grid.sh | sed -n 's/^Job <\([0-9]*\)>.*/\1/p'; }
small=$(submit -J "kmeans_grid[1-45]%30" -R "span[hosts=1] rusage[mem=6GB]" -W 02:00)
large=$(submit -J "kmeans_grid_large[46-60]%15" -R "span[hosts=1] rusage[mem=18GB]" -W 04:00)
[ -n "$small" ] && [ -n "$large" ] || { echo "Submitting the grid failed"; exit 1; }
summary=$(bsub -w "ended(${small}) && ended(${large})" -N -u "$NOTIFY_EMAIL" < hpc/kmeans_grid_summary.sh \
          | sed -n 's/^Job <\([0-9]*\)>.*/\1/p')
[ -n "$summary" ] || { echo "Submitting the summary job failed (the grid is running: $small, $large)"; exit 1; }

cat <<EOF
Submitted grid, k <= 1000:     $small  (45 tasks, 24 GB each)
Submitted grid, k = 1500-3000: $large  (15 tasks, 72 GB each)
Submitted summary job          $summary (starts when both have ended)
E-mail to $NOTIFY_EMAIL when everything is done

Follow progress:   bjobs
Logs:              hpc/logs/kmeans_<job>_<task>.out
Copy results back (on your laptop, from the repository root):
    scp -r ${USER}@transfer.gbar.dtu.dk:$(pwd)/data/clustering/grid_lyrics/summary data/clustering/grid_lyrics/
EOF
