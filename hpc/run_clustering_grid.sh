#!/bin/bash
# Run the whole clustering grid on the DTU HPC with one command (on a login node, from anywhere):
#
#     bash hpc/run_clustering_grid.sh
#
# 1. loads the python3 module and creates .venv with the packages the grid needs (or rebuilds a broken one)
# 2. checks that the input data has been copied to data/
# 3. submits the grid array (hpc/kmeans_grid.sh, 90 tasks) and the summary job (hpc/kmeans_grid_summary.sh),
#    which starts automatically when the array has ended.
#
# Finished tasks are skipped, so running this script again only redoes what is missing.
# Results: data/clustering/grid/summary/ (copy back to your laptop). Logs: hpc/logs/. Progress: bjobs
#
# One e-mail is sent when everything is done (when the summary job ends, with its output and the final table).
# Another address: NOTIFY_EMAIL=you@dtu.dk bash hpc/run_clustering_grid.sh
set -euo pipefail
trap 'echo "run_clustering_grid.sh stopped at line $LINENO (exit code $?)" >&2' ERR
cd "$(dirname "$0")/.."
NOTIFY_EMAIL="${NOTIFY_EMAIL:-s224343@dtu.dk}"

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

# 2. Input data (not in git)
missing=0
for f in data/filtered_100_10.npz data/song_meta.parquet; do
    [ -f "$f" ] || { echo "missing: $f"; missing=1; }
done
if [ "$missing" = 1 ]; then
    cat <<EOF

Copy the data from your laptop (run there, from the repository root):
    scp data/filtered_100_10.npz data/song_meta.parquet ${USER}@transfer.gbar.dtu.dk:$(pwd)/data/
EOF
    exit 1
fi

# 3. Submit
mkdir -p hpc/logs data/clustering/grid/runs
done_runs=$(find data/clustering/grid/runs -name "*.json" | wc -l)
echo "Finished grid runs so far: $done_runs / 90"

grid_job=$(bsub < hpc/kmeans_grid.sh | sed -n 's/^Job <\([0-9]*\)>.*/\1/p')
[ -n "$grid_job" ] || { echo "Submitting the grid failed"; exit 1; }
summary_job=$(bsub -w "ended(${grid_job})" -N -u "$NOTIFY_EMAIL" < hpc/kmeans_grid_summary.sh \
              | sed -n 's/^Job <\([0-9]*\)>.*/\1/p')
[ -n "$summary_job" ] || { echo "Submitting the summary job failed (the grid $grid_job is running)"; exit 1; }

cat <<EOF
Submitted grid array  $grid_job  (90 tasks, at most 30 at a time)
Submitted summary job $summary_job (starts when the grid has ended)
E-mail to $NOTIFY_EMAIL when everything is done (summary job finished, with the final table)

Follow progress:   bjobs                     (or: bjobs -A $grid_job)
Logs:              hpc/logs/kmeans_${grid_job}_<task>.out
Copy results back (on your laptop, from the repository root):
    scp -r ${USER}@transfer.gbar.dtu.dk:$(pwd)/data/clustering/grid/summary data/clustering/grid/
EOF
