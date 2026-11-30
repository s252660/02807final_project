#!/bin/bash
# Extend the clustering grid to larger k on the DTU HPC with one command (on a login node, after the first grid):
#
#     bash hpc/run_clustering_grid_ext.sh
#
# 1. loads the python3 module and checks the .venv made by hpc/run_clustering_grid.sh
# 2. checks the input data
# 3. submits the extension array (hpc/kmeans_grid_ext.sh: k = 1500, 2000, 3000 x 5 seeds, binary, 15 tasks)
#    and a summary of all runs (hpc/kmeans_grid_ext_summary.sh) that starts when the array has ended.
#
# Nothing existing is overwritten: new runs get new names in data/clustering/grid/runs/, finished runs are
# skipped, and the summary goes to data/clustering/grid/summary_ext/ (the first one stays in .../summary/).
# One e-mail when everything is done. Another address: NOTIFY_EMAIL=you@dtu.dk bash hpc/run_clustering_grid_ext.sh
set -euo pipefail
trap 'echo "run_clustering_grid_ext.sh stopped at line $LINENO (exit code $?)" >&2' ERR
cd "$(dirname "$0")/.."
NOTIFY_EMAIL="${NOTIFY_EMAIL:-s224343@dtu.dk}"

# 1. Python environment (made by hpc/run_clustering_grid.sh)
if command -v module >/dev/null 2>&1; then
    set +u   # module scripts use unset variables
    module load "${PYTHON_MODULE:-python3}" || true
    set -u
fi
unset PYTHONPATH   # see hpc/run_clustering_grid.sh
.venv/bin/python -c "import numpy, scipy, sklearn, pandas, pyarrow, matplotlib" 2>/dev/null || {
    echo "No working .venv: run  bash hpc/run_clustering_grid.sh  once first (it creates it)."; exit 1; }
echo "Python environment ok: $(.venv/bin/python --version)"

# 2. Input data
for f in data/filtered_100_10.npz data/song_meta.parquet; do
    [ -f "$f" ] || { echo "missing: $f (copy it as described in hpc/run_clustering_grid.sh)"; exit 1; }
done

# 3. Submit
mkdir -p hpc/logs data/clustering/grid/runs
echo "Finished extension runs so far: $(find data/clustering/grid/runs \( -name "k1500_binary_s*.json" -o -name "k2000_binary_s*.json" -o -name "k3000_binary_s*.json" \) | wc -l) / 15"

grid_job=$(bsub < hpc/kmeans_grid_ext.sh | sed -n 's/^Job <\([0-9]*\)>.*/\1/p')
[ -n "$grid_job" ] || { echo "Submitting the extension failed"; exit 1; }
summary_job=$(bsub -w "ended(${grid_job})" -N -u "$NOTIFY_EMAIL" < hpc/kmeans_grid_ext_summary.sh \
              | sed -n 's/^Job <\([0-9]*\)>.*/\1/p')
[ -n "$summary_job" ] || { echo "Submitting the summary job failed (the extension $grid_job is running)"; exit 1; }

cat <<EOF
Submitted extension array $grid_job  (15 tasks: k = 1500, 2000, 3000 x 5 seeds, 72 GB each)
Submitted summary job     $summary_job (all runs, k = 50 ... 3000; starts when the extension has ended)
E-mail to $NOTIFY_EMAIL when everything is done

Follow progress:   bjobs -A $grid_job
Logs:              hpc/logs/kmeans_ext_${grid_job}_<task>.out
Copy results back (on your laptop, from the repository root):
    scp -r ${USER}@transfer.gbar.dtu.dk:$(pwd)/data/clustering/grid/summary_ext data/clustering/grid/
EOF
