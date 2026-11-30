#!/bin/bash
# Summary of the whole grid including the extension (k = 50 ... 3000), written to a separate folder
# (data/clustering/grid/summary_ext/) so the first summary (data/clustering/grid/summary/) stays untouched.
# Submitted by hpc/run_clustering_grid_ext.sh with -N -u <email>: one e-mail when everything is done.
#BSUB -J kmeans_summary_ext
#BSUB -q hpc
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=4GB]"
#BSUB -W 01:00
#BSUB -oo hpc/logs/kmeans_summary_ext_%J.out
#BSUB -eo hpc/logs/kmeans_summary_ext_%J.err

set -eo pipefail
cd "$LS_SUBCWD"
unset PYTHONPATH   # the python3 module's PYTHONPATH would mix its packages into the venv
export OMP_NUM_THREADS=$LSB_DJOB_NUMPROC OPENBLAS_NUM_THREADS=$LSB_DJOB_NUMPROC MKL_NUM_THREADS=$LSB_DJOB_NUMPROC

echo "finished grid runs: $(find data/clustering/grid/runs -name "*.json" | wc -l) (90 first grid + 15 extension)"
.venv/bin/python scripts/summarize_kmeans_grid.py --out data/clustering/grid/summary_ext
