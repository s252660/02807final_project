#!/bin/bash
# Summary of the k-means grid: choose k, final evaluation with controls (data/clustering/grid_lyrics/summary/).
# Submitted by hpc/run_clustering_grid.sh with -N -u <email>; it starts when both grid arrays have ended.
#BSUB -J kmeans_summary
#BSUB -q hpc
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=4GB]"
#BSUB -W 01:00
#BSUB -oo hpc/logs/kmeans_summary_%J.out
#BSUB -eo hpc/logs/kmeans_summary_%J.err

set -eo pipefail
cd "$LS_SUBCWD"
unset PYTHONPATH   # the python3 module's PYTHONPATH would mix its packages into the venv
export OMP_NUM_THREADS=$LSB_DJOB_NUMPROC OPENBLAS_NUM_THREADS=$LSB_DJOB_NUMPROC MKL_NUM_THREADS=$LSB_DJOB_NUMPROC

echo "finished grid runs: $(find data/clustering/grid_lyrics/runs -name "*.json" | wc -l) / 60"
.venv/bin/python scripts/summarize_kmeans_grid.py
