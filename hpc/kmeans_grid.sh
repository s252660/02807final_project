#!/bin/bash
# One task of the spherical k-means grid (90 tasks: 9 k x 2 weightings x 5 seeds).
# Submitted by hpc/run_clustering_grid.sh; see scripts/run_kmeans_grid.py --list for the task order.
#BSUB -J kmeans_grid[1-90]%30
#BSUB -q hpc
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=6GB]"
#BSUB -W 02:00
#BSUB -oo hpc/logs/kmeans_%J_%I.out
#BSUB -eo hpc/logs/kmeans_%J_%I.err

set -eo pipefail
cd "$LS_SUBCWD"
unset PYTHONPATH   # the python3 module's PYTHONPATH would mix its packages into the venv
export OMP_NUM_THREADS=$LSB_DJOB_NUMPROC OPENBLAS_NUM_THREADS=$LSB_DJOB_NUMPROC MKL_NUM_THREADS=$LSB_DJOB_NUMPROC

echo "LSB_JOBINDEX=$LSB_JOBINDEX on $(hostname), $LSB_DJOB_NUMPROC cores"
.venv/bin/python scripts/run_kmeans_grid.py --task "$LSB_JOBINDEX"
