#!/bin/bash
# One task of the spherical k-means grid on the project dataset (60 tasks: 12 k x 5 seeds, binary weighting).
# Submitted twice by hpc/run_clustering_grid.sh, which sets the job name, memory and time limit:
# tasks 1-45 (k <= 1000) with 24 GB and tasks 46-60 (k = 1500-3000) with 72 GB.
# Task list: python scripts/run_kmeans_grid.py --list
#BSUB -q hpc
#BSUB -n 4
#BSUB -oo hpc/logs/kmeans_%J_%I.out
#BSUB -eo hpc/logs/kmeans_%J_%I.err

set -eo pipefail
cd "$LS_SUBCWD"
unset PYTHONPATH   # the python3 module's PYTHONPATH would mix its packages into the venv
export OMP_NUM_THREADS=$LSB_DJOB_NUMPROC OPENBLAS_NUM_THREADS=$LSB_DJOB_NUMPROC MKL_NUM_THREADS=$LSB_DJOB_NUMPROC

echo "LSB_JOBINDEX=$LSB_JOBINDEX on $(hostname), $LSB_DJOB_NUMPROC cores"
.venv/bin/python scripts/run_kmeans_grid.py --task "$LSB_JOBINDEX"
