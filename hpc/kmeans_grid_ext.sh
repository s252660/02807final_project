#!/bin/bash
# Extension of the k-means grid to larger k: k = 1500, 2000, 3000 x 5 seeds, binary weighting (15 tasks).
# Submitted by hpc/run_clustering_grid_ext.sh. Writes new runs next to the existing ones in
# data/clustering/grid/runs/ (k1500_binary_s0, ...); existing runs are never recomputed or overwritten.
# Memory: the dense centroids are 11.5 GB at k = 3000 and the update step holds several copies (peak ~50 GB).
#BSUB -J kmeans_grid_ext[1-15]
#BSUB -q hpc
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=18GB]"
#BSUB -W 04:00
#BSUB -oo hpc/logs/kmeans_ext_%J_%I.out
#BSUB -eo hpc/logs/kmeans_ext_%J_%I.err

set -eo pipefail
cd "$LS_SUBCWD"
unset PYTHONPATH   # the python3 module's PYTHONPATH would mix its packages into the venv
export OMP_NUM_THREADS=$LSB_DJOB_NUMPROC OPENBLAS_NUM_THREADS=$LSB_DJOB_NUMPROC MKL_NUM_THREADS=$LSB_DJOB_NUMPROC

KS=(1500 2000 3000)
i=$((LSB_JOBINDEX - 1))
K=${KS[$((i / 5))]}
SEED=$((i % 5))
echo "LSB_JOBINDEX=$LSB_JOBINDEX: k=$K seed=$SEED on $(hostname), $LSB_DJOB_NUMPROC cores"
.venv/bin/python scripts/run_kmeans_grid.py --k "$K" --seed "$SEED" --weighting binary
