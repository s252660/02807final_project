#!/bin/bash
#BSUB -J lda_k7
#BSUB -q hpc
#BSUB -n 1
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=8GB]"
#BSUB -W 08:00
#BSUB -B
#BSUB -N
#BSUB -oo hpc/logs/%J_lda_k7.out
#BSUB -eo hpc/logs/%J_lda_k7.err

# Final model: K=7, alpha=1/7 (~0.143), beta=0.1, seed 0, default 200 sweeps.
# Output: data/lda_grid_search/k7_a0.143_b0.1_seed0/
set -eo pipefail
cd "$LS_SUBCWD"

.venv/bin/python scripts/run_lda.py 7 --alpha 1/7 --beta 0.1 --seed 0
