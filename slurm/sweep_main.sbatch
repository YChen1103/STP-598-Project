#!/bin/bash
#SBATCH -J stp598-main
#SBATCH -p public
#SBATCH -q public
#SBATCH -G 1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 0-04:00:00
#SBATCH --array=0-3
#SBATCH -o logs/%x-%A_%a.out
# Main sweep in 4 shards; finished runs are skipped on resubmission.
# After all shards finish: python scripts/aggregate.py results/main
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh
python scripts/run_sweep.py --config configs/sweep_main.yaml --device cuda \
  --shard "$SLURM_ARRAY_TASK_ID" --num-shards 4
