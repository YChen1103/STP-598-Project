#!/bin/bash
#SBATCH -J stp598-smoke
#SBATCH -p public
#SBATCH -q public
#SBATCH -G 1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 0-00:30:00
#SBATCH -o logs/%x-%j.out
# Submit from the repo root: sbatch slurm/smoke_gpu.sbatch
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh
hostname
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
python -c "import torch; print('torch', torch.__version__, 'cuda available', torch.cuda.is_available())"
python scripts/check_oracles.py
python scripts/smoke_chronos.py --device cuda --n-stations 12 --L 512 --n-windows 100 --batch-size 1024 --out results/smoke_chronos.json
python scripts/run_sweep.py --config configs/smoke.yaml --device cuda --out results/smoke
python scripts/aggregate.py results/smoke
