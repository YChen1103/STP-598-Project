#!/bin/bash
# Run a sweep on the current node as N parallel shards in the background.
# Each shard is one process with STP_THREADS BLAS threads; all shards share the GPU.
#   bash scripts/launch_local.sh configs/sweep_main.yaml            # 20 shards x 1 thread, cuda
#   bash scripts/launch_local.sh configs/sweep_main.yaml 12 1 cuda [extra run_sweep.py args]
# Progress:  python scripts/run_sweep.py --config <config> --status
# Stop:      kill $(cat logs/<name>.pids)
set -euo pipefail
cd "$(dirname "$0")/.."
CONFIG=$1
NSHARDS=${2:-20}
export STP_THREADS=${3:-1}
DEVICE=${4:-cuda}
EXTRA=("${@:5}")
source slurm/env.sh
NAME=$(python -c "import yaml; print(yaml.safe_load(open('$CONFIG'))['name'])")
mkdir -p logs
rm -f "logs/$NAME.pids"
for i in $(seq 0 $((NSHARDS - 1))); do
  setsid nohup python scripts/run_sweep.py --config "$CONFIG" --device "$DEVICE" \
    --shard "$i" --num-shards "$NSHARDS" "${EXTRA[@]}" > "logs/$NAME-shard$i.log" 2>&1 < /dev/null &
  echo $! >> "logs/$NAME.pids"
done
echo "started $NSHARDS shards x $STP_THREADS thread(s) on $(hostname); pids in logs/$NAME.pids"
