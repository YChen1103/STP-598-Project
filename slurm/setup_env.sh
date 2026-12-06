#!/bin/bash
# One-time setup on a sol login node: conda env + Chronos-2 weights in scratch.
set -e
module load mamba/latest
if ! conda env list | grep -q '^stp598 '; then
  mamba create -y -n stp598 python=3.11
fi
eval "$(mamba shell hook --shell bash)"  # module has no `activate`; `source activate` hit ~/miniconda3 and silently stayed on base py3.14
mamba activate stp598
export PYTHONNOUSERSITE=1          # keep ~/.local site-packages out
pip install -r requirements.txt
mkdir -p /scratch/$USER/hf_cache
export HF_HOME=/scratch/$USER/hf_cache
python -c "from huggingface_hub import snapshot_download; print(snapshot_download('amazon/chronos-2'))"
python -c "import torch, chronos; print('torch', torch.__version__, 'cuda build', torch.version.cuda)"
