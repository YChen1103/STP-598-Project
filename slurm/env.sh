# Source this in every job and before running scripts on sol.
module load mamba/latest
eval "$(mamba shell hook --shell bash)"  # module has no `activate`; `source activate` hit ~/miniconda3 and silently stayed on base py3.14
mamba activate stp598
export PYTHONNOUSERSITE=1          # keep ~/.local site-packages out
export HF_HOME=/scratch/$USER/hf_cache
# BLAS threads per process. The oracle works on 400x400 matrices, where extra threads
# cost more than they save (1 thread: 1.8 s/run, 2 threads: 3.9 s/run). Parallelise
# across processes (scripts/launch_local.sh) instead. Override with STP_THREADS=k.
export STP_THREADS=${STP_THREADS:-1}
export OMP_NUM_THREADS=$STP_THREADS
export OPENBLAS_NUM_THREADS=$STP_THREADS
export MKL_NUM_THREADS=$STP_THREADS
