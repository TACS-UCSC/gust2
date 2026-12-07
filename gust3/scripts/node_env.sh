# Source before running anything on the H200 node:  source /opt/dlami/nvme/gust3/code/scripts/node_env.sh
# The node's LD_LIBRARY_PATH puts the system CUDA 13.2 libraries first; cuDNN from the venv
# then fails to load a sub-library (CUDNN_STATUS_SUBLIBRARY_LOADING_FAILED). JAX finds its
# own pip-installed CUDA libraries without it.
unset LD_LIBRARY_PATH
export G=/opt/dlami/nvme/gust3
export TMPDIR=$G/tmp
export XLA_PYTHON_CLIENT_PREALLOCATE=false
# JAX caps its GPU memory at 75% by default (~105 GB of 141); batch 128 needs ~100 GiB of
# scratch in one block. Other projects use GPUs 6-7 only (2026-11-22), so take 95% of ours.
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5}   # GPUs 6-7 belong to another project
export PATH=$G/venv/bin:$PATH
cd $G/code
# Weights & Biases: key in a private file on scratch (the ubuntu account is shared; nothing
# goes in /home/ubuntu, so no `wandb login` / ~/.netrc). Folders on scratch too.
export WANDB_DIR=$G/wandb WANDB_CONFIG_DIR=$G/wandb/config WANDB_CACHE_DIR=$G/wandb/cache
export WANDB_DATA_DIR=$G/wandb/data
if [ -r $G/.wandb_key ]; then export WANDB_API_KEY=$(cat $G/.wandb_key); fi
