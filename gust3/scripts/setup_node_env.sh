#!/bin/bash
# Install the tokenizer's Python packages into the GUST-3 venv on the H200 node.
# Writes only under /opt/dlami/nvme/gust3 (spec section 13). Run on the node:
#   bash /opt/dlami/nvme/gust3/code/scripts/setup_node_env.sh
set -euo pipefail
G=/opt/dlami/nvme/gust3
export UV_CACHE_DIR=$G/uv_cache
export UV_PYTHON_INSTALL_DIR=$G/uv_python
export TMPDIR=$G/tmp
mkdir -p "$UV_CACHE_DIR" "$TMPDIR"
UV=~/.local/bin/uv
# GPUs 0-2 belong to another project; keep JAX off them during the check below
export CUDA_VISIBLE_DEVICES=3
$UV pip install --python $G/venv/bin/python 'jax[cuda13]' equinox optax matplotlib pytest wandb
$UV pip install --python $G/venv/bin/python -e $G/code
$G/venv/bin/python -c "import jax, equinox, optax; print(jax.__version__, equinox.__version__, optax.__version__, jax.devices())"
