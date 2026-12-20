#!/usr/bin/env bash
# Create the GPU environment used for the open-weight runs (vLLM + project requirements).
#   ENV=~/envs/pqa bash scripts/setup_vllm_env.sh
# Needs conda (set CONDA_SH if conda.sh is elsewhere). The report's runs used vLLM 0.35.0.
set -euo pipefail
ENV=${ENV:-$HOME/envs/pqa}
CONDA_SH=${CONDA_SH:-/opt/miniforge3/etc/profile.d/conda.sh}
source "$CONDA_SH"
conda create -y -q -p "$ENV" python=3.12
"$ENV/bin/pip" install -q uv
"$ENV/bin/uv" pip install --python "$ENV/bin/python" vllm
"$ENV/bin/uv" pip install --python "$ENV/bin/python" -r requirements.txt pytest
"$ENV/bin/python" -c "import vllm, torch, transformers, sentence_transformers; print('vllm', vllm.__version__, 'torch', torch.__version__, 'cuda', torch.version.cuda, 'transformers', transformers.__version__, 'st', sentence_transformers.__version__)"
