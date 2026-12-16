#!/usr/bin/env bash
set -euo pipefail

# Окружение и веса размещаем вне ограниченного домашнего каталога JH.
export HF_HOME="${HF_HOME:-/tmp/nimbusdesk-hf}"
export HF_HUB_ETAG_TIMEOUT=86400
export HF_HUB_DOWNLOAD_TIMEOUT=86400
export VLLM_CACHE_ROOT=/tmp/nimbusdesk-cache/vllm
export VLLM_CONFIG_ROOT=/tmp/nimbusdesk-cache/vllm-config
export TRITON_CACHE_DIR=/tmp/nimbusdesk-cache/triton
export TORCHINDUCTOR_CACHE_DIR=/tmp/nimbusdesk-cache/torchinductor
export CUDA_CACHE_PATH=/tmp/nimbusdesk-cache/cuda
export XDG_CACHE_HOME=/tmp/nimbusdesk-cache/xdg
export VLLM_NO_USAGE_STATS=1
model="${ND_MODEL:-Qwen/Qwen3-14B}"
model_path="${ND_MODEL_PATH:-$model}"
revision="${ND_MODEL_REVISION:?Укажите зафиксированный commit модели на Hugging Face}"
exec vllm serve "$model_path" \
  --revision "$revision" \
  --served-model-name "$model" \
  --host 127.0.0.1 --port 8080 \
  --dtype bfloat16 --max-model-len 16384 \
  --max-num-seqs 8 --gpu-memory-utilization 0.85 \
  --enable-auto-tool-choice --tool-call-parser hermes \
  --generation-config vllm
