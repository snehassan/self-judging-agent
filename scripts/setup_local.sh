#!/usr/bin/env bash
# Restore the local-disk vLLM setup on an xulab GPU box if /local/tmp was wiped.
# Run ON the cluster. Needs internet only if the venv must be rebuilt.
set -euo pipefail

SCRATCH=/shared/scratch/0/home/c_snehah
LOCAL=/local/tmp/c_snehah
mkdir -p "$LOCAL" && chmod 700 "$LOCAL"

if [ ! -x "$LOCAL/venv/bin/python" ]; then
  UV_CACHE_DIR="$SCRATCH/uv_cache" "$SCRATCH/bin/uv" venv "$LOCAL/venv" --python 3.10
  UV_CACHE_DIR="$SCRATCH/uv_cache" UV_HTTP_TIMEOUT=300 \
    "$SCRATCH/bin/uv" pip install --python "$LOCAL/venv/bin/python" vllm==0.8.5
fi

if [ ! -f "$LOCAL/qwen3-8b-awq/config.json" ]; then
  cp -rL "$SCRATCH"/hf_cache/hub/models--Qwen--Qwen3-8B-AWQ/snapshots/*/ "$LOCAL/qwen3-8b-awq"
fi
echo "local setup OK"
