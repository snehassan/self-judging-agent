#!/usr/bin/env bash
# Start a vLLM server on an xulab GPU box. Run this ON the cluster:
#   bash scripts/serve_cluster.sh <gpu_index> [model_dir] [port] [mem_fraction] [max_len] [served_name]
# Run `nvidia-smi` first and pick a GPU with free memory; the GPUs are shared.
#
# Everything runs from the box's local disk (/local/tmp), not the shared NFS
# scratch: importing vLLM from NFS can hang for many minutes.
# /local/tmp can be wiped at any time; scripts/setup_local.sh restores it.
set -euo pipefail

LOCAL=/local/tmp/c_snehah
GPU="${1:?usage: serve_cluster.sh <gpu_index> [model_dir] [port] [mem_fraction] [max_len]}"
MODEL="${2:-$LOCAL/qwen3-8b-awq}"
PORT="${3:-8000}"
# In vLLM 0.8.5 this fraction is of the WHOLE card and memory used by other
# people's processes counts against it. On a shared card, set it to
# (others' usage + ~8 GB for us) / 24 GB, e.g. 0.95 when others use ~14 GB.
MEM="${4:-0.95}"
MAXLEN="${5:-16384}"
# The name llm.py asks for: qwen3-8b, llama-3.1-8b or gemma-3-12b (see CLUSTER_MODELS).
NAME="${6:-qwen3-8b}"
# Extra vLLM flags, e.g. "--dtype bfloat16" (Gemma 3 outputs blanks in float16).
EXTRA="${7:-}"

export HF_HUB_OFFLINE=1
export VLLM_CACHE_ROOT="$LOCAL/vllm_cache"

CUDA_VISIBLE_DEVICES="$GPU" exec "$LOCAL/venv/bin/python" -m vllm.entrypoints.openai.api_server \
  --model "$MODEL" \
  --served-model-name "$NAME" \
  --host 127.0.0.1 --port "$PORT" \
  --gpu-memory-utilization "$MEM" \
  --max-model-len "$MAXLEN" \
  --enforce-eager $EXTRA
