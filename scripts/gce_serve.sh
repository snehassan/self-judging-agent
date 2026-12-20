#!/usr/bin/env bash
# Two servers on the one L4: Qwen3-8B (24k context, port 8000) and the embedding model (port 8006).
set -euo pipefail
V=~/venv/bin
tmux kill-session -t qwen 2>/dev/null || true
tmux kill-session -t emb 2>/dev/null || true
tmux new -d -s qwen "$V/vllm serve ~/models/qwen3-8b-awq --served-model-name qwen3-8b --host 127.0.0.1 --port 8000 --gpu-memory-utilization 0.72 --max-model-len 24576 > ~/qwen.log 2>&1"
# wait for qwen to claim its memory before starting the second server
until curl -sf localhost:8000/v1/models >/dev/null; do sleep 10; done
tmux new -d -s emb "$V/vllm serve ~/models/qwen3-emb --served-model-name embed --host 127.0.0.1 --port 8006 --gpu-memory-utilization 0.18 --max-model-len 8192 $EMB_FLAGS > ~/emb.log 2>&1"
until curl -sf localhost:8006/v1/models >/dev/null; do sleep 10; done
echo SERVERS_UP
