#!/usr/bin/env bash
# Search-key experiment on a fresh L4 machine: setup, servers, retrieval check. See loss_study/KEYS_PLAN.md.
set -euxo pipefail
cd ~
curl -LsSf https://astral.sh/uv/install.sh | sh
~/.local/bin/uv venv --python 3.12 ~/venv
~/.local/bin/uv pip install -q --python ~/venv/bin/python vllm openai numpy pytest "huggingface_hub[cli]"
mkdir -p ~/models
~/venv/bin/hf download Qwen/Qwen3-8B-AWQ --local-dir ~/models/qwen3-8b-awq > /dev/null &
~/venv/bin/hf download Qwen/Qwen3-Embedding-0.6B --local-dir ~/models/qwen3-emb > /dev/null &
wait
echo SETUP_DONE
EMB_FLAGS="${EMB_FLAGS:---runner pooling}" bash ~/sja/scripts/gce_serve.sh
cd ~/sja
export TOKENIZER_PATH=~/models/qwen3-8b-awq QWEN_PORTS=8000 EMBED_PORT=8006 KEYS_CACHE=~/keys
mkdir -p results
~/venv/bin/python -m bench.found d5ame d5amen d5ameq --probes reworded --out results/found.jsonl
~/venv/bin/python -m bench.found d5ame d5amen d5ameq --probes original --out results/found.jsonl
echo FOUND_DONE
