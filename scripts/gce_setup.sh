#!/usr/bin/env bash
# One-time setup of the GCE L4 box: venv, repo, models, LongMemEval data.
set -euxo pipefail
cd ~
rm -rf ~/venv
command -v ~/.local/bin/uv || curl -LsSf https://astral.sh/uv/install.sh | sh
~/.local/bin/uv venv --python 3.12 ~/venv
~/.local/bin/uv pip install --python ~/venv/bin/python vllm openai numpy pytest "huggingface_hub[cli]"
[ -d ~/sja ] || git clone -q -b progress-2026-12-12 https://github.com/snehassan/self-judging-agent.git ~/sja
mkdir -p ~/models ~/lme
~/venv/bin/hf download Qwen/Qwen3-8B-AWQ --local-dir ~/models/qwen3-8b-awq
~/venv/bin/hf download Qwen/Qwen3-Embedding-0.6B --local-dir ~/models/qwen3-emb
~/venv/bin/hf download xiaowu0162/longmemeval-cleaned longmemeval_s_cleaned.json longmemeval_oracle.json --repo-type dataset --local-dir ~/lme
~/venv/bin/python -c "import vllm; print('vllm', vllm.__version__)"
echo SETUP_DONE
