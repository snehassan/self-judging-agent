#!/usr/bin/env bash
# Step 2 of loss_study/KEYS_PLAN.md: full answers, after the retrieval check has finished.
set -uo pipefail
until grep -q '^EXIT' ~/run.log; do sleep 5; done
grep -q '^EXIT 0' ~/run.log || { echo "retrieval check failed"; echo "EXIT 1"; exit 1; }
cd ~/sja
export TOKENIZER_PATH=~/models/qwen3-8b-awq QWEN_PORTS=8000 EMBED_PORT=8006 KEYS_CACHE=~/keys
bad=0
for probes in reworded original; do
  for d in d5ame d5amen d5ameq; do
    ~/venv/bin/python -m bench.evaluate $d --probes $probes --workers 16 > ~/ans_$d.$probes.log 2>&1 || bad=1
    echo "== $(date -u +%H:%M) $d $probes: $(grep -E '^all items|^  fact ' ~/ans_$d.$probes.log | tr -s ' ' | tr '\n' ';')"
  done
done
echo "EXIT $bad"
