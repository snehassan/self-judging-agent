#!/usr/bin/env bash
set -uo pipefail
cd ~/sja
export TOKENIZER_PATH=~/models/qwen3-8b-awq QWEN_PORTS=8000 EMBED_PORT=8006
P=~/venv/bin/python
for probes in original reworded; do
  for d in d5amjt fulljt; do
    [ -f ~/done/$d.$probes ] && continue
    echo "== $(date -u +%H:%M) $d $probes"
    $P -m bench.evaluate $d --probes $probes --workers 16 > ~/logs/$d.$probes.log 2>&1 && touch ~/done/$d.$probes
    tail -n 3 ~/logs/$d.$probes.log
  done
done
echo ALL_DONE
