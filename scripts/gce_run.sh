#!/usr/bin/env bash
# All runs, one design and question set at a time, so a crash loses at most one run.
set -uo pipefail
cd ~/sja
export TOKENIZER_PATH=~/models/qwen3-8b-awq QWEN_PORTS=8000 EMBED_PORT=8006
P=~/venv/bin/python
for probes in original reworded; do
  for d in d5am d5amj d5amjl d5ae d5ah d5ame full fullj; do
    [ -f ~/done/$d.$probes ] && continue
    echo "== $(date -u +%H:%M) $d $probes"
    $P -m bench.evaluate $d --probes $probes --workers 16 > ~/logs/$d.$probes.log 2>&1 && mkdir -p ~/done && touch ~/done/$d.$probes
    tail -n 3 ~/logs/$d.$probes.log
  done
done
if [ ! -f ~/done/lme ]; then
  echo "== $(date -u +%H:%M) lme"
  $P -m bench.lme eval --data ~/lme/longmemeval_s_cleaned.json --oracle ~/lme/longmemeval_oracle.json \
    --designs d5a d5am d5ae d5ah d5ame --workers 16 > ~/logs/lme.log 2>&1 && touch ~/done/lme
  tail -n 30 ~/logs/lme.log
fi
echo ALL_DONE
