#!/bin/bash
# Evaluación especializada: hacienda + scotland contra bots EASY (primeras carreras).
# Uso: eval_hs.sh <modelo.pt> <nombre> <seed> [args extra de eval_suite]
set -u
m=$1; name=$2; seed=$3; shift 3
cd /srv/dldata/repo
PYTHONPATH=. /data/stk/venv/bin/python scripts/eval_suite.py --waypoint-model $m --seed $seed \
  --out /srv/dldata/speed/$name --tracks hacienda scotland --laps 3 --num-karts 20 --difficulty 0 \
  --max-seconds 600 --gauge-threshold 15 --stuck-frames 72 --rescue-cooldown 72 --start-grace 240 "$@" \
  > /srv/dldata/speed/$name.log 2>&1
