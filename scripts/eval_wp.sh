#!/bin/bash
# Evalúa un WaypointNet a 3 vueltas en 6 pistas (4 conocidas + scotland/hacienda).
# Uso: eval_wp.sh <modelo.pt> <nombre> [args extra de eval_suite]
set -u
m=$1; name=$2; shift 2
cd /srv/dldata/repo
PYTHONPATH=. /data/stk/venv/bin/python scripts/eval_suite.py --waypoint-model $m \
  --out /srv/dldata/speed/$name --tracks lighthouse candela_city cocoa_temple zengarden scotland hacienda \
  --laps 3 --num-karts 20 --max-seconds 600 --gauge-threshold 15 --stuck-frames 72 --rescue-cooldown 72 --start-grace 240 "$@" \
  > /srv/dldata/speed/$name.log 2>&1
