#!/bin/bash
# Evaluación amplia: 20 pistas (todas menos mines, que tumba el motor), 3 vueltas, 20 karts Hard.
# Uso: eval_wide.sh <modelo.pt> <nombre> <seed> [args extra de eval_suite]
set -u
m=$1; name=$2; seed=$3; shift 3
cd /srv/dldata/repo
T="abyss black_forest candela_city cocoa_temple cornfield_crossing fortmagma gran_paradiso_island hacienda lighthouse minigolf olivermath ravenbridge_mansion sandtrack scotland snowmountain snowtuxpeak stk_enterprise volcano_island xr591 zengarden"
PYTHONPATH=. /data/stk/venv/bin/python scripts/eval_suite.py --waypoint-model $m --seed $seed \
  --out /srv/dldata/speed/$name --tracks $T --laps 3 --num-karts 20 --max-seconds 600 \
  --gauge-threshold 15 --stuck-frames 72 --rescue-cooldown 72 --start-grace 240 "$@" > /srv/dldata/speed/$name.log 2>&1
