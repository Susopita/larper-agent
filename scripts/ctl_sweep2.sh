#!/bin/bash
# Barrido del controlador en TODAS las pistas para especialización por pista.
# Uso: ctl_sweep2.sh <seed>   (lanza 12 procesos, uno por configuración)
set -u
cd /srv/dldata/repo
OUT=/srv/dldata/speed/ctl_sweep2; mkdir -p $OUT
ALL="${TRACKS_OVERRIDE:-abyss black_forest candela_city cocoa_temple cornfield_crossing fortmagma gran_paradiso_island hacienda lighthouse mines minigolf olivermath ravenbridge_mansion sandtrack scotland snowmountain snowtuxpeak stk_enterprise volcano_island xr591 zengarden}"
for g in 1.5 2.0 2.5; do for da in 0.8 1.0; do for lps in 0.55 0.75; do
  name="g${g}_da${da}_lps${lps}_s$1${SUFFIX:-}"
  OMP_NUM_THREADS=1 PYTHONPATH=. setsid nohup /data/stk/venv/bin/python scripts/expert_race.py \
    --tracks $ALL --laps 3 --seed $1 --max-seconds 400 --out $OUT/$name.json \
    --set steer_sign=-1 lookahead_base=6 lookahead_per_speed=$lps steer_gain=$g drift_angle=$da item_seek=true \
    > $OUT/$name.log 2>&1 < /dev/null &
done; done; done
