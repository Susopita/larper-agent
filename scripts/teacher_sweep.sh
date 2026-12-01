#!/bin/bash
# Barrido para acelerar al experto: corte de curva (línea de carrera) y nitro.
# Uso: teacher_sweep.sh <seed> <config1> [config2 ...]   config = nombre:k=v,k=v
set -u
cd /srv/dldata/repo
OUT=/srv/dldata/speed/teacher_sweep; mkdir -p $OUT
seed=$1; shift
T="abyss black_forest candela_city cocoa_temple cornfield_crossing fortmagma gran_paradiso_island hacienda lighthouse minigolf olivermath ravenbridge_mansion sandtrack scotland snowmountain snowtuxpeak stk_enterprise volcano_island xr591 zengarden"
B="steer_sign=-1 lookahead_base=6 lookahead_per_speed=0.75 steer_gain=2.0 drift_angle=1.0 item_seek=true"
for spec in "$@"; do
  name=${spec%%:*}; kv=${spec#*:}
  OMP_NUM_THREADS=1 PYTHONPATH=. setsid nohup /data/stk/venv/bin/python scripts/expert_race.py \
    --tracks $T --laps 3 --seed $seed --max-seconds 400 --out $OUT/${name}_s$seed.json \
    --set $B ${kv//,/ } > $OUT/${name}_s$seed.log 2>&1 < /dev/null &
done
