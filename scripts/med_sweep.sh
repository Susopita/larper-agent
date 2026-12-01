#!/bin/bash
# Barrido del controlador del experto en dificultad MEDIA (10 pistas).
# Uso: med_sweep.sh <seed> <config1> [config2 ...]   config = nombre:k=v,k=v
set -u
cd /srv/dldata/repo
OUT=/srv/dldata/speed/med_sweep; mkdir -p $OUT
seed=$1; shift
T="lighthouse candela_city cocoa_temple zengarden scotland hacienda abyss xr591 minigolf snowtuxpeak"
B="steer_sign=-1 lookahead_base=6 item_seek=true item_lateral_frac=1.0 item_max_ahead=35"
for spec in "$@"; do
  name=${spec%%:*}; kv=${spec#*:}
  OMP_NUM_THREADS=1 PYTHONPATH=. setsid nohup /data/stk/venv/bin/python scripts/expert_race.py \
    --tracks $T --laps 3 --seed $seed --difficulty 1 --max-seconds 450 \
    --out $OUT/${name}_s$seed.json --set $B ${kv//,/ } > $OUT/${name}_s$seed.log 2>&1 < /dev/null &
done
