#!/bin/bash
# Barrido del controlador del experto en hacienda y scotland contra bots EASY.
# Uso: easy_sweep.sh <seed> <config1> [config2 ...]   config = nombre:k=v,k=v
set -u
cd /srv/dldata/repo
OUT=/srv/dldata/speed/easy_sweep; mkdir -p $OUT
seed=$1; shift
B="steer_sign=-1 lookahead_base=6 item_seek=true"
for spec in "$@"; do
  name=${spec%%:*}; kv=${spec#*:}
  OMP_NUM_THREADS=1 PYTHONPATH=. setsid nohup /data/stk/venv/bin/python scripts/expert_race.py \
    --tracks hacienda scotland --laps 3 --seed $seed --difficulty 0 --max-seconds 400 \
    --out $OUT/${name}_s$seed.json --set $B ${kv//,/ } > $OUT/${name}_s$seed.log 2>&1 < /dev/null &
done
