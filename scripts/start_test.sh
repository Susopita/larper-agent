#!/bin/bash
# ¿Acelerar en la cuenta regresiva penaliza? Experto con start_hold = N pasos sin acelerar.
cd /srv/dldata/repo
OUT=/srv/dldata/speed/start_test; mkdir -p $OUT
B="steer_sign=-1 lookahead_base=6 lookahead_per_speed=0.75 steer_gain=2.0 drift_angle=1.0 item_seek=true"
for h in 0 24 48 60 72 84; do for seed in 11 22; do
  OMP_NUM_THREADS=1 PYTHONPATH=. setsid nohup /data/stk/venv/bin/python scripts/expert_race.py \
    --tracks lighthouse candela_city cocoa_temple hacienda scotland abyss --laps 1 --seed $seed --max-seconds 200 \
    --out $OUT/h${h}_s$seed.json --set $B start_hold=$h > $OUT/h${h}_s$seed.log 2>&1 < /dev/null &
done; done
