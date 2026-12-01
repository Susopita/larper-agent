#!/bin/bash
cd /srv/dldata/repo
OUT=/srv/dldata/speed/item_test; mkdir -p $OUT
B="steer_sign=-1 lookahead_base=6 lookahead_per_speed=0.55 steer_gain=1.5 drift_angle=0.55"
for seek in false true; do for seed in 11 22; do
  OMP_NUM_THREADS=1 PYTHONPATH=. setsid nohup /data/stk/venv/bin/python scripts/expert_race.py \
    --tracks lighthouse candela_city cocoa_temple zengarden scotland hacienda --laps 3 --seed $seed \
    --max-seconds 400 --out $OUT/seek_${seek}_s$seed.json --set $B item_seek=$seek \
    > $OUT/seek_${seek}_s$seed.log 2>&1 < /dev/null &
done; done
