#!/bin/bash
# Entrena un alumno con una config del barrido y luego lo evalúa a 3 vueltas.
# Uso: sweep_job.sh <nombre> [args extra de stk_rl.distill]
set -u
name=$1; shift
REPO=/srv/dldata/repo; PY=/data/stk/venv/bin/python
cd $REPO
dirs="/srv/dldata/expert/data_v2 $(ls -d /srv/dldata/expert/dagger_r* | tr '\n' ' ')"
PYTHONPATH=$REPO $PY -m stk_rl.distill --data $dirs --init /srv/dldata/pretrained/student_d4.pt \
  --output /srv/dldata/pretrained/$name.pt --steps 10000 --lr 2e-4 --eval-every 1000 \
  --holdout-tracks zengarden --cache /data/stk/distill_cache2 "$@" \
  > /srv/dldata/expert/logs/$name.log 2>&1 || exit 1
PYTHONPATH=$REPO $PY scripts/eval_suite.py --pretrained-state /srv/dldata/pretrained/$name.pt \
  --out /srv/dldata/speed/${name}_3laps --tracks lighthouse candela_city cocoa_temple zengarden \
  --laps 3 --num-karts 20 --max-seconds 600 --periodic-rescue 0 --stuck-mode gauge \
  --stuck-frames 24 --rescue-cooldown 72 --start-grace 72 --steer-mode mean --allow-drift-brake \
  > /srv/dldata/speed/${name}_3laps.log 2>&1
