#!/bin/bash
# Barrido del controlador del experto (mismas reglas que WaypointLarper).
# Uso: ctl_sweep.sh <indice_inicio> <indice_fin>   (configs en orden fijo)
set -u
cd /srv/dldata/repo
OUT=/srv/dldata/speed/ctl_sweep; mkdir -p $OUT
i=0
for g in 1.5 2.0 2.5; do for da in 0.4 0.55 0.8; do for lps in 0.55 0.75; do
  if [ $i -ge $1 ] && [ $i -lt $2 ]; then
    name="g${g}_da${da}_lps${lps}"
    OMP_NUM_THREADS=1 PYTHONPATH=. setsid nohup /data/stk/venv/bin/python scripts/expert_race.py \
      --tracks lighthouse candela_city cocoa_temple zengarden scotland hacienda --laps 3 \
      --max-seconds 400 --out $OUT/$name.json \
      --set steer_sign=-1 lookahead_base=6 lookahead_per_speed=$lps steer_gain=$g drift_angle=$da \
      > $OUT/$name.log 2>&1 < /dev/null &
  fi
  i=$((i+1))
done; done; done
