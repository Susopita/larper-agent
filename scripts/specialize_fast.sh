#!/bin/bash
# =============================================================================
# specialize_fast.sh - Especialización ultrarrápida (~7 min) para rutas 4-6 (Hard).
#   bash scripts/specialize_fast.sh <pista> <nombre> [modelo_base] [pasos]
# Corre en pc01. Deja el modelo en /srv/dldata/pretrained/<nombre>_spec.pt y la
# decisión (validación offline, sin carreras) en <nombre>_fast.json.
# =============================================================================
set -u
TRACK=$1; NAME=$2; BASE=${3:-/srv/dldata/pretrained/final_b.pt}; STEPS=${4:-1000}; PROCS=${PROCS:-6}
K="-i /home/trainer/.ssh/labcluster -o BatchMode=yes"
R=/srv/dldata/repo/scripts; P=/srv/dldata/pretrained
NODES="11 12 13 14 15 16 17"; TRAIN=${TRAIN:-17}; DS=spec_$NAME
LOG() { echo "[fast $(date +%H:%M:%S)] $*"; }
run() { ssh -n $K trainer@192.168.1.$1 "$2"; }
LOG "pista=$TRACK base=$BASE pasos=$STEPS"
CTL="lookahead_base=6 lookahead_per_speed=0.75 steer_gain=2.0 drift_angle=1.0 cut=0.5 item_seek=true item_lateral_frac=1.0 item_max_ahead=35"
COMMON="--laps 2 --num-karts 20 --difficulty 2 --tracks $TRACK --max-seconds 150 --noise-prob 0.03 --set $CTL"
i=0
for ip in $NODES; do
  i=$((i+1))
  run $ip "bash $R/launch_collect_local.sh $DS $((998000 + i*100)) $PROCS 1 $COMMON" > /dev/null &
done
run 16 "bash $R/launch_collect_local.sh ${DS}_val 999900 6 1 $COMMON" > /dev/null &
wait
sleep 20
while true; do
  n=0; for ip in $NODES; do c=$(run $ip "pgrep -fc '^/data/stk/venv/bin/python scripts/expert_collect.py'; true" 2>/dev/null | head -1); n=$((n + ${c:-0})); done
  [ "$n" -le 4 ] && break; sleep 10
done
LOG "datos listos"
run $TRAIN "bash $R/fetch_data.sh $DS" &
run $TRAIN "bash $R/fetch_data.sh ${DS}_val 16" &
wait
run $TRAIN "ulimit -n 65536; cd /srv/dldata/repo && PYTHONPATH=. /data/stk/venv/bin/python -m stk_rl.train_waypoints \
  --data /srv/gfs/expert/wp_v3 --focus-data /data/stk/datasets/$DS --focus-frac 0.5 --output $P/${NAME}_spec.pt \
  --steps $STEPS --eval-every 500 --lr 1.5e-4 --width 96 --extra-heads --width-head --strong-aug --init $BASE \
  --holdout-tracks --cache /data/stk/wp_cache > /srv/dldata/expert/logs/${NAME}_spec.log 2>&1"
LOG "entrenado"
run $TRAIN "cd /srv/dldata/repo && PYTHONPATH=. /data/stk/venv/bin/python scripts/val_compare.py --val /data/stk/datasets/${DS}_val \
  --models $BASE $P/${NAME}_spec.pt 2>/dev/null" > $P/${NAME}_fast.json
cat $P/${NAME}_fast.json
LOG "LISTO"
