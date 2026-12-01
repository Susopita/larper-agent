#!/bin/bash
# Capa Media v2: espera wp_med2, junta datos en pc07, entrena med_b y lo evalúa. Corre en pc01.
K="-i /home/trainer/.ssh/labcluster -o BatchMode=yes"
R=/srv/dldata/repo/scripts; P=/srv/dldata/pretrained
LOG() { echo "[med_b $(date +%H:%M:%S)] $*"; }
while true; do
  n=0; for ip in 11 12 13 14 15 16 17; do c=$(ssh -n $K trainer@192.168.1.$ip "pgrep -fc '^/data/stk/venv/bin/python scripts/expert_collect.py'; true" 2>/dev/null | head -1); n=$((n + ${c:-0})); done
  [ "$n" -le 2 ] && break; sleep 20
done
LOG "recolección lista"
ssh -n $K trainer@192.168.1.17 "bash $R/fetch_data.sh wp_med2; bash $R/fetch_data.sh spec_ensayo; bash $R/fetch_data.sh spec_ensayo2"
ssh -n $K trainer@192.168.1.17 "ulimit -n 65536; cd /srv/dldata/repo && PYTHONPATH=. /data/stk/venv/bin/python -m stk_rl.train_waypoints \
  --data /srv/dldata/expert/wp_v3 --focus-data /data/stk/datasets/wp_med1 /data/stk/datasets/wp_med2 /data/stk/datasets/spec_ensayo /data/stk/datasets/spec_ensayo2 \
  --focus-frac 0.6 --output $P/med_b.pt --steps 8000 --eval-every 1000 --lr 1.5e-4 --width 96 --extra-heads --width-head \
  --strong-aug --init $P/med_a.pt --holdout-tracks --cache /data/stk/wp_cache > /srv/dldata/expert/logs/med_b.log 2>&1"
LOG "med_b entrenado"
M="--expert-set steer_gain=2.0 drift_angle=1.0 lookahead_per_speed=0.75 cut=0.3"
ssh -n $K trainer@192.168.1.12 "setsid nohup bash $R/eval_wp.sh $P/med_b.pt MED2_med_b_s1234 $M --difficulty 1 --seed 1234 > /dev/null 2>&1 < /dev/null &"
ssh -n $K trainer@192.168.1.14 "setsid nohup bash $R/eval_wp.sh $P/med_b.pt MED2_med_b_s777 $M --difficulty 1 --seed 777 > /dev/null 2>&1 < /dev/null &"
LOG "evaluando med_b"
