#!/bin/bash
# Espera la recolección wp_dag4 (local en pc02/04/05/07), la junta en pc05 y pc07
# en paralelo y lanza final_c (general) y spec_c (hacienda+scotland). Corre en pc01.
K="-i /home/trainer/.ssh/labcluster -o BatchMode=yes"
LOG() { echo "[round4 $(date +%H:%M:%S)] $*"; }
while true; do
  n=0; for ip in 12 14 15 17; do n=$((n + $(ssh -n $K trainer@192.168.1.$ip "pgrep -fc '^/data/stk/venv/bin/python scripts/expert_collect.py'" 2>/dev/null || echo 0))); done
  [ "$n" -eq 0 ] && break; sleep 30
done
LOG "recolección terminada"
for ip in 15 17; do ssh -n $K trainer@192.168.1.$ip "bash /srv/dldata/repo/scripts/fetch_data.sh wp_dag4 12 14 15 17" & done; wait
E=/srv/dldata/expert
GEN="$E/wp_v1 $E/wp_dag1 $E/wp_v2 $E/wp_dag2 $E/wp_v3 $E/wp_dag3 /data/stk/datasets/wp_dag4"
COMMON="--width 96 --extra-heads --width-head --strong-aug --init /srv/dldata/pretrained/final_b.pt --holdout-tracks --cache /data/stk/wp_cache --eval-every 1000"
ssh -n $K trainer@192.168.1.17 "ulimit -n 65536; cd /srv/dldata/repo && PYTHONPATH=. setsid nohup /data/stk/venv/bin/python -m stk_rl.train_waypoints --data $GEN --output /srv/dldata/pretrained/final_c.pt --steps 15000 --lr 1.5e-4 $COMMON > $E/logs/final_c.log 2>&1 < /dev/null &"
ssh -n $K trainer@192.168.1.15 "ulimit -n 65536; cd /srv/dldata/repo && PYTHONPATH=. setsid nohup /data/stk/venv/bin/python -m stk_rl.train_waypoints --data $E/wp_v3 /data/stk/datasets/wp_dag4 --focus-data $E/wp_easyHS $E/wp_easyHS2 --focus-frac 0.5 --output /srv/dldata/pretrained/spec_c.pt --steps 10000 --lr 1e-4 $COMMON > $E/logs/spec_c.log 2>&1 < /dev/null &"
LOG "final_c (pc07) y spec_c (pc05) lanzados"
