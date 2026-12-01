#!/bin/bash
# Graba trayectorias de bots Hard top-3 en el disco LOCAL del nodo.
# Uso: launch_bots_local.sh <dataset> <seed_base> <n_procs> <races> [args extra]
set -u
name=$1; base=$2; n=$3; races=$4; shift 4
out=/data/stk/datasets/$name; mkdir -p "$out" /data/stk/logs
cd /srv/dldata/repo
for i in $(seq 1 "$n"); do
  s=$((base + i))
  OMP_NUM_THREADS=2 PYTHONPATH=/srv/dldata/repo setsid nohup /data/stk/venv/bin/python scripts/bot_record.py \
    --out "$out" --races "$races" --seed "$s" "$@" > "/data/stk/logs/bots_${s}.log" 2>&1 < /dev/null &
done
echo "$(hostname): $n grabadores de bots -> $out"
