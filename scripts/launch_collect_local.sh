#!/bin/bash
# Igual que launch_collect.sh, pero escribe en el disco LOCAL del nodo
# (/data/stk/datasets/<nombre>) en vez del NFS de pc01. Los datos se juntan
# después con fetch_data.sh, en paralelo desde todos los nodos.
# Uso: launch_collect_local.sh <nombre_dataset> <seed_base> <n_procs> <races> [args extra]
set -u
name=$1; base=$2; n=$3; races=$4; shift 4
out=/data/stk/datasets/$name
mkdir -p "$out" /data/stk/logs
cd /srv/dldata/repo
for i in $(seq 1 "$n"); do
  s=$((base + i))
  OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH=/srv/dldata/repo setsid nohup /data/stk/venv/bin/python scripts/expert_collect.py \
    --out "$out" --races "$races" --seed "$s" "$@" \
    > "/data/stk/logs/collect_${s}.log" 2>&1 < /dev/null &
done
echo "$(hostname): $n recolectores -> $out (local)"
