#!/bin/bash
# Lanza N recolectores de demostraciones del experto en ESTE nodo.
# Uso: launch_collect.sh <out_dir> <seed_base> <n_procs> <races_por_proc> [args extra]
set -u
out=$1; base=$2; n=$3; races=$4; shift 4
mkdir -p "$out" /srv/dldata/expert/logs
cd /srv/dldata/repo
for i in $(seq 1 "$n"); do
  s=$((base + i))
  OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH=/srv/dldata/repo setsid nohup /data/stk/venv/bin/python scripts/expert_collect.py \
    --out "$out" --races "$races" --seed "$s" "$@" \
    > "/srv/dldata/expert/logs/collect_${s}.log" 2>&1 < /dev/null &
done
echo "$(hostname): $n recolectores (semillas $((base + 1))..$((base + n)))"
