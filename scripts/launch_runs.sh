#!/bin/bash
set -euo pipefail
ROOT=/srv/dldata/repo
PY=/data/stk/venv/bin/python
STATE=/srv/dldata/pretrained/marwil_v1.pt
RESULTS=/srv/dldata/ray_results
mkdir -p "$RESULTS"
if [ ! -f "$STATE" ]; then
  echo "Falta $STATE; termina MARWIL primero" >&2
  exit 1
fi
for i in 1 2 3 4 5; do
  name="larper20_s${i}"
  log="$RESULTS/${name}.log"
  if [ -f "$RESULTS/$name/latest.txt" ]; then
    echo "skip $name (ya existe)"
    continue
  fi
  echo "launch $name seed=$((100+i)) log=$log"
  nohup env PYTHONPATH="$ROOT" "$PY" "$ROOT/scripts/train_cluster.py" \
    --name "$name" \
    --hours 24.0 \
    --num-env-runners 1 \
    --train-batch 4096 \
    --minibatch 1024 \
    --num-epochs 10 \
    --lr 3e-4 \
    --seed "$((100+i))" \
    --pretrained "$STATE" \
    --checkpoint-every 10 \
    >"$log" 2>&1 &
  echo "  pid=$!"
done
