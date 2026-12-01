#!/bin/bash
# Lanza runs de forma escalonada: espera la primera iteración antes del siguiente.
# Uso: launch_population.sh <run1:seed:mode> ...
set -u
ROOT=/srv/dldata/repo
PY=/data/stk/venv/bin/python
RESULTS=/srv/dldata/ray_results
mkdir -p "$RESULTS"

for spec in "$@"; do
  IFS=: read -r name seed mode <<< "$spec"
  [ -n "$name" ] || continue
  mkdir -p "$RESULTS/$name"
  extra=""
  pre=""
  train_batch=4096
  minibatch=1024
  if [ "$mode" = "v2" ]; then
    extra="--vision-v2 --frame-stack 6 --obs-height 108 --obs-width 192"
    # V2 + 6 frames + 108x192 no cabe en 24 GB con batch 4096.
    # 1024/256 deja margen para el motor STK y AWR en la misma GPU.
    train_batch=1024
    minibatch=256
  else
    pre="/srv/dldata/pretrained/marwil_5ep.pt"
  fi
  echo "launching $name seed=$seed mode=$mode batch=$train_batch/$minibatch"
  nohup env PYTHONPATH="$ROOT" \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    "$PY" "$ROOT/scripts/train_cluster.py" \
    --name "$name" --hours 24.0 --num-env-runners 1 \
    --train-batch "$train_batch" --minibatch "$minibatch" --num-epochs 10 \
    --lr 2e-4 --entropy 0.05 --steer-explore 0.10 \
    --seed "$seed" --pretrained "$pre" --checkpoint-every 5 \
    --max-seconds 60 --num-karts 8 $extra \
    >"$RESULTS/$name.log" 2>&1 &
  pid=$!
  echo "  pid=$pid; waiting for first iteration..."
  ok=0
  for i in $(seq 1 300); do
    if [ -s "$RESULTS/$name/progress.jsonl" ]; then
      ok=1
      break
    fi
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "  DIED before first iteration"
      tail -20 "$RESULTS/$name.log" || true
      break
    fi
    sleep 3
  done
  if [ "$ok" = 1 ]; then
    echo "  READY: $(tail -1 "$RESULTS/$name/progress.jsonl")"
  else
    echo "  FAILED/timeout; killing $name"
    kill -9 "$pid" 2>/dev/null || true
  fi
done
