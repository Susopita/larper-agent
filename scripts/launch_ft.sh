#!/bin/bash
# Fine-tuning PPO desde AWR53 con ancla KL hacia la imitación, rescue automático
# por velocidad y recompensa orientada a tiempo de vuelta.
# Uso: launch_ft.sh <nombre> [args extra de train_cluster.py]
set -u
name=$1; shift
cd /srv/dldata/repo
setsid nohup env PYTHONPATH=/srv/dldata/repo PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  /data/stk/venv/bin/python scripts/train_cluster.py --name "$name" --hours 12 \
  --num-env-runners 3 --train-batch 4096 --minibatch 512 --num-epochs 4 \
  --lr 1e-4 --entropy 0.005 --clip 0.15 \
  --pretrained /srv/dldata/pretrained/marwil_53ep.pt \
  --auto-rescue-frames 24 --reward-profile speed --max-seconds 180 \
  --checkpoint-every 10 "$@" > "/srv/dldata/ray_results/$name.log" 2>&1 < /dev/null &
echo "lanzado $name pid=$!"
