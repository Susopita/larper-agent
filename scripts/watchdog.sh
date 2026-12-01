#!/bin/bash
# Vigila los procesos de larga duración y los relanza si mueren.
# - dagger_loop.py: se reanuda desde el último student_d{k}.pt (ronda k+2 para
#   no reutilizar directorios/semillas de la ronda previa).
# - ckpt_evaluator.py y status_server.py.
# Uso (en pc01): setsid nohup bash scripts/watchdog.sh > /srv/dldata/expert/logs/watchdog.log 2>&1 &
set -u
REPO=/srv/dldata/repo
PY=/data/stk/venv/bin/python
LOGS=/srv/dldata/expert/logs
cd "$REPO"
while true; do
  ts=$(date +%H:%M:%S)
  if [ -f /srv/dldata/expert/DAGGER_ON ] && ! pgrep -f "^$PY scripts/dagger_loop.py" >/dev/null; then
    last=$(ls /srv/dldata/pretrained/student_d*.pt 2>/dev/null | grep -v _best | sed -E 's/.*student_d([0-9]+)\.pt/\1/' | sort -n | tail -n 1)
    if [ -n "$last" ]; then
      next=$((last + 2))
      echo "[$ts] dagger_loop caído: reanudo desde student_d$last (ronda $next)"
      mv "$LOGS/dagger_loop.log" "$LOGS/dagger_loop.$(date +%H%M%S).log" 2>/dev/null
      PYTHONPATH=$REPO setsid nohup $PY scripts/dagger_loop.py --start-round "$next" \
        --init "/srv/dldata/pretrained/student_d$last.pt" > "$LOGS/dagger_loop.log" 2>&1 < /dev/null &
    fi
  fi
  if ! pgrep -f "^$PY scripts/ckpt_evaluator.py" >/dev/null; then
    echo "[$ts] ckpt_evaluator caído: relanzo"
    PYTHONPATH=$REPO setsid nohup $PY scripts/ckpt_evaluator.py --glob "ppo_*" \
      >> /srv/dldata/speed/ckpt_evaluator.log 2>&1 < /dev/null &
  fi
  if ! pgrep -f "^$PY scripts/status_server.py" >/dev/null; then
    echo "[$ts] status_server caído: relanzo"
    RUN_GLOBS="ppo_*,ft2_*" MONITOR_PORT=8080 PYTHONPATH=$REPO setsid nohup $PY scripts/status_server.py \
      > /srv/dldata/status_server.log 2>&1 < /dev/null &
  fi
  use=$(df --output=pcent /data | tail -1 | tr -dc 0-9)
  if [ "$use" -ge 90 ]; then
    echo "[$ts] ALERTA disco pc01 /data al ${use}%"
    echo "[$ts] ALERTA: disco de pc01 al ${use}% (datos NFS + cachés)" >> /srv/dldata/speed/NOTES.md
  fi
  sleep 600
done
