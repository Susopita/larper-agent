#!/bin/bash
# Especialización "completa" para la ruta 3 (candela_city, dificultad Media). Corre en pc01.
set -u
K="-i /home/trainer/.ssh/labcluster -o BatchMode=yes"
R=/srv/dldata/repo/scripts; P=/srv/dldata/pretrained; S=/srv/dldata/speed
TRACK=candela_city; DIFF=1; NODES="11 12 13 14 15 16 17"
LOG() { echo "[full $(date +%H:%M:%S)] $*"; }
run() { ssh -n $K trainer@192.168.1.$1 "$2"; }
count() { n=0; for ip in $NODES; do c=$(run $ip "pgrep -fc '^/data/stk/venv/bin/python scripts/$1'; true" 2>/dev/null | head -1); n=$((n + ${c:-0})); done; echo $n; }

# Esperar a que termine la recolección del pipeline rápido.
while grep -q "recolectando" /srv/dldata/expert/logs/spec_ruta3.log && ! grep -q "recolección lista" /srv/dldata/expert/logs/spec_ruta3.log; do sleep 15; done
LOG "pipeline rápido terminó de recolectar; segunda tanda"

CTL="lookahead_base=6 lookahead_per_speed=0.75 steer_gain=2.0 drift_angle=1.0 cut=0.3 item_seek=true item_lateral_frac=1.0 item_max_ahead=35"
COMMON="--laps 3 --num-karts 20 --difficulty $DIFF --tracks $TRACK --set $CTL"
i=0
for ip in $NODES; do
  i=$((i+1)); b=$((995000 + i*100))
  run $ip "bash $R/launch_collect_local.sh spec_ruta3b $b 4 1 --noise-prob 0.03 $COMMON; \
           bash $R/launch_collect_local.sh spec_ruta3b $((b+50)) 4 1 --noise-prob 0 --beta 0.3 \
             --wp-student $P/med_b.pt --wp-set steer_gain=2.0 drift_angle=1.0 lookahead_per_speed=0.75 cut=0.3 $COMMON" &
done
wait

# Barrido ampliado del controlador (experto) en candela/Media.
mkdir -p $S/sweep_full
j=0
for g in 1.5 2.0 2.5; do for cut in 0.3 0.5; do for da in 0.6 1.0; do
  for seed in 7 8; do
    j=$((j+1)); ip=$(echo "12 13 14 16" | cut -d" " -f$(( (j % 4) + 1 )))
    run $ip "cd /srv/dldata/repo && OMP_NUM_THREADS=1 PYTHONPATH=. setsid nohup /data/stk/venv/bin/python scripts/expert_race.py \
      --tracks $TRACK --laps 3 --seed $seed --difficulty $DIFF --max-seconds 450 --out $S/sweep_full/g${g}_c${cut}_d${da}_s$seed.json \
      --set steer_sign=-1 lookahead_base=6 lookahead_per_speed=0.75 steer_gain=$g cut=$cut drift_angle=$da drift_min_speed=8 \
      item_seek=true item_lateral_frac=1.0 item_max_ahead=35 > /dev/null 2>&1 < /dev/null &"
  done
done; done; done

while [ "$(count expert_collect.py)" -gt 2 ]; do sleep 15; done
LOG "segunda tanda lista"

run 17 "bash $R/fetch_data.sh spec_ruta3; bash $R/fetch_data.sh spec_ruta3b; bash $R/fetch_data.sh wp_med2"
run 17 "ulimit -n 65536; cd /srv/dldata/repo && PYTHONPATH=. /data/stk/venv/bin/python -m stk_rl.train_waypoints \
  --data /srv/dldata/expert/wp_v3 /data/stk/datasets/wp_med2 --focus-data /data/stk/datasets/spec_ruta3 /data/stk/datasets/spec_ruta3b \
  --focus-frac 0.5 --output $P/ruta3_full.pt --steps 8000 --eval-every 1000 --lr 1.5e-4 --width 96 --extra-heads --width-head \
  --strong-aug --init $P/med_b.pt --holdout-tracks --cache /data/stk/wp_cache > /srv/dldata/expert/logs/ruta3_full.log 2>&1"
LOG "ruta3_full entrenado"

PARAMS=$(python3 - <<'PY'
import json, glob, os, collections
d = collections.defaultdict(list)
for f in glob.glob("/srv/dldata/speed/sweep_full/*.json"):
    n = os.path.basename(f).rsplit("_s", 1)[0]
    for r in json.load(open(f))["rows"]:
        d[n].append((r["position"], r["finish_time"] if r["finished"] else 999))
best = min(d, key=lambda k: (sum(p for p, _ in d[k]) / len(d[k]), sum(t for _, t in d[k]) / len(d[k]))) if d else "g2.0_c0.3_d1.0"
g, c, da = best.split("_")
print(f"steer_gain={g[1:]} cut={c[1:]} drift_angle={da[1:]} drift_min_speed=8 lookahead_per_speed=0.75")
for k in sorted(d, key=lambda k: sum(p for p, _ in d[k]) / len(d[k]))[:4]:
    print("#", k, d[k], file=open("/srv/dldata/speed/sweep_full/ranking.txt", "a"))
PY
)
LOG "controlador elegido: $PARAMS"

# Comparación final: base med_b vs rápido (ruta3_spec) vs completo (ruta3_full), 4 semillas.
for m in med_b ruta3_spec ruta3_full; do
  case $m in med_b) ip=12;; ruta3_spec) ip=14;; ruta3_full) ip=16;; esac
  for seed in 11 22 33 44; do
    run $ip "cd /srv/dldata/repo && PYTHONPATH=. setsid nohup /data/stk/venv/bin/python scripts/eval_suite.py \
      --waypoint-model $P/$m.pt --out $S/R3_${m}_s$seed --tracks $TRACK --seed $seed --laps 3 --num-karts 20 \
      --difficulty $DIFF --max-seconds 600 --gauge-threshold 15 --stuck-frames 72 --rescue-cooldown 72 --start-grace 240 \
      --expert-set $PARAMS > $S/R3_${m}_s$seed.log 2>&1 < /dev/null &"
  done
done
while [ $(ls $S/R3_*_s*/summary.json 2>/dev/null | wc -l) -lt 12 ]; do sleep 15; done
BEST=$(python3 - <<'PY'
import json, glob
res = {}
for m in ("med_b", "ruta3_spec", "ruta3_full"):
    pos = [json.load(open(f))["details"][0]["position"] for f in glob.glob(f"/srv/dldata/speed/R3_{m}_s*/summary.json")]
    res[m] = pos
    print(f"# {m}: puestos={pos} medio={sum(pos)/len(pos):.1f} gana>=4bots={sum(p<=16 for p in pos)}/{len(pos)}",
          file=open("/srv/dldata/speed/R3_resumen.txt", "a"))
print(min(res, key=lambda m: (sum(res[m]) / len(res[m]))))
PY
)
cat $S/R3_resumen.txt
LOG "ganador: $BEST"
cd /srv/dldata/repo && /data/stk/venv/bin/python scripts/build_package.py --model $P/$BEST.pt \
  --control lookahead_base=6 steer_sign=-1 $PARAMS --out /srv/dldata/submissions/ruta3_full 2>&1 | grep zip:
LOG "ZIP LISTO -> /srv/dldata/submissions/ruta3_full/the_six_and_seven.zip ($BEST, $PARAMS)"
