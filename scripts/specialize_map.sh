#!/bin/bash
# =============================================================================
# specialize_map.sh - Especialización automática y rápida para un mapa nuevo.
#
#   bash scripts/specialize_map.sh <pista> <dificultad 0|1|2> <nombre> [modelo_base]
#   ej.: bash scripts/specialize_map.sh xr591 1 ruta3 /srv/dldata/pretrained/final_c.pt
#
# Corre en pc01. ~20-25 min de punta a punta:
#   1) recolección en los 7 nodos (disco local) + mini barrido del controlador
#   2) fetch en paralelo al nodo de entrenamiento (pc05)
#   3) fine-tuning enfocado (50 % pista nueva / 50 % general)
#   4) evaluación base vs especializado (3 semillas) en la pista y dificultad
#   5) decisión: /srv/dldata/pretrained/<nombre>_decision.json
# =============================================================================
set -u
TRACK=$1; DIFF=$2; NAME=$3; BASE=${4:-/srv/dldata/pretrained/final_c.pt}
K="-i /home/trainer/.ssh/labcluster -o BatchMode=yes"
R=/srv/dldata/repo/scripts; P=/srv/dldata/pretrained; S=/srv/dldata/speed
TRAIN_NODE=${TRAIN_NODE:-15}; NODES="11 12 13 14 15 16 17"; DS=spec_$NAME
LOG() { echo "[spec $(date +%H:%M:%S)] $*"; }
run() { ssh -n $K trainer@192.168.1.$1 "$2"; }

LOG "pista=$TRACK dificultad=$DIFF base=$BASE"
cp "$BASE" $P/${NAME}_base_frozen.pt

# ---------------------------------------------------------------- 1) datos
CTL="lookahead_base=6 lookahead_per_speed=0.75 steer_gain=2.5 drift_angle=0.6 drift_min_speed=8 item_seek=true cut=0.5 item_lateral_frac=1.0 item_max_ahead=35"
COMMON="--laps 3 --num-karts 20 --difficulty $DIFF --tracks $TRACK --set $CTL"
i=0
for ip in $NODES; do
  i=$((i+1)); base=$((990000 + i*100))
  run $ip "bash $R/launch_collect_local.sh $DS $base 5 1 --noise-prob 0.03 $COMMON; \
           bash $R/launch_collect_local.sh $DS $((base+50)) 5 1 --noise-prob 0 --beta 0.3 \
             --wp-student $P/${NAME}_base_frozen.pt --wp-set steer_gain=2.5 drift_angle=0.6 lookahead_per_speed=0.75 drift_min_speed=8 $COMMON" &
done
wait
# Mini barrido del controlador (experto) en la pista nueva, en paralelo.
mkdir -p $S/sweep_$NAME
for c in "a:steer_gain=2.0,drift_angle=1.0,drift_min_speed=12,cut=0.3" "b:steer_gain=2.5,drift_angle=0.6,drift_min_speed=8,cut=0.5" \
         "c:steer_gain=2.0,drift_angle=1.0,drift_min_speed=12,cut=0.5" "d:steer_gain=2.5,drift_angle=0.6,drift_min_speed=8,cut=0.3"; do
  n=${c%%:*}; kv=${c#*:}
  for seed in 1 2; do
    (cd /srv/dldata/repo && OMP_NUM_THREADS=1 PYTHONPATH=. setsid nohup /data/stk/venv/bin/python $R/expert_race.py \
      --tracks $TRACK --laps 3 --seed $seed --difficulty $DIFF --max-seconds 450 --out $S/sweep_$NAME/${n}_s$seed.json \
      --set steer_sign=-1 lookahead_base=6 lookahead_per_speed=0.75 item_seek=true item_lateral_frac=1.0 item_max_ahead=35 ${kv//,/ } \
      > $S/sweep_$NAME/${n}_s$seed.log 2>&1 < /dev/null &)
  done
done
LOG "recolectando..."
while true; do
  n=0; for ip in $NODES; do c=$(run $ip "pgrep -fc '^/data/stk/venv/bin/python scripts/expert_collect.py'; true" 2>/dev/null | head -1); n=$((n + ${c:-0})); done
  [ "$n" -le 3 ] && break; sleep 20
done
LOG "recolección lista"

# -------------------------------------------------------- 2) fetch + 3) train
run $TRAIN_NODE "bash $R/fetch_data.sh $DS"
run $TRAIN_NODE "ulimit -n 65536; cd /srv/dldata/repo && PYTHONPATH=. /data/stk/venv/bin/python -m stk_rl.train_waypoints \
  --data /srv/gfs/expert/wp_v3 --focus-data /data/stk/datasets/$DS --focus-frac 0.5 \
  --output $P/${NAME}_spec.pt --steps 4000 --eval-every 1000 --lr 1.5e-4 --width 96 --extra-heads --width-head \
  --strong-aug --init $P/${NAME}_base_frozen.pt --holdout-tracks --cache /data/stk/wp_cache > /srv/dldata/expert/logs/${NAME}_spec.log 2>&1"
LOG "fine-tuning listo: $P/${NAME}_spec.pt"

# Esperar el mini barrido (8 carreras) como máximo 2 min más; luego se decide con lo que haya.
for _ in $(seq 1 8); do [ $(ls $S/sweep_$NAME/*.json 2>/dev/null | wc -l) -ge 8 ] && break; sleep 15; done
LOG "barrido: $(ls $S/sweep_$NAME/*.json 2>/dev/null | wc -l)/8 carreras listas"

# Mejor configuración del controlador por tiempo medio.
PARAMS=$(python3 - "$S/sweep_$NAME" <<'PY'
import json, glob, sys, os, collections
d = collections.defaultdict(list)
for f in glob.glob(sys.argv[1] + "/*.json"):
    n = os.path.basename(f).split("_")[0]
    for r in json.load(open(f))["rows"]:
        d[n].append(r["finish_time"] if r["finished"] else 999)
cfg = {"a": "steer_gain=2.0 drift_angle=1.0 drift_min_speed=12 cut=0.3", "b": "steer_gain=2.5 drift_angle=0.6 drift_min_speed=8 cut=0.5",
       "c": "steer_gain=2.0 drift_angle=1.0 drift_min_speed=12 cut=0.5", "d": "steer_gain=2.5 drift_angle=0.6 drift_min_speed=8 cut=0.3"}
best = min(d, key=lambda k: sum(d[k]) / len(d[k])) if d else "a"
print(cfg[best] + " lookahead_per_speed=0.75")
PY
)
LOG "controlador elegido: $PARAMS"

# ---------------------------------------------------------------- 4) eval
EX="--expert-set $PARAMS"
for m in base_frozen spec; do
  for seed in 101 202; do
    (cd /srv/dldata/repo && PYTHONPATH=. setsid nohup /data/stk/venv/bin/python scripts/eval_suite.py \
      --waypoint-model $P/${NAME}_$m.pt --out $S/${NAME}_${m}_s$seed --tracks $TRACK --seed $seed --laps 3 \
      --num-karts 20 --difficulty $DIFF --max-seconds 600 --gauge-threshold 15 --stuck-frames 72 \
      --rescue-cooldown 72 --start-grace 240 $EX > $S/${NAME}_${m}_s$seed.log 2>&1 < /dev/null &)
  done
done
while [ $(ls $S/${NAME}_*_s*/summary.json 2>/dev/null | wc -l) -lt 4 ]; do sleep 15; done

# --------------------------------------------------------------- 5) decisión
python3 - "$S" "$NAME" "$P" "$PARAMS" <<'PY'
import json, glob, sys
S, name, P, params = sys.argv[1:5]
res = {}
for m in ("base_frozen", "spec"):
    rows = [json.load(open(f))["details"][0] for f in glob.glob(f"{S}/{name}_{m}_s*/summary.json")]
    res[m] = {"pos": [r["position"] for r in rows],
              "t": [round(r["finish_time"] or 999, 1) for r in rows],
              "bots_ganados": [20 - r["position"] for r in rows]}
score = lambda m: (sum(res[m]["bots_ganados"]), -sum(res[m]["t"]))
best = max(res, key=score)
out = {"modelo": f"{P}/{name}_{best}.pt", "expert_set": params.split(), "resultados": res}
json.dump(out, open(f"{P}/{name}_decision.json", "w"), indent=2)
print(json.dumps(out, indent=2))
PY
LOG "LISTO -> $P/${NAME}_decision.json"

# ------------------------------------------------------------- 6) zip listo
MODEL=$(python3 -c "import json; print(json.load(open('$P/${NAME}_decision.json'))['modelo'])")
CTL=$(python3 -c "import json; print(' '.join(json.load(open('$P/${NAME}_decision.json'))['expert_set']))")
cd /srv/dldata/repo && /data/stk/venv/bin/python scripts/build_package.py --model "$MODEL" \
  --control lookahead_base=6 steer_sign=-1 $CTL --out /srv/dldata/submissions/$NAME 2>&1 | grep "zip:"
LOG "ZIP LISTO -> /srv/dldata/submissions/$NAME/the_six_and_seven.zip (modelo $(basename $MODEL), control: $CTL)"
