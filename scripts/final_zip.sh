#!/bin/bash
# Zip final (rutas 4-6): final_b general + especializados por pista que ganaron.
# Uso (pc01): final_zip.sh "black_forest:ruta4" "stk_enterprise:ruta5" "<pista6>:ruta6"
# Un especializado entra solo si existe y su decisión no eligió al modelo base.
set -u
P=/srv/dldata/pretrained
ARGS=(); CTLS=()
for item in "$@"; do
  track=${item%%:*}; name=${item#*:}
  m=$P/${name}_spec.pt
  [ -f "$m" ] || { echo "OMITIDO $track: no existe $m"; continue; }
  win=yes
  if [ -f $P/${name}_decision.json ]; then
    python3 -c "import json,sys; d=json.load(open('$P/${name}_decision.json')); sys.exit(0 if d['modelo'].endswith('_spec.pt') else 1)" || win=no
  elif [ -f $P/${name}_fast.json ]; then
    python3 -c "import json,sys; d=json.load(open('$P/${name}_fast.json')); sys.exit(0 if d['ganador'].endswith('_spec.pt') else 1)" || win=no
  fi
  [ $win = yes ] || { echo "OMITIDO $track: el modelo base fue mejor"; continue; }
  ARGS+=("$track:$m")
  CTLS+=("$track:steer_gain=2.0,drift_angle=1.0,lookahead_per_speed=0.75,cut=0.5")
  echo "INCLUIDO $track <- $(basename $m)"
done
cd /srv/dldata/repo
/data/stk/venv/bin/python scripts/build_package.py --model $P/final_b.pt \
  --control steer_gain=2.0 drift_angle=1.0 lookahead_per_speed=0.75 lookahead_base=6 steer_sign=-1 \
  ${ARGS:+--per-track-model "${ARGS[@]}"} ${CTLS:+--per-track "${CTLS[@]}"} \
  --out /srv/dldata/submissions/final 2>&1 | grep zip:
timeout 240 /data/stk/venv/bin/python verificacion.py /srv/dldata/submissions/final/the_six_and_seven.zip 2>&1 | tail -2
