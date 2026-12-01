# Reproducir el modelo final

Guía de alto nivel para reconstruir `the_six_and_seven` desde el código y los datos.
Los comandos asumen el repo en `/srv/dldata/repo` y el venv del clúster en
`/data/stk/venv`.

## 1. Requisitos

- Linux con GPU NVIDIA (el entrenamiento usa CUDA).
- Python 3.11, `torch`, `numpy`, Ray RLlib (solo para las etapas PPO/MARWIL).
- Datos en `/srv/dldata/datasets` (episodios con `READY.json` + `rgb.mp4` + `data.h5`).
- Dataset humano: **53 episodios** (8.5 GB). Si no está en el clúster, descargarlo del
  repositorio de datos que corresponda antes de entrenar.

## 2. Preentrenamiento por imitación (MARWIL/AWR)

```bash
PYTHONPATH=/srv/dldata/repo /data/stk/venv/bin/python -m stk_rl.pretrain \
  --data-dir /srv/dldata/datasets \
  --output /srv/dldata/pretrained/marwil_53ep.pt \
  --epochs 1 --device cuda
```

Esto produce el estado base que ya conduce (posición 8.º en 8 karts antes de PPO).

## 3. Teacher / waypoints

El agente final no usa PPO para conducir: aprende **geometría de pista** (waypoints) y la
sigue con pure pursuit.

```bash
# Etiquetas de teacher sobre los episodios (ver scripts/expert_collect.py y stk_rl/expert.py)
PYTHONPATH=/srv/dldata/repo /data/stk/venv/bin/python stk_rl/train_waypoints.py \
  --data /srv/dldata/wp_v2 /srv/dldata/wp_v3 \
  --output /srv/dldata/pretrained/wp_a.pt \
  --steps 30000 --width 64 --extra-heads --width-head --device cuda
```

Variantes usadas en la sesión:

- `stk_rl/train_waypoints.py` — modelo de waypoints (general).
- `stk_rl/distill.py` — destilación del teacher a la red de estudiante.
- `scripts/dagger_loop.py` / `scripts/expert_collect.py` — recolección DAgger.
- `scripts/specialize_map.sh` / `scripts/specialize_fast.sh` — especialización por pista.

## 4. Empaquetar la entrega

```bash
cd /srv/dldata/repo
/data/stk/venv/bin/python scripts/build_package.py \
  --model /srv/dldata/pretrained/final_b.pt \
  --control steer_gain=2.0 drift_angle=1.0 lookahead_per_speed=0.75 lookahead_base=6 steer_sign=-1 \
  --per-track-model \
      black_forest:/srv/dldata/pretrained/ruta4_spec.pt \
      stk_enterprise:/srv/dldata/pretrained/ruta5_spec.pt \
      volcano_island:/srv/dldata/pretrained/ruta6_spec.pt \
  --per-track \
      black_forest:steer_gain=2.0,drift_angle=1.0,lookahead_per_speed=0.75,cut=0.5 \
      stk_enterprise:steer_gain=2.0,drift_angle=1.0,lookahead_per_speed=0.75,cut=0.5 \
      volcano_island:steer_gain=2.0,drift_angle=1.0,lookahead_per_speed=0.75,cut=0.5 \
  --out /srv/dldata/submissions/final
```

El script de conveniencia `scripts/final_zip.sh` hace lo mismo leyendo los `*_decision.json`
y `*_fast.json` para decidir qué especialistas entran.

## 5. Verificar y evaluar

```bash
# Verificación estructural + smoke test de act()
python verificacion.py /srv/dldata/submissions/final/the_six_and_seven.zip

# Evaluación multi-pista (20 karts, Hard)
PYTHONPATH=/srv/dldata/repo /data/stk/venv/bin/python scripts/eval_suite.py \
  --checkpoint /ruta/al/checkpoint \
  --out /srv/dldata/speed/eval_final \
  --tracks abyss black_forest candela_city \
  --num-karts 20 --difficulty 2 --max-seconds 180
```

## 6. Pesos publicados

Los pesos finales y la entrega están en Hugging Face:

```text
Susopita/LarpNet
└── final/
    ├── the_six_and_seven/   # agent.py, agent.json, requirements.txt, weights/
    └── eval/                # resúmenes de evaluación
```

El zip de entrega está en `releases/the_six_and_seven.zip`.

## 7. Hardware de referencia

El entrenamiento se hizo en un clúster homogéneo de PCs con:

- Intel Core Ultra 9 285K (24 cores)
- ~62 GiB RAM
- NVIDIA RTX PRO 4000 Blackwell (24 GB)
- almacenamiento compartido NFS de 480 GB

No es obligatorio replicar exactamente ese hardware; sí se recomienda una GPU con ≥24 GB
para el entrenamiento y ≥6 GB para inferencia.
