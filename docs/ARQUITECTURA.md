# Arquitectura del agente final

## Resumen

El agente final (`the_six_and_seven`) **no conduce con PPO**. Aprende la **geometría
de la pista** desde píxeles y la sigue con un controlador geométrico. Esto es más
estable que PPO para el objetivo de “terminar la carrera aunque sea último”.

```text
4 frames RGB (90×160, uint8)
        │
        ▼
   LarpNet (CNN residual, ~11.9 M parámetros)
        │
        ├── 10 waypoints (x, y) a 3, 6, 9, 12, 16, 20, 25, 30, 38, 46 m
        ├── velocidad (m/s)
        ├── ancho de pista en cada waypoint
        ├── offset hacia ítems
        ├── flags: powerup / nitro
        └── identidad de pista (21 clases)
        │
        ▼
 Pure pursuit + control (steer, drift, brake, nitro)
        │
        ▼
 Acción STK (steer, acceleration, brake, nitro, drift, fire, rescue)
```

## Red

- Entrada: **4 frames RGB** apilados (12 canales), 90×160, normalizados a `[0,1]`.
- Tronco: CNN con bloques residuales (stem 5×5 + 6 bloques, canales 96→384),
  `AdaptiveAvgPool2d(3,5)` y MLP de 512.
- Cabezas:
  - **waypoints**: 10 puntos × 2 coordenadas (escala 10).
  - **speed**: 1 valor (escala 10).
  - **widths**: 10 anchos de pista (`softplus`).
  - **item_offset**: 1 valor (escala 3).
  - **state**: 2 valores (powerup/nitro).
  - **track**: 21 clases.
- Parámetros: **11.88 M**.
- Entrenamiento: regresión supervisada (waypoints, velocidad, ancho, flags) y
  destilación desde un teacher/DAgger.

## Controlador

`ControlParams` (en `agent.json`):

| Parámetro | Valor final |
|---|---:|
| `steer_sign` | -1.0 |
| `lookahead_base` | 6.0 m |
| `lookahead_per_speed` | 0.75 |
| `steer_gain` | 2.0 |
| `drift_angle` | 1.0 |
| `drift_min_speed` | 12.0 |
| `brake_angle` | 0.9 |
| `brake_min_speed` | 18.0 |
| `cut` | 0.0 / 0.5 por pista |

El controlador interpola el waypoint a la distancia de lookahead, calcula el ángulo
respecto al rumbo y convierte ese error en volante. Activa drift en curvas cerradas a
velocidad suficiente, frena si el ángulo es muy grande y usa nitro en recta.

## Especialización por pista

La entrega incluye el modelo general (`model.pt`) y tres especialistas:

| Pista | Modelo |
|---|---|
| `black_forest` | `weights/black_forest.pt` |
| `stk_enterprise` | `weights/stk_enterprise.pt` |
| `volcano_island` | `weights/volcano_island.pt` |

`agent.json` selecciona el modelo y los parámetros de control por pista. En el resto
de pistas se usa el modelo general.

## Recuperación (stuck / rescue)

- El agente detecta atasco con el **velocímetro del HUD** (`gauge_threshold=15`) y
  frames congelados (`stuck_frames=72`).
- Si está detenido, envía `rescue` con un **cooldown** de 72 frames.
- `start_grace=240` evita rescates durante la salida.

## Pipeline de entrenamiento

```text
53 episodios humanos (8.5 GB)
        │
        ├── MARWIL/AWR (imitación) ──► marwil_53ep.pt
        │
        ├── Teacher / DAgger ──► etiquetas de waypoints (285–299 episodios)
        │
        ├── train_waypoints.py / distill.py ──► wp_a, final_a, final_b…
        │
        ├── specialize_map.sh / specialize_fast.sh ──► *_spec.pt
        │
        └── build_package.py + final_zip.sh ──► the_six_and_seven.zip
```

El modelo final `final_b.pt` se construyó el **30-nov-2026 13:07** y se empaquetó a
las **18:56**. Los especialistas se entrenaron entre las 18:35 y las 18:56.

## Archivos de la entrega

```text
the_six_and_seven/
├── agent.py            # red + controlador, solo numpy/torch
├── agent.json          # checkpoint, control y overrides por pista
├── requirements.txt
└── weights/
    ├── model.pt
    ├── black_forest.pt
    ├── stk_enterprise.pt
    └── volcano_island.pt
```
