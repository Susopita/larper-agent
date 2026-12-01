# Modelo final — The Six & Seven

Entrega final del agente **`the_six_and_seven`** para SuperTuxKart (solo RGB).

- **Repositorio de código:** <https://github.com/Susopita/larper-agent>
- **Pesos y entrega:** <https://huggingface.co/Susopita/LarpNet>
- **Entrega empaquetada:** `Susopita/LarpNet` → `releases/the_six_and_seven.zip`

## Arquitectura

`LarpNet` recibe **4 frames RGB** y predice geometría de la pista:

- **10 waypoints** por delante del kart (distancias 3, 6, 9, 12, 16, 20, 25, 30, 38 y 46 m);
- velocidad, ancho de pista, offset hacia ítems, flags de powerup/nitro e identidad de pista.

Un **controlador geométrico (pure pursuit)** convierte esos waypoints en volante, drift,
freno y nitro. El agente es autocontenido: solo necesita `numpy` y `torch`.

Además del modelo general, la entrega incluye **modelos especializados por pista** para
`black_forest`, `stk_enterprise` y `volcano_island`, seleccionados con la configuración de
control de cada mapa.

## Rendimiento (evaluación interna)

Evaluación de 20 carreras, una por pista, 20 karts, dificultad Hard:

| Métrica | Valor |
|---|---:|
| Top-1 | 3 |
| Top-10 | 8 |
| Top-14 | **12 / 20** |
| Finish rate | **100 %** |
| Posición media | **11.6** |
| Tiempo medio de vuelta | **177.5 s** |

El modelo **termina todas las pistas** y entra en top-14 en el 60 % de ellas. Es la base
final; las ideas para subir puestos están en [`ideas_pendientes.md`](ideas_pendientes.md).

## Contenido de la entrega

```text
the_six_and_seven/
├── agent.py
├── agent.json
├── requirements.txt
└── weights/
    ├── model.pt               # modelo general
    ├── black_forest.pt        # especializado
    ├── stk_enterprise.pt      # especializado
    └── volcano_island.pt      # especializado
```

`agent.json` define el checkpoint general, los parámetros de control y los overrides por
pista (`per_track` + `per_track_models`).

## Cómo evaluar la entrega

```bash
# Desde el repo de infraestructura
python verificacion.py the_six_and_seven.zip
```

La verificación comprueba estructura, rutas relativas, tamaño, carga del agente y que
`act()` devuelva acciones válidas. Para una carrera completa se usa el pipeline de
evaluación del repo (`scripts/eval_suite.py` / `scripts/league_eval.py`).

## Limitaciones

- El modelo está entrenado para **1 vuelta** y el controlador está ajustado a la geometría
  de la pista; no modela todavía eventos especiales de algunos mapas.
- La estrategia por puesto (defensa en 1.º, agresividad en últimos puestos) y el uso óptimo
  de ítems quedaron como trabajo futuro.
- El entrenamiento se hizo con los **53 episodios humanos** disponibles y recolección
  adicional de teacher/DAgger; ver [`REPRODUCIR.md`](REPRODUCIR.md).
