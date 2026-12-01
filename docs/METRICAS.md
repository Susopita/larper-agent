# Tiempos y métricas

## Datos

| Dataset | Valor |
|---|---:|
| Episodios humanos | **53** |
| Tamaño | **8.5 GB** |
| Transiciones MARWIL | **256 563** |
| Episodios con teacher/DAgger (caché) | 285–299 |
| Frames de entrenamiento de waypoints | 1.51–1.88 M |

## Entrenamiento

| Etapa | Duración | Resultado |
|---|---:|---|
| MARWIL/AWR 53 episodios | **2 237 s (37.3 min)** | `marwil_53ep.pt` (5.2 MB) |
| Fine-tuning BC 53 episodios | **2 195 s (36.6 min)** | `bc_ft_53ep.pt` (5.2 MB) |
| Especialista ruta4 | **225 s** (3 000 pasos) | `ruta4_spec.pt` |
| Especialista ruta5 | **302 s** (4 000 pasos) | `ruta5_spec.pt` |
| Especialista ruta6 | **77 s** (1 000 pasos) | `ruta6_spec.pt` |

Precisión de los especialistas (MAE):

| Modelo | `lat9` | `lat20` | `speed` |
|---|---:|---:|---:|
| ruta4 | 0.79 m | 1.11 m | 0.33 m/s |
| ruta5 | 0.78 m | 1.07 m | 0.32 m/s |
| ruta6 | 0.83 m | 1.18 m | 0.35 m/s |

## Evaluación final

Condiciones: **20 pistas, una carrera por pista, 20 karts, dificultad Hard**.

| Modelo | Top-1 | Top-10 | Top-14 | Finish | Pos. media | Tiempo medio | Wall |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`final_b` (entrega)** | **3** | **8** | **12** | **100 %** | **11.6** | **177.5 s** | 808.4 s |
| `final_a` | 2 | 5 | 8 | 100 % | 14.1 | 179.8 s | 578.0 s |

`final_b` es el modelo general que se empaqueta como `weights/model.pt`. Los
especialistas por pista se aplican encima para `black_forest`, `stk_enterprise` y
`volcano_island`.

## Entrega

| Artefacto | Tamaño |
|---|---:|
| `the_six_and_seven.zip` | **176 543 696 bytes (~168.4 MiB)** |
| `agent.py` | 12 212 bytes |
| `agent.json` | 1 048 bytes |
| `weights/model.pt` | 47 592 435 bytes |
| `weights/black_forest.pt` | 47 598 765 bytes |
| `weights/stk_enterprise.pt` | 47 599 001 bytes |
| `weights/volcano_island.pt` | 47 599 001 bytes |

SHA-256 del ZIP final:

```text
0e460a6d8134723d39a0da3a199ba5bb339002c5e6647cb8027cf7f7a7122b05
```

## Cronología

| Fecha/hora (local) | Hito |
|---|---|
| 2026-11-29 15:29 | Termina MARWIL/AWR de 53 episodios |
| 2026-11-29 16:30 | Termina fine-tuning BC |
| 2026-11-30 13:07 | `final_b.pt` |
| 2026-11-30 18:35–18:56 | Especialización por pista |
| 2026-11-30 18:56 | ZIP final `the_six_and_seven.zip` |
| 2026-11-30 21:xx | Auditoría, GitHub y Hugging Face |
