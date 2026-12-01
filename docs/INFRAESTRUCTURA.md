# Infraestructura del clúster

## Nodos

Clúster homogéneo de **7 PCs** (pc01–pc07), todas con el mismo hardware:

| Nodo | IP LAN | Rol |
|---|---|---|
| pc01 | 192.168.1.11 | **head**: Ray head, NFS server, JupyterLab, Cloudflare Tunnel, status server |
| pc02 | 192.168.1.12 | worker Ray |
| pc03 | 192.168.1.13 | worker Ray |
| pc04 | 192.168.1.14 | worker Ray |
| pc05 | 192.168.1.15 | worker Ray |
| pc06 | 192.168.1.16 | worker Ray + túnel de respaldo |
| pc07 | 192.168.1.17 | worker Ray |

### Hardware por nodo

| Componente | Valor |
|---|---|
| CPU | Intel Core Ultra 9 285K (8 P-cores + 16 E-cores) |
| Cores | 24 |
| RAM | ~62 GiB (~64 GB) |
| GPU | NVIDIA RTX PRO 4000 Blackwell, 24 GB (24467 MiB) |
| Disco sistema | 88 GB (ext4 local) |
| Disco de datos | 480 GB (ext4 en pc01, exportado por NFS) |

### Capacidad total (7 nodos)

| Recurso | Total |
|---|---:|
| Nodos | 7 |
| CPU cores | **168** |
| RAM | **~434 GiB** |
| VRAM | **168 GB** |
| Almacenamiento compartido | **480 GB** |

## Red y acceso

- **LAN de laboratorio:** `192.168.1.0/24`; head en `.11`.
- **Tailscale:** head en `100.119.213.52`; ruta de subred `192.168.1.0/24` aprobada.
- **Cloudflare Tunnel:** `ssh.susopita.dev` (pc01) y `ssh-backup.susopita.dev` (pc06);
  también Jupyter y Ray por web.
- **Ray:** head en `192.168.1.11:6379`; los workers se unen con
  `ray start --address=192.168.1.11:6379 --resources='{"stk_lookback":2}'`.
- **NFS:** pc01 exporta `/srv/dldata`; los workers lo montan en la misma ruta.
- **JupyterLab:** puerto `8888` en pc01.
- **Panel de estado:** `status_server.py` en el puerto `8080`.

## Software

| Componente | Versión |
|---|---|
| OS | Ubuntu 24.04.5 LTS (kernel 6.17.0-1033-oem) |
| Python | 3.11.18 |
| PyTorch | 2.7.1+cu128 |
| Ray | 2.49.0 |
| NumPy | 1.26.4 |
| Driver NVIDIA | 615.71.09 (CUDA 12.8) |

## Almacenamiento

```text
/srv/dldata/                 (NFS, 480 GB)
├── datasets/                53 episodios humanos (8.5 GB)
├── pretrained/              pesos MARWIL/BC/waypoints/especialistas (2.9 GB)
├── ray_results/             runs PPO/ft2/checkpoints
├── speed/                   evaluaciones y ligas (298 entradas)
├── expert/                  teacher/DAgger, logs y grids
├── submissions/             entregas empaquetadas
└── repo/                    código (también en GitHub)
```

## Estado observado al cierre

- Clúster **idle**: sin entrenamientos ni actores Ray vivos.
- Ray veía **4 nodos / 96 cores / 4 GPUs** al momento de la auditoría; pc05 y pc07
  estaban online pero **fuera de Ray**, y pc04 estaba arrancando.
- Capacidad nominal completa: **7 nodos / 168 cores / 168 GB VRAM**.
- La partición raíz de pc01 estaba al **96 %** (3.7 GB libres); `/srv/dldata` al 33 %.

## Reproducción mínima

No hace falta replicar los 7 nodos. Para reentrenar:

- 1 GPU con ≥24 GB (entrenamiento) y ≥6 GB (inferencia).
- ~64 GB de RAM.
- ~20 GB de disco para dataset + pesos + checkpoints.
- Ray RLlib solo para la etapa PPO/MARWIL; la etapa final (waypoints + control) usa
  PyTorch puro.
