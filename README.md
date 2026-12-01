# DL Project — Clúster Ray para entrenar LarpNet (agente larper)

Infraestructura reproducible para entrenar un agente **PPO (Ray RLlib)** que juegue
**SuperTuxKart** (`MarioCar/` / STK Agent), con **preentrenamiento MARWIL/AWR**,
**recompensa consciente de ítems** y **look_back**, usando hasta **4 PCs del
laboratorio + tu Mac** con **JupyterLab**, **NFS compartido** y **checkpoints en
Hugging Face**.

Un solo comando desde la Mac (`./stk up`) levanta todo y te imprime la URL de Jupyter:
con LAN usa el clúster completo; sin LAN cae a modo local en la Mac.

## Modelo final

La entrega final es **`the_six_and_seven`**: un agente que predice **waypoints** desde
4 frames RGB y los sigue con un controlador *pure pursuit*, con modelos especializados
para `black_forest`, `stk_enterprise` y `volcano_island`.

- **Código:** este repositorio.
- **Pesos y entrega:** <https://huggingface.co/Susopita/LarpNet>
- **Arquitectura:** [`docs/ARQUITECTURA.md`](docs/ARQUITECTURA.md)
- **Infraestructura del clúster:** [`docs/INFRAESTRUCTURA.md`](docs/INFRAESTRUCTURA.md)
- **Tiempos y métricas:** [`docs/METRICAS.md`](docs/METRICAS.md)
- **Reproducir:** [`docs/REPRODUCIR.md`](docs/REPRODUCIR.md)

Resultado de la evaluación interna (20 pistas, 20 karts, Hard): **100 % de carreras
terminadas**, top-14 en **12/20**, posición media **11.6** y tiempo medio **177.5 s**.

---

## Arquitectura

```
                Internet (WiFi / otra NIC del Mac)
                             │
      ┌──────────────────────▼─────────────────────────────┐
      │ MacBook Air M3 — gateway + DHCP + WORKER Ray       │
      │  192.168.1.1 (Internet Sharing → bridge100)        │
      │  EnvRunners de STK (2 simulaciones)                │
      │  Jupyter: navegador (head o local, ver abajo)      │
      └──────────────────────┬─────────────────────────────┘
                             │ 1 cable
                  ┌──────────▼──────────┐
                  │ TP-Link LS105G (5p) │
                  └──┬────┬────┬────┬───┘
                     │    │    │    │
                   pc01  pc02 pc03 pc04
              .11 head  .12  .13  .14
              Ray head + NFS server + JupyterLab + 1 Learner GPU
              workers: Ray + NFS client + 2 EnvRunners cada uno
                             │
              ┌──────────────▼─────────────────────────────┐
              │ Hugging Face Hub — repo público "model"    │
              │  runs/<run>/<trial>/checkpoint_*           │
              │  runs/<run>/latest.json · eval/<fecha>/    │
              └────────────────────────────────────────────┘
```

**Dimensionamiento automático del notebook:**

| Nodos | EnvRunners | Learner |
|---|---|---|
| 4 PCs + Mac, look_back | 8 (2 por PC Linux; la Mac no puede) | 1 GPU (Linux) |
| 4 PCs + Mac, sin look_back | 10 (2 por PC + 2 Mac) | 1 GPU (Linux) |
| 1 PC + Mac, sin look_back | 4 (2 + 2 Mac) | 1 GPU de esa PC |
| 0 PCs (Mac-only) | 2 | CPU (mini-entrenamiento/pruebas) |

**Decisiones clave**

- La Mac comparte internet y es **worker de simulaciones** (CPU). El learner va en GPU
  Linux; RLlib no soporta MPS como device de entrenamiento.
- JupyterLab corre **en el head** cuando hay clúster; en **la Mac** en modo local.
  Tu Mac solo abre el navegador.
- Todos los nodos ven `/srv/dldata` por NFS (código, datos, checkpoints). En modo local,
  los resultados van a `.local/`.
- Cada EnvRunner pide **6 CPUs**: Ray reparte ~2 por nodo (Linux y Mac) y cada proceso
  tiene un solo motor STK (PySTK inicializa el motor de forma global por proceso).
- La simulación de entrenamiento va a **24 Hz** (`tick_hz=policy_hz=rgb_hz=24`) y
  renderiza a **240×136**: una acción por tick y ~2.5× menos trabajo de motor que
  el perfil antiguo de 60 Hz/320×180. La observación sigue siendo 90×160×12.
- Versiones pinned: **Python 3.11.18** en Linux y Mac (Ray exige la misma versión), **Ray 2.49.0**,
  **PyTorch 2.7.1 + CUDA 12.8** (Ampere y Blackwell), NumPy 1.26.4, **gymnasium 1.1.1**,
  pyarrow 16.1.0 (compatible con NumPy 1.x), **stk-agent 0.6.8** y
  **PySuperTuxKart2 0.7.4+lookback.1** (wheel Linux x86-64 incluido en `MarioCar/native/wheels`).

---

## Lookback (mirar/atacar hacia atrás)

La entrega nueva (`stk-agent 0.6.8`) añade el control opcional **`look_back`**:

- `STKPixelEnv(enable_look_back=True)` expone una octava acción binaria; el notebook la activa en el clúster.
- Acción RLlib: `MultiDiscrete([21, 11, 2, 2, 2, 2, 2, 2])`. `Action(fire=True, look_back=True)` dispara mirando atrás.
- El motor nativo **`0.7.4+lookback.1` solo existe para Linux/Windows x86-64**. El wheel Linux va en el repo y `deps_worker.sh` lo instala en las PCs.
- **La Mac no puede ejecutar EnvRunners con look_back** (no hay wheel macOS). El notebook etiqueta los nodos Linux con `stk_lookback` y excluye la Mac de esos EnvRunners; la Mac sigue pudiendo usarse en runs sin look_back.
- Los checkpoints antiguos (7 acciones) **no son compatibles** con el nuevo espacio de 8 acciones: usa un `STK_RUN_NAME` nuevo (por defecto `larper`). Las grabaciones humanas antiguas sí se leen (look_back se asume `False`).

## MARWIL, recompensa de ítems y velocidad

El modelo se llama **LarpNet**; el agente/run se llama **larper**. Los nombres
viejos (`STKPPOModule`, `Agent`, `ppo_stk_*`) se mantienen como alias para no
romper checkpoints ni manifiestos anteriores.

- **Preentrenamiento MARWIL/AWR de LarpNet** (`stk_rl/pretrain.py`): usa las 53 grabaciones
  humanas (`/srv/dldata/datasets`) y entrena la misma red PPO con imitación
  ponderada por ventaja (`exp(A/beta)`) más una cabeza de valor. Se hace en
  streaming (dos pasadas por episodio) para no reservar decenas de GB de frames.
  El state se guarda en `/srv/dldata/pretrained/marwil_v1.pt` y se carga en
  **LarpNet** con `MODEL_CONFIG["pretrained_state"]` (`stk_rl/model.py`).
- **Recompensa consciente de ítems** (`stk_rl/env.py`): además de progreso,
  tiempo, pista y posición, premia recoger ítems, usarlos, atacar para ganar
  puestos (incluido `look_back`), mantener escudos/paracaídas activos y castiga
  disparar sin ítem o perder puestos sin protección. Todos los pesos son
  configurables en `DEFAULT_REWARD`.
- **Ciclos más rápidos**: render a **240×136**, `tick_hz=24`,
  `policy_hz=24`, `rgb_hz=24` (una acción por tick). Los términos continuos de
  la recompensa se expresan por segundo para que cambiar `tick_hz` no cambie su
  escala. El preflight del notebook imprime `obs` y `action_space` antes de
  lanzar el clúster.
- **`stk_rl/model.py`** (`LarpNet`) es el punto único para cargar pesos externos, congelar el
  encoder (`freeze_encoder`) o sustituir la red por una implementación propia
  (sobrescribiendo `setup`/`_forward_*` de `LarpNet`).

Para reentrenar el state manualmente en el head:

```bash
cd /srv/dldata/repo
PYTHONPATH=/srv/dldata/repo /data/stk/venv/bin/python -m stk_rl.pretrain \
  --data-dir /srv/dldata/datasets \
  --output /srv/dldata/pretrained/marwil_v1.pt \
  --epochs 1 --batch-size 128 --device cuda
```

El notebook lo ejecuta automáticamente en la sección **3b** si el state no existe;
fuerza el reentrenamiento con `STK_RETRAIN_MARWIL=1`.

## Un solo comando: `./stk`

| Comando | Qué hace |
|---|---|
| `./stk setup-mac` | Crea `.local/venv` (Python 3.11; si no existe, usa 3.13) con Ray/torch/STK en la Mac (una vez) |
| `./stk up` | Si hay LAN: sync + setup (si falta) + clúster + une la Mac → imprime URL. Si no: Jupyter local + Ray single-node |
| `./stk up --setup` | Fuerza reinstalación de deps y servicio Jupyter del head (tras cambiar código) |
| `./stk up --seed-venv` | Instala el head y **copia su venv a los workers por LAN** (mucho más rápido) |
| `./stk up --no-sync` | Arranca sin rsync previo |
| `./stk status` | `ray status` + GPUs/RAM/disco por nodo, o estado local |
| `./stk down` | Para la Mac, Ray/NFS de las PCs y Jupyter local |
| `./stk sync` | Sincroniza repo + datasets Mac → head |
| `./stk pull [--code]` | Trae notebooks (y código) editados en Jupyter del head |
| `./stk eval` | Descarga el último checkpoint de HF y corre una carrera en la Mac |

`stk up` abre el navegador automáticamente (omite con `--no-open`).

---

## Dónde vive cada cosa

| Qué | Dónde | Se versiona |
|---|---|---|
| Infraestructura (Ansible, scripts, notebook) | GitHub privado | Sí |
| Código del juego/agente (`MarioCar/`) | GitHub privado (vendored) | Sí |
| Datos crudos (53 episodios, ~8.5 GB) | Tu Mac | Nunca |
| Código + datos para el clúster | `/srv/dldata` del head (NFS) | No |
| Resultados modo local | `dl-project-infra/.local/` | No (gitignored) |
| Checkpoints, videos, reportes | Hugging Face público | Sí (LFS) |
| Token HF, token Jupyter, `.env` | Tu Mac y head | **Nunca** |

---

## Requisitos

**Mac**
- macOS con **Internet Sharing** activado hacia el puerto Ethernet del switch.
  Ajustes → General → Compartir → Compartir Internet (WiFi → Ethernet).
- **Ansible no hace falta instalarlo**: `./stk up` lo instala en `.local/ansible-venv` automáticamente.
- **Python 3.11.18** en la Mac (misma versión que Linux) para unirse al clúster Ray. `stk setup-mac` lo instala con `uv` si no existe; 3.13 solo sirve para modo local/inferencia.
- La Mac se une con `RAY_ENABLE_WINDOWS_OR_OSX_CLUSTER=1` (lo maneja `stk`).
- `nmap` es opcional (solo para el descubrimiento automático; el inventario se puede escribir a mano).
- `ansible-galaxy collection install -r ansible/requirements.yml`
- Llave `~/.ssh/labcluster` (la crea `prepare_usb.sh`)

**PCs del laboratorio (máx. 4)**
- Ubuntu 22.04 o 24.04 (glibc ≥ 2.34)
- NVIDIA con driver (si falta, el bootstrap lo instala; requiere reinicio)
- IPs fijas: `pc01=.11`, `pc02=.12`, `pc03=.13`, `pc04=.14`, gateway `192.168.1.1`

---

## Primera instalación (una sola vez)

### 0. Configurar secretos

```bash
cd dl-project-infra
cp .env.example .env
$EDITOR .env          # HF_TOKEN, HF_REPO_ID, STK_RUN_NAME, JUPYTER_TOKEN
```

Clona o crea el repo privado de GitHub:

```bash
git clone git@github.com:Susopita/larper-agent.git
cd larper-agent
# o, si aún no existe:
# git init -b main
# git add .
# git commit -m "Infraestructura inicial del clúster"
# git remote add origin git@github.com:Susopita/larper-agent.git
# git push -u origin main
```

### 1. Preparar el USB

```bash
bash scripts/prepare_usb.sh /Volumes/TU_USB
# opcional: driver NVIDIA offline
bash scripts/prepare_usb.sh /Volumes/TU_USB --driver ~/Downloads/NVIDIA-Linux-x86_64-*.run
```

### 2. Bootstrap de cada PC

Con el USB en cada PC, desde la carpeta `stk-bootstrap/`:

```bash
sudo bash bootstrap_usb.sh pc01 192.168.1.11/24 192.168.1.1
sudo bash bootstrap_usb.sh pc02 192.168.1.12/24 192.168.1.1
sudo bash bootstrap_usb.sh pc03 192.168.1.13/24 192.168.1.1
sudo bash bootstrap_usb.sh pc04 192.168.1.14/24 192.168.1.1
```

Fija hostname/IP, crea `trainer`, autoriza la llave, abre firewall y comprueba
Ubuntu/glibc (instala driver si falta). **Reinicia** las PCs donde se instaló driver.
Las dependencias Python las instala Ansible en paralelo (no en serie desde el USB).

### 2b. Verificar UID/GID en todas las PCs (crítico para NFS)

El export NFS usa `sec=sys`. Si `trainer` tiene UIDs distintos en las PCs,
los checkpoints fallan con `PermissionError` al crear `checkpoint_*`.
En este laboratorio el UID/GID correcto es **1004**:

```bash
for ip in 192.168.1.11 192.168.1.12 192.168.1.13 192.168.1.14; do
  ssh trainer@$ip 'id trainer'
done
```

Todos deben imprimir `uid=1004(trainer) gid=1004(trainer)`. Si alguno no,
corrígelo antes de entrenar:

```bash
sudo groupmod -g 1004 trainer
sudo usermod -u 1004 -g 1004 trainer
sudo find /home/trainer /data/stk /tmp/ray -xdev \
  \( -user <uid_viejo> -o -group <gid_viejo> \) \
  -exec chown -h 1004:1004 {} +
```

### 3. Inventario

```bash
bash scripts/discover_nodes.sh
```

Detecta `bridge100` (Internet Sharing) y escribe `ansible/inventory/hosts.yml` con las
PCs alcanzables. Alternativa manual: copia `hosts.example.yml`.

### 4. Preparar la Mac y arrancar

```bash
./stk setup-mac     # una vez: venv con Ray, torch, STK y Jupyter (3.11 o 3.13)
./stk up --seed-venv  # la primera vez: head + copia del venv a workers + clúster + Mac
```

La primera ejecución de `--setup` descarga PyTorch/CUDA/Ray en las PCs (varios GB).
Con 4 PCs conviene usar `./stk up --seed-venv`: instala el head y copia su venv a los
workers por el switch a 1 Gbps, ahorrando tres descargas de ~6 GB.
Al terminar imprime:

```
JupyterLab: http://192.168.1.11:8888/?token=...
Dashboard : http://192.168.1.11:8265
```

---

## Día a día

```bash
./stk up        # sync + arranque + URL (abre navegador)
# ... trabajar en el notebook ...
./stk down      # apagar todo
./stk status    # salud del clúster
```

- **Editar el notebook**: hazlo en tu Mac (`notebooks/train_agent.ipynb`) y `./stk sync`
  antes de ejecutarlo. Si lo editaste en Jupyter del head, trae los cambios con
  `./stk pull`.
- **Cambiar código** (`stk_rl/`, `MarioCar/`): `./stk up --setup` lo reinstala en todos
  los nodos y reinicia Jupyter. **No lo hagas durante un entrenamiento.**
- **Datos**: `sync_data.sh` sube `MarioCar/data` (~8.5 GB) a `/srv/dldata/datasets`.
  Puedes omitirlo con `DATA_DIR=/ruta/inexistente`.

## Modo local (sin LAN)

Si no se alcanza `192.168.1.11` (estás fuera del laboratorio):

```bash
./stk up        # Jupyter local en la Mac + Ray single-node (sin PCs)
```

- El notebook detecta el modo solo y ajusta el PPO: 2 EnvRunners, batch 2048,
  Learner en CPU de la Mac. Sirve para **inferencia/evaluación** y **pruebas** de código.
- Resultados y checkpoints quedan en `.local/` (no se suben salvo que HF esté configurado).
- Para ver un modelo ya entrenado sin cargar el clúster:

```bash
./stk eval      # descarga el último checkpoint de HF y corre una carrera en la Mac
```

---

## Entrenamiento y resume

En JupyterLab abre `notebooks/train_agent.ipynb` y ejecuta las secciones **1 → 6**
(la **3b** entrena el state MARWIL si hace falta; puedes saltarla si ya existe).
La sección 5 detecta si hay progreso local o en Hugging Face y reanuda; la 6 lanza el
syncer y `tuner.fit()`. La sección 7 evalúa contra bots y sube video/reporte.

- **Misma sesión / mismo head**: reanuda desde `experiment_state-*.json` local.
- **Otro día / otro head**: descarga `runs/<run>/` de HF y restaura en la misma ruta.
- **Cambiaste arquitectura/hiperparámetros**: usa un `STK_RUN_NAME` nuevo.

Los checkpoints se suben cada `STK_HF_SYNC_INTERVAL` segundos (120 por defecto) y al
interrumpir. `runs/<run>/latest.json` apunta al último.

---

## Hugging Face

No es un bucket S3: es un **Model repo público** (Git + LFS), que es lo correcto para
checkpoints. Necesitas:

1. Cuenta de HF y token con permiso **write** sobre ese repo.
2. `HF_REPO_ID` en `.env`, p. ej. `tu-usuario/LarpNet`.

El notebook crea el repo si no existe. Para descargar/evaluar no se necesita token
(el repo es público); solo para subir.

---

## Salud del clúster

```bash
./stk status
```

- `ray status`: nodos vivos y recursos.
- Dashboard Ray: `http://192.168.1.11:8265` (nodos, jobs, actores, logs).
- `cluster_status.yml` además muestra `nvidia-smi` (VRAM/util), RAM y disco NFS por nodo.
- Métricas de entrenamiento: DataFrame de Tune en el notebook y `progress.csv` bajo
  `/srv/dldata/ray_results/<run>/`.
- Logs por nodo: `/tmp/ray/session_latest/logs` en cada PC (o pestaña Logs del dashboard).

---

## Problemas comunes

| Síntoma | Causa / solución |
|---|---|
| `stk up` cae a modo local | La Mac no alcanza `192.168.1.11` por SSH. Revisa Internet Sharing, cable/switch e IPs fijas. |
| Las PCs no tienen internet | Internet Sharing debe compartir la conexión hacia el puerto del switch; `ipconfig getifaddr bridge100` debe dar `192.168.1.1`. |
| Conflicto de subred con el WiFi | Si tu WiFi ya usa 192.168.1.x, cambia la red del router o la configuración de Internet Sharing. |
| `glibc X < 2.34` | Ubuntu demasiado viejo; actualiza a 22.04/24.04. |
| `torch.cuda.is_available() == False` | Driver NVIDIA o falta reiniciar. `nvidia-smi` en la PC. |
| Secure Boot impide cargar el driver | Inscribe la MOK (`mokutil --import`) o desactiva Secure Boot. |
| La Mac no aparece como nodo Ray | `./stk status`; si dice inactiva, `./stk up`. Revisa que Ray sea 2.49.0 en `.local/venv`. |
| `pystk2` no instala en la Mac (3.11) | Usa el fallback: `PYTHON_BIN=$(which python3.13) bash scripts/mac_worker_setup.sh --force` (advertencia: versión de Python mixta en Ray). |
| Un worker no aparece | Firewall (6379/8076), IP fija mal, o Ray no arrancó: `./stk up`. |
| NFS vacío / `Stale file handle` | En el head: `exportfs -ra`; en el worker: `sudo mount -a`. |
| `Permission denied` en `/srv/dldata` | UIDs de `trainer` distintos entre PCs; normaliza UIDs o `chmod -R a+rX /srv/dldata`. |
| OOM en el learner | Baja `STK_TRAIN_BATCH` (8192→4096) o `STK_ENVS_PER_RUNNER`. |
| `Tuner.restore` falla | Estado de experimento incompleto; usa `STK_RUN_NAME` nuevo o restaura un checkpoint anterior. |

---

## Seguridad

- `.env` está en `.gitignore` y nunca se sube a GitHub; en el head queda con `chmod 600`.
- `labcluster` es una llave sin passphrase para automatización: solo en tu Mac.
- El repo HF es público: solo pesos, videos y métricas. Los datos crudos no suben.
- `trainer` tiene sudo sin contraseña en la red de laboratorio; no la expongas a internet.
- `nfs_client_cidr` limitado a `192.168.1.0/24`.
- UFW permite todo el tráfico interno de `192.168.1.0/24`: Ray usa puertos dinámicos para health-checks de los raylet. La red está aislada detrás de la Mac.

---

## Estructura del repo

```
dl-project-infra/
├── stk                          # comando único (up/down/status/sync/pull/eval/setup-mac)
├── .env.example                 # plantilla de secretos/config
├── .gitignore
├── pyproject.toml               # paquete stk_rl (se instala en todos los nodos)
├── README.md
├── MarioCar/                    # STK Agent (código; data/runs ignorados)
├── stk_rl/
│   ├── env.py                   # wrapper Gym/RLlib + recompensa de ítems
│   ├── model.py                 # LarpNet: pesos externos/freeze/custom
│   ├── pretrain.py              # MARWIL/AWR streaming sobre grabaciones
│   ├── checkpoints.py           # detección de checkpoints RLlib
│   ├── policy_agent.py          # inferencia para run_race
│   └── evaluate.py              # CLI de evaluación vs bots
├── ansible/
│   ├── ansible.cfg
│   ├── requirements.yml
│   ├── inventory/hosts.example.yml
│   ├── inventory/group_vars/all.yml  # versiones, rutas, subred NFS
│   ├── templates/stk-jupyter.service.j2
│   └── playbooks/
│       ├── setup.yml
│       ├── seed_venv.yml       # copia el venv del head a los workers
│       ├── cluster_start.yml
│       ├── cluster_stop.yml
│       └── cluster_status.yml
├── scripts/
│   ├── prepare_usb.sh           # Mac: arma el USB
│   ├── bootstrap_usb.sh         # PC: SSH, hostname, IP fija, driver, firewall
│   ├── deps_worker.sh           # dependencias Ubuntu (idempotente)
│   ├── discover_nodes.sh        # genera hosts.yml
│   ├── sync_data.sh             # rsync Mac → head
│   ├── sync_back.sh             # rsync head → Mac (ediciones de Jupyter)
│   ├── hf_sync.py               # checkpoints Ray → Hugging Face
│   ├── mac_worker_setup.sh      # venv de la Mac (worker + Jupyter local)
│   ├── mac_ansible_setup.sh     # Ansible en .local/ansible-venv (sin Homebrew)
│   └── eval_latest.py           # evalúa el último checkpoint de HF en la Mac
└── notebooks/
    └── train_agent.ipynb        # 7 secciones, auto-detecta clúster/local
```

---

## Notas

- Con N PCs + Mac, `STK_NUM_ENV_RUNNERS` se calcula solo: `2*N` con look_back
  (solo PCs Linux) o `2*N + 2` sin look_back (la Mac aporta 2). Solo defínelo en
  `.env` si quieres forzar otro valor.
- El venv y la caché de pip viven en `/data/stk` (partición de 488 GB) porque el root de las PCs está casi lleno.
- En el head, `/srv/dldata` es un bind-mount de `/data/dldata` (misma partición grande).
- Los assets de SuperTuxKart (776 MB en `~/Library/Caches/PySuperTuxKart2/1.5`) se copian al NFS
  con `sync_data.sh` y Ansible los replica a `~/.cache/PySuperTuxKart2/1.5` en cada PC; así no se
  descargan de GitHub en cada nodo.
- Ray usa `/tmp/ray`; en Linux es un bind-mount de `/data/stk/ray_tmp` (espacio suficiente), en macOS
  queda en el `/tmp` local.
- El repo HF conserva todos los checkpoints (en disco se mantienen los últimos 10).
  Si crece demasiado, borra runs antiguos desde la web de HF.
- La copia de `MarioCar/` es *vendored*: el repo de GitHub es la fuente de verdad para el
  clúster. Sincroniza cambios desde tu proyecto original cuando los haya.

---

## Despliegue actual: 6 PCs con router gateway (Mac fuera)

Desde 2026-11-28 el clúster ya no usa la Mac como gateway ni worker:

- Router/gateway/DHCP: `192.168.1.1` (WAN por WiFi de la universidad).
- `pc01` = coordinador `192.168.1.11`; workers `pc02–pc06` = `.12–.16`.
- La Mac queda fuera del cómputo.
- El USB `STKUSB` contiene `stk-bootstrap/auto_setup.sh` y `setup_head.sh`.
  Flujo: ejecutar `sudo bash auto_setup.sh pc02` … `pc06`; al final
  `sudo bash auto_setup.sh pc01`, que instala NFS/Ray/Jupyter, configura
  Tailscale y aplica el hardening.
- Tailscale va **solo en pc01** como subnet router de `192.168.1.0/24`.
- Los demás usuarios de las PCs se **bloquean** (no se borran sus `/home`).

Requisito importante: en el router, el rango DHCP debe ser
`192.168.1.100–192.168.1.200` para no chocar con las IPs fijas `.11–.16`.
