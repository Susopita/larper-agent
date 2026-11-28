#!/usr/bin/env bash
# =============================================================================
# deps_worker.sh - Instala/verifica las dependencias de un nodo Ubuntu del
# clúster (head o worker). Es idempotente: si ya está todo instalado, sale
# rápido. Usa --force para reinstalar las dependencias base.
#
# El script lo ejecuta Ansible con las versiones de ansible/inventory/group_vars/all.yml.
# También se puede ejecutar a mano en cada PC desde el USB de bootstrap.
# =============================================================================
set -euo pipefail

PY_VER="${PY_VER:-3.11}"
RAY_VERSION="${RAY_VERSION:-2.49.0}"
TORCH_VERSION="${TORCH_VERSION:-2.7.1}"
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu128}"
NUMPY_VERSION="${NUMPY_VERSION:-1.26.4}"
GYM_VERSION="${GYM_VERSION:-1.1.1}"
DATA_ROOT="${DATA_ROOT:-/data}"
STK_ROOT="${DATA_ROOT}/stk"
VENV_DIR="${VENV_DIR:-${STK_ROOT}/venv}"
APP_USER="${APP_USER:-trainer}"
SHARED_DIR="${SHARED_DIR:-/srv/dldata}"
REPO_SHARED="${REPO_SHARED:-${SHARED_DIR}/repo}"
FORCE="${1:-}"

log()  { printf '\n\033[1;34m[stk-deps]\033[0m %s\n' "$*"; }
warn() { printf '\n\033[1;33m[stk-deps][aviso]\033[0m %s\n' "$*" >&2; }
die()  { printf '\n\033[1;31m[stk-deps][error]\033[0m %s\n' "$*" >&2; exit 1; }

[[ "${EUID}" -eq 0 ]] || die "Ejecuta este script como root (sudo)."

# --------------------------------------------------------------------- SO
if [[ -r /etc/os-release ]]; then
  # shellcheck disable=SC1091
  . /etc/os-release
else
  die "No se pudo leer /etc/os-release."
fi

if [[ "${ID:-}" != "ubuntu" && "${ID_LIKE:-}" != *ubuntu* ]]; then
  die "Sistema '${PRETTY_NAME:-desconocido}'. Este clúster asume Ubuntu 22.04/24.04."
fi

GLIBC="$(getconf GNU_LIBC_VERSION 2>/dev/null | awk '{print $2}')"
[[ -n "${GLIBC}" ]] || die "No se pudo detectar la versión de glibc."
python3 - "${GLIBC}" <<'PY' || die "glibc ${GLIBC} < 2.34: PySuperTuxKart2==0.7.4 (manylinux_2_34) no funcionará. Actualiza a Ubuntu 22.04 o 24.04."
import sys
major_minor = tuple(int(x) for x in sys.argv[1].split(".")[:2])
sys.exit(0 if major_minor >= (2, 34) else 1)
PY
log "Ubuntu $(. /etc/os-release && echo "${VERSION_ID}") con glibc ${GLIBC} (OK)."

# ------------------------------------------------------------- paquetes SO
export DEBIAN_FRONTEND=noninteractive
log "Instalando paquetes del sistema..."
apt-get update -qq
apt-get install -y -qq --no-install-recommends \
  build-essential ca-certificates curl git jq unzip zip \
  software-properties-common pciutils \
  python3 python3-venv python3-dev \
  libgl1 libglvnd0 libegl1 libgles2 libglu1-mesa mesa-utils \
  libsdl2-2.0-0 libsdl2-image-2.0-0 libsdl2-mixer-2.0-0 libsdl2-ttf-2.0-0 \
  libx11-6 libxext6 libxrandr2 libxinerama1 libxcursor1 libxi6 \
  libopenal1 libvulkan1 vulkan-tools \
  ffmpeg xvfb rsync htop tmux \
  nfs-common ubuntu-drivers-common

# --------------------------------------------------------------- Python 3.11
if ! command -v "python${PY_VER}" >/dev/null 2>&1; then
  log "Instalando Python ${PY_VER} desde deadsnakes..."
  add-apt-repository -y ppa:deadsnakes/ppa >/dev/null
  apt-get update -qq
  apt-get install -y -qq "python${PY_VER}" "python${PY_VER}-venv" "python${PY_VER}-dev"
fi

# ------------------------------------------------------------------- usuario
if ! id -u "${APP_USER}" >/dev/null 2>&1; then
  log "Creando usuario ${APP_USER}..."
  useradd -m -s /bin/bash "${APP_USER}"
  echo "${APP_USER} ALL=(ALL) NOPASSWD:ALL" > "/etc/sudoers.d/90-stk-${APP_USER}"
  chmod 440 "/etc/sudoers.d/90-stk-${APP_USER}"
fi

# --------------------------------------------------------------------- venv
mountpoint -q "${DATA_ROOT}" || die "${DATA_ROOT} no está montado. Monta la partición de datos antes de instalar (setup.yml lo hace)."
mkdir -p "${STK_ROOT}" "${STK_ROOT}/pip-cache" "${STK_ROOT}/tmp" "${STK_ROOT}/ray_tmp"
chown -R "${APP_USER}:${APP_USER}" "${STK_ROOT}"
export PIP_CACHE_DIR="${STK_ROOT}/pip-cache"
export TMPDIR="${STK_ROOT}/tmp"

log "Preparando venv en ${VENV_DIR}..."
mkdir -p "$(dirname "${VENV_DIR}")"
if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
  "python${PY_VER}" -m venv "${VENV_DIR}"
fi
"${VENV_DIR}/bin/python" -m pip install --quiet --upgrade pip setuptools wheel

MARKER="${VENV_DIR}/.stk-base-${RAY_VERSION}-${TORCH_VERSION}-${NUMPY_VERSION}-${GYM_VERSION}"
if [[ ! -f "${MARKER}" || "${FORCE}" == "--force" ]]; then
  log "Instalando NumPy ${NUMPY_VERSION} + PyTorch ${TORCH_VERSION} (${TORCH_INDEX})..."
  "${VENV_DIR}/bin/pip" install --quiet "numpy==${NUMPY_VERSION}"
  # --extra-index-url (no --index-url): las dependencias de torch se resuelven en PyPI
  # y el wheel +cu128 se elige por versión local.
  "${VENV_DIR}/bin/pip" install --quiet "torch==${TORCH_VERSION}" --extra-index-url "${TORCH_INDEX}"

  log "Instalando Ray ${RAY_VERSION}, RLlib y utilidades del notebook..."
  "${VENV_DIR}/bin/pip" install --quiet \
    "ray[default,rllib]==${RAY_VERSION}" \
    "gymnasium==${GYM_VERSION}" \
    "h5py>=3.10,<4" \
    "imageio-ffmpeg>=0.5,<0.7" \
    "pygame>=2.6,<3" \
    "PyYAML>=6,<7" \
    "PySuperTuxKart2==0.7.4" \
    "huggingface_hub>=0.26,<2" \
    "jupyterlab>=4.2,<5" \
    "ipykernel>=6.29,<8" \
    "pandas>=2.0,<3" \
    "matplotlib>=3.8,<4" \
    "python-dotenv>=1.0,<2" \
    "tqdm>=4.66,<5"

  touch "${MARKER}"
else
  log "Dependencias base ya instaladas (${MARKER##*/}). Usa --force para reinstalar."
fi

# Motor nativo con look_back (solo Linux/Windows x86-64). Se instala siempre
# para actualizar venvs sembrados desde el head.
LOOKBACK_WHEEL="${REPO_SHARED}/MarioCar/native/wheels/pysupertuxkart2-0.7.4+lookback.1-cp311-cp311-manylinux_2_34_x86_64.whl"
if [[ -f "${LOOKBACK_WHEEL}" ]]; then
  log "Instalando motor STK 0.7.4+lookback.1..."
  "${VENV_DIR}/bin/pip" install --quiet --force-reinstall --no-deps "${LOOKBACK_WHEEL}"
  "${VENV_DIR}/bin/python" -c "import pystk2; assert hasattr(pystk2.Action(), 'look_back')" \
    || warn "look_back no disponible en el motor instalado"
else
  warn "No existe el wheel lookback en ${REPO_SHARED}/MarioCar/native/wheels; se usará el motor 0.7.4 sin look_back."
fi

# Extras de RLlib (dm-tree, lz4, scipy, ...) también en nodos ya sembrados.
# pyarrow 16 es la última compatible con NumPy 1.26 (PySTK2 usa NumPy 1.x).
"${VENV_DIR}/bin/pip" install --quiet "pyarrow==16.1.0" "gymnasium==${GYM_VERSION}"
"${VENV_DIR}/bin/pip" install --quiet "ray[default,rllib]==${RAY_VERSION}"

# --------------------------------------------------------- paquetes del repo
# Se copian a /data/stk/src y se compilan LOCALMENTE en cada nodo: si se
# compilara desde /srv/dldata (NFS), varios workers a la vez corromperían
# build/ y egg-info del mismo árbol compartido.
BUILD_ROOT="${STK_ROOT}/src"
if [[ -d "${REPO_SHARED}/MarioCar" && -f "${REPO_SHARED}/pyproject.toml" ]]; then
  log "Copiando código a ${BUILD_ROOT} para build local..."
  rm -rf "${BUILD_ROOT}/MarioCar" "${BUILD_ROOT}/stk-rl"
  mkdir -p "${BUILD_ROOT}"
  rsync -a \
    --exclude '.venv' --exclude 'data' --exclude 'runs' \
    --exclude 'dist' --exclude 'build' --exclude '*.egg-info' \
    --exclude '__pycache__' \
    "${REPO_SHARED}/MarioCar/" "${BUILD_ROOT}/MarioCar/"
  mkdir -p "${BUILD_ROOT}/stk-rl"
  # cp simple: -a intenta preservar xattrs/ACLs de NFS y falla en ext4.
  cp "${REPO_SHARED}/pyproject.toml" "${BUILD_ROOT}/stk-rl/"
  cp -r "${REPO_SHARED}/stk_rl" "${BUILD_ROOT}/stk-rl/"

  log "Instalando stk-agent y stk-rl (build local, sin tocar dependencias)..."
  "${VENV_DIR}/bin/pip" install --quiet --no-deps --force-reinstall "${BUILD_ROOT}/MarioCar"
  # stk_rl debe estar instalado en TODOS los nodos: los EnvRunners de Ray lo importan.
  "${VENV_DIR}/bin/pip" install --quiet --no-deps --force-reinstall "${BUILD_ROOT}/stk-rl"
  chown -R "${APP_USER}:${APP_USER}" "${BUILD_ROOT}"
else
  warn "No existe ${REPO_SHARED}/MarioCar (o falta pyproject.toml). Ejecuta antes scripts/sync_data.sh;"
  warn "luego vuelve a correr este script (o ansible-playbook playbooks/setup.yml)."
fi

# ------------------------------------------------------------------- aliases
ln -sf "${VENV_DIR}/bin/ray" /usr/local/bin/ray
ln -sf "${VENV_DIR}/bin/jupyter" /usr/local/bin/jupyter
chown -R "${APP_USER}:${APP_USER}" "${STK_ROOT}"

# ---------------------------------------------------------------- verificación
log "Verificación rápida:"
"${VENV_DIR}/bin/python" - <<'PY'
import importlib.metadata as md
import torch
print(f"  torch      {torch.__version__} | CUDA disponible: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"  GPU        {torch.cuda.get_device_name(0)}")
for pkg in ("ray", "gymnasium", "PySuperTuxKart2", "huggingface_hub"):
    try:
        print(f"  {pkg:18s} {md.version(pkg)}")
    except Exception as exc:
        print(f"  {pkg:18s} NO INSTALADO ({exc})")
try:
    import pystk2  # noqa: F401
    print("  pystk2     OK")
except Exception as exc:
    print(f"  pystk2     fallo al importar: {exc}")
PY

if ! command -v nvidia-smi >/dev/null 2>&1 || ! nvidia-smi >/dev/null 2>&1; then
  warn "No se detecta nvidia-smi. El bootstrap debe instalar el driver y reiniciar la PC."
else
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | sed 's/^/  GPU: /'
fi

log "Listo en $(hostname)."
