#!/usr/bin/env bash
# =============================================================================
# mac_worker_setup.sh - (Mac) Crea el entorno local (Python 3.11 o 3.13) que se une
# al clúster Ray como worker de simulaciones (EnvRunners) y sirve para el modo
# local (Jupyter + inferencia + mini-entrenamiento en CPU).
#
#   bash scripts/mac_worker_setup.sh
#   PYTHON_BIN=$(which python3.13) bash scripts/mac_worker_setup.sh   # fallback
#   bash scripts/mac_worker_setup.sh --force                          # recrear venv
# =============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOCAL_DIR="${REPO_ROOT}/.local"
VENV_DIR="${LOCAL_DIR}/venv"
PY_VER="${PY_VER:-3.11}"
RAY_VERSION="${RAY_VERSION:-2.49.0}"
TORCH_VERSION="${TORCH_VERSION:-2.7.1}"
NUMPY_VERSION="${NUMPY_VERSION:-1.26.4}"
GYM_VERSION="${GYM_VERSION:-1.1.1}"
FORCE="${1:-}"

log()  { printf '\n\033[1;34m[stk-mac]\033[0m %s\n' "$*"; }
warn() { printf '\n\033[1;33m[stk-mac][aviso]\033[0m %s\n' "$*" >&2; }
die()  { printf '\n\033[1;31m[stk-mac][error]\033[0m %s\n' "$*" >&2; exit 1; }

[[ "$(uname -s)" == "Darwin" ]] || die "Este script es solo para macOS."

# Evita que un PYTHONPATH externo (p. ej. nix) contamine el venv.
export PYTHONPATH=""

# ------------------------------------------------------------------ Python
if [[ -z "${PYTHON_BIN:-}" ]]; then
  if command -v "python${PY_VER}" >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v "python${PY_VER}")"
  elif command -v brew >/dev/null 2>&1; then
    log "Instalando python@${PY_VER} con Homebrew..."
    brew install "python@${PY_VER}" >/dev/null
    PYTHON_BIN="$(brew --prefix "python@${PY_VER}")/bin/python${PY_VER}"
  elif [[ -x "${REPO_ROOT}/.local/ansible-venv/bin/uv" ]]; then
    UV="${REPO_ROOT}/.local/ansible-venv/bin/uv"
    PYTHON_BIN="$("${UV}" python find 3.11 2>/dev/null || true)"
    if [[ -z "${PYTHON_BIN}" || ! -x "${PYTHON_BIN}" ]]; then
      "${UV}" python install 3.11 >/dev/null 2>&1 || true
      PYTHON_BIN="$("${UV}" python find 3.11 2>/dev/null || true)"
    fi
    [[ -n "${PYTHON_BIN}" && -x "${PYTHON_BIN}" ]] || PYTHON_BIN=""
  elif [[ -x /usr/bin/python3 ]]; then
    PYTHON_BIN="/usr/bin/python3"
    warn "python${PY_VER} no está disponible; usando $(${PYTHON_BIN} --version 2>&1) del sistema."
    warn "Ray 2.49, torch y PySTK tienen wheels para 3.13 en macOS arm64."
    warn "Python 3.13 solo sirve para el modo local/inferencia. Para unirse al clúster Ray se requiere Python 3.11 (misma versión que Linux)."
  else
    die "No hay python${PY_VER}, Homebrew ni /usr/bin/python3. Instala Python 3.11 o 3.13."
  fi
fi
[[ -x "${PYTHON_BIN}" ]] || die "PYTHON_BIN inválido: ${PYTHON_BIN}"
log "Usando $("${PYTHON_BIN}" --version 2>&1) (${PYTHON_BIN})."

mkdir -p "${LOCAL_DIR}"
if [[ "${FORCE}" == "--force" && -d "${VENV_DIR}" ]]; then
  log "Eliminando venv anterior..."
  rm -rf "${VENV_DIR}"
fi

if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
  log "Creando venv en ${VENV_DIR}..."
  PYTHONPATH= "${PYTHON_BIN}" -m venv "${VENV_DIR}"
fi

PIP="${VENV_DIR}/bin/pip"
"${PIP}" install --quiet --upgrade pip setuptools wheel

log "Instalando NumPy ${NUMPY_VERSION} y PyTorch ${TORCH_VERSION} (macOS arm64, CPU)..."
"${PIP}" install --quiet "numpy==${NUMPY_VERSION}" "torch==${TORCH_VERSION}"

log "Instalando Ray ${RAY_VERSION} (misma versión que el clúster) y utilidades..."
"${PIP}" install --quiet \
  "ray[default,rllib]==${RAY_VERSION}" \
  "gymnasium==${GYM_VERSION}" \
  "pyarrow==16.1.0" \
  "h5py>=3.10,<4" \
  "imageio-ffmpeg>=0.5,<0.7" \
  "pygame>=2.6,<3" \
  "PyYAML>=6,<7" \
  "huggingface_hub>=0.26,<2" \
  "jupyterlab>=4.2,<5" \
  "ipykernel>=6.29,<8" \
  "pandas>=2.0,<3" \
  "matplotlib>=3.8,<4" \
  "python-dotenv>=1.0,<2" \
  "tqdm>=4.66,<5"

log "Instalando PySuperTuxKart2 (motor del juego)..."
if ! "${PIP}" install --quiet "PySuperTuxKart2==0.7.4"; then
  warn "No se pudo instalar PySuperTuxKart2==0.7.4 con Python ${PY_VER}."
  warn "Si tu MarioCar/.venv (3.13) sí lo tiene, puedes reusar el intérprete que funciona:"
  warn "  PYTHON_BIN=\$(which python3.13) bash scripts/mac_worker_setup.sh --force"
  warn "Ojo: Ray recomienda la misma versión de Python en todos los nodos."
  exit 1
fi

log "Instalando stk-agent y stk-rl en modo editable..."
"${PIP}" install --quiet --no-deps -e "${REPO_ROOT}/MarioCar"
"${PIP}" install --quiet --no-deps -e "${REPO_ROOT}"

log "Verificación rápida:"
"${VENV_DIR}/bin/python" - <<'PY'
import importlib.metadata as md
import torch
print(f"  torch   {torch.__version__} | MPS disponible: {torch.backends.mps.is_available()}")
for pkg in ("ray", "gymnasium", "PySuperTuxKart2", "huggingface_hub"):
    try:
        print(f"  {pkg:18s} {md.version(pkg)}")
    except Exception as exc:
        print(f"  {pkg:18s} NO INSTALADO ({exc})")
try:
    import pystk2  # noqa: F401
    print("  pystk2             OK")
except Exception as exc:
    print(f"  pystk2             aviso: {exc}")
PY

log "Entorno local listo: ${VENV_DIR}"
echo "Siguiente paso: ./stk up   (modo clúster si hay PCs, local si no)"
