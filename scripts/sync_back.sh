#!/usr/bin/env bash
# =============================================================================
# sync_back.sh - (Mac) Trae de vuelta ediciones hechas en el head/Jupyter.
#
#   bash scripts/sync_back.sh            # solo notebooks/
#   bash scripts/sync_back.sh --code     # también stk_rl/ y MarioCar/src
#
# Úsalo si editaste el notebook desde JupyterLab (que corre en el head).
# Flujo recomendado: editar en la Mac → ./stk up (o ./stk sync) → ejecutar en el head.
# =============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HEAD_HOST="${HEAD_HOST:-192.168.1.11}"
LAB_USER="${LAB_USER:-trainer}"
SSH_KEY="${LAB_SSH_KEY:-${HOME}/.ssh/labcluster}"
SHARED_DIR="${SHARED_DIR:-/srv/dldata}"
WITH_CODE=0

log()  { printf '\n\033[1;34m[stk-sync-back]\033[0m %s\n' "$*"; }
die()  { printf '\n\033[1;31m[stk-sync-back][error]\033[0m %s\n' "$*" >&2; exit 1; }

[[ "${1:-}" == "--code" ]] && WITH_CODE=1
[[ -f "${SSH_KEY}" ]] || die "No existe la llave ${SSH_KEY}."
REMOTE="${LAB_USER}@${HEAD_HOST}"
RSYNC_SSH="ssh -i ${SSH_KEY} -o ConnectTimeout=6 -o StrictHostKeyChecking=accept-new"

log "Trayendo notebooks desde ${REMOTE}..."
rsync -az --human-readable -e "${RSYNC_SSH}" "${REMOTE}:${SHARED_DIR}/repo/notebooks/" "${REPO_ROOT}/notebooks/"

if [[ "${WITH_CODE}" == "1" ]]; then
  log "Trayendo stk_rl/ y MarioCar/src/ (sin datos)..."
  rsync -az --human-readable -e "${RSYNC_SSH}" "${REMOTE}:${SHARED_DIR}/repo/stk_rl/" "${REPO_ROOT}/stk_rl/"
  rsync -az --human-readable -e "${RSYNC_SSH}" \
    --exclude 'data/' --exclude 'runs/' --exclude '__pycache__/' \
    "${REMOTE}:${SHARED_DIR}/repo/MarioCar/" "${REPO_ROOT}/MarioCar/"
fi

log "Listo. Revisa los cambios y haz commit en tu Mac."
