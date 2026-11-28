#!/usr/bin/env bash
# =============================================================================
# sync_data.sh - (Mac) Sincroniza el código y los datos locales al nodo head.
#
#   bash scripts/sync_data.sh
#   HEAD_HOST=192.168.2.11 bash scripts/sync_data.sh   (valor por defecto)
#   DATA_DIR=~/otra/ruta bash scripts/sync_data.sh
#
# Destino en el head:
#   /srv/dldata/repo/       código (incluye .env si existe en local)
#   /srv/dldata/datasets/   data/local de STK (episodios humanos, 8.5 GB)
#
# No borra archivos remotos (no usa --delete): así no se pierden checkpoints
# ni el .env del head si aún no existe en local.
# =============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HEAD_HOST="${HEAD_HOST:-192.168.2.11}"
LAB_USER="${LAB_USER:-trainer}"
SSH_KEY="${LAB_SSH_KEY:-${HOME}/.ssh/labcluster}"
SHARED_DIR="${SHARED_DIR:-/srv/dldata}"
DATA_DIR="${DATA_DIR:-$(dirname "${REPO_ROOT}")/MarioCar/data}"

log()  { printf '\n\033[1;34m[stk-sync]\033[0m %s\n' "$*"; }
die()  { printf '\n\033[1;31m[stk-sync][error]\033[0m %s\n' "$*" >&2; exit 1; }

[[ -f "${SSH_KEY}" ]] || die "No existe la llave ${SSH_KEY}."
REMOTE="${LAB_USER}@${HEAD_HOST}"
SSH=(ssh -i "${SSH_KEY}" -o ConnectTimeout=6 -o StrictHostKeyChecking=accept-new)
RSYNC_SSH="ssh -i ${SSH_KEY} -o ConnectTimeout=6 -o StrictHostKeyChecking=accept-new"

log "Preparando directorios en ${REMOTE}:${SHARED_DIR}..."
"${SSH[@]}" "${REMOTE}" "mkdir -p '${SHARED_DIR}'/repo '${SHARED_DIR}'/datasets '${SHARED_DIR}'/pretrained '${SHARED_DIR}'/checkpoints '${SHARED_DIR}'/ray_results '${SHARED_DIR}'/resume '${SHARED_DIR}'/logs '${SHARED_DIR}'/eval '${SHARED_DIR}'/hf_cache"

log "Sincronizando código -> ${REMOTE}:${SHARED_DIR}/repo/ ..."
rsync -az --human-readable -e "${RSYNC_SSH}" \
  --exclude '.git/' \
  --exclude '.venv/' \
  --exclude 'dist/' \
  --exclude 'build/' \
  --exclude '*.egg-info/' \
  --exclude 'runs/' \
  --exclude 'data/' \
  --exclude '__pycache__/' \
  --exclude '.ipynb_checkpoints/' \
  --exclude '.pytest_cache/' \
  --exclude '.DS_Store' \
  "${REPO_ROOT}/" "${REMOTE}:${SHARED_DIR}/repo/"

if [[ -f "${REPO_ROOT}/.env" ]]; then
  "${SSH[@]}" "${REMOTE}" "chmod 600 '${SHARED_DIR}/repo/.env'" || true
  log ".env sincronizado con permisos 600 (contiene el token HF; GitHub lo ignora)."
else
  log "No hay .env local. Créalo desde .env.example y vuelve a sincronizar."
fi

if [[ -d "${DATA_DIR}" ]]; then
  log "Sincronizando datos ${DATA_DIR} -> ${REMOTE}:${SHARED_DIR}/datasets/ (puede tardar)..."
  rsync -az --human-readable -e "${RSYNC_SSH}" "${DATA_DIR}/" "${REMOTE}:${SHARED_DIR}/datasets/"
else
  log "No existe ${DATA_DIR}; se omiten datasets. Usa DATA_DIR=... para indicar la ruta."
fi

# Assets del motor: la Mac ya los descargó; se copian al NFS para no descargarlos
# en cada PC (PySTK2 los baja de GitHub en el primer init).
MAC_ASSETS="${HOME}/Library/Caches/PySuperTuxKart2/1.5"
if [[ -d "${MAC_ASSETS}" ]]; then
  log "Sincronizando assets PySTK2 $(du -sh "${MAC_ASSETS}" | cut -f1) -> ${REMOTE}:${SHARED_DIR}/assets/..."
  "${SSH[@]}" "${REMOTE}" "mkdir -p '${SHARED_DIR}/assets/PySuperTuxKart2/1.5'"
  rsync -az --human-readable -e "${RSYNC_SSH}" "${MAC_ASSETS}/" "${REMOTE}:${SHARED_DIR}/assets/PySuperTuxKart2/1.5/"
else
  log "No hay cache PySTK2 en la Mac (${MAC_ASSETS}); se omite."
fi

log "Listo. Ahora ejecuta el setup de Ansible DESDE TU MAC:"
echo "  cd ${REPO_ROOT}/ansible && ansible-playbook playbooks/setup.yml"
