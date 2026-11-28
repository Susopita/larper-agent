#!/usr/bin/env bash
# =============================================================================
# prepare_usb.sh - (Mac) Prepara un USB para hacer bootstrap de las PCs.
#
#   bash scripts/prepare_usb.sh /Volumes/MI_USB
#   bash scripts/prepare_usb.sh /Volumes/MI_USB --driver ~/Downloads/NVIDIA-Linux-x86_64-*.run
#
# Genera ~/.ssh/labcluster (si no existe) y copia al USB:
#   stk-bootstrap/bootstrap_usb.sh
#   stk-bootstrap/deps_worker.sh
#   stk-bootstrap/labcluster.pub
#   stk-bootstrap/NVIDIA-Linux-*.run        (opcional)
# =============================================================================
set -euo pipefail

USB="${1:-}"
DRIVER=""
if [[ "${2:-}" == "--driver" && -n "${3:-}" ]]; then
  DRIVER="${3}"
fi

log()  { printf '\n\033[1;34m[stk-usb]\033[0m %s\n' "$*"; }
die()  { printf '\n\033[1;31m[stk-usb][error]\033[0m %s\n' "$*" >&2; exit 1; }

[[ -n "${USB}" ]] || die "Uso: bash scripts/prepare_usb.sh /Volumes/TU_USB [--driver /ruta/NVIDIA-Linux-*.run]"
[[ -d "${USB}" ]] || die "No existe el punto de montaje del USB: ${USB}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
KEY="${HOME}/.ssh/labcluster"
PUB="${KEY}.pub"

if [[ ! -f "${KEY}" ]]; then
  log "Generando llave SSH del clúster (${KEY})..."
  ssh-keygen -t ed25519 -N "" -C "labcluster" -f "${KEY}"
else
  log "Usando llave existente ${KEY}."
fi

DEST="${USB}/stk-bootstrap"
mkdir -p "${DEST}"

log "Copiando scripts al USB..."
install -m 0755 "${REPO_ROOT}/scripts/bootstrap_usb.sh" "${DEST}/bootstrap_usb.sh"
install -m 0755 "${REPO_ROOT}/scripts/deps_worker.sh" "${DEST}/deps_worker.sh"
install -m 0644 "${PUB}" "${DEST}/labcluster.pub"

if [[ -n "${DRIVER}" ]]; then
  [[ -f "${DRIVER}" ]] || die "No existe el instalador indicado: ${DRIVER}"
  log "Copiando driver NVIDIA al USB ($(du -h "${DRIVER}" | cut -f1))..."
  cp "${DRIVER}" "${DEST}/"
fi

sync

log "USB listo en ${DEST}"
cat <<EOF

Pasos:
  1. Conecta el USB en cada PC del laboratorio.
  2. Abre una terminal en el USB y ejecuta (una vez por PC). La Mac es el
     gateway/DHCP de la red en 192.168.2.1; usa estas IPs fijas:

       sudo bash bootstrap_usb.sh pc01 192.168.2.11/24 192.168.2.1
       sudo bash bootstrap_usb.sh pc02 192.168.2.12/24 192.168.2.1
       sudo bash bootstrap_usb.sh pc03 192.168.2.13/24 192.168.2.1
       sudo bash bootstrap_usb.sh pc04 192.168.2.14/24 192.168.2.1

  3. Anota la IP que imprime cada PC (o ejecuta scripts/discover_nodes.sh).
  4. Reinicia las PCs donde se haya instalado el driver NVIDIA.

Llave pública que se autorizará en las PCs:
$(cat "${PUB}")
EOF
