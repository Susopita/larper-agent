#!/usr/bin/env bash
# =============================================================================
# auto_setup.sh - Configuración automática de un nodo del clúster.
#
# Uso (desde el USB, como root):
#   sudo bash auto_setup.sh pc01
#   sudo bash auto_setup.sh pc02
#   ...
#
# Hace en cada PC:
#   1) bootstrap_usb.sh: hostname, IP fija, usuario trainer UID 1004,
#      SSH con llave, firewall y driver NVIDIA.
#   2) Si es pc01 (coordinador), espera a los 5 workers y ejecuta setup_head.sh
#      para instalar el clúster, NFS, Ray, Jupyter y Tailscale.
#
# Orden recomendado: primero pc02..pc06, al final pc01.
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NODE="${1:-}"

log()  { printf '\n\033[1;34m[stk-auto]\033[0m %s\n' "$*"; }
warn() { printf '\n\033[1;33m[stk-auto][aviso]\033[0m %s\n' "$*" >&2; }
die()  { printf '\n\033[1;31m[stk-auto][error]\033[0m %s\n' "$*" >&2; exit 1; }

if [[ -z "${NODE}" ]]; then
  printf 'Nodo a configurar (pc01..pc06): '
  read -r NODE
fi

[[ "${NODE}" =~ ^pc0[1-6]$ ]] || die "Nodo inválido '${NODE}'. Usa pc01..pc06."

if [[ "${EUID}" -ne 0 ]]; then
  log "Relanzando con sudo..."
  exec sudo bash "$0" "$NODE"
fi

NUM=$((10#${NODE#pc}))
IP="192.168.1.$((10 + NUM))"
GATEWAY="192.168.1.1"

log "Nodo ${NODE} -> ${IP}/24, gateway ${GATEWAY}"

# Limpieza de estado de un clúster anterior en la misma PC.
log "Liberando espacio y limpiando restos del clúster anterior..."
apt-get clean >/dev/null 2>&1 || true
rm -rf /var/cache/apt/archives/*.deb 2>/dev/null || true
journalctl --vacuum-size=200M >/dev/null 2>&1 || true
for rbin in /usr/local/bin/ray /data/stk/venv/bin/ray; do
  if [[ -x "${rbin}" ]]; then "${rbin}" stop --force >/dev/null 2>&1 || true; fi
done
if mountpoint -q /srv/dldata; then
  src="$(findmnt -no SOURCE /srv/dldata 2>/dev/null || true)"
  case "${src}" in
    *:*) umount -l /srv/dldata >/dev/null 2>&1 || true ;;
  esac
fi
if grep -qE '[[:space:]]/srv/dldata[[:space:]]' /etc/fstab 2>/dev/null; then
  cp -a /etc/fstab "/etc/fstab.bak-stk-$(date +%s)"
  sed -i -E '\#[[:space:]]/srv/dldata[[:space:]]#d' /etc/fstab
fi

log "Iniciando bootstrap (puede tardar varios minutos)..."
bash "${SCRIPT_DIR}/bootstrap_usb.sh" "${NODE}" "${IP}/24" "${GATEWAY}"

if ! command -v nvidia-smi >/dev/null 2>&1 || ! nvidia-smi >/dev/null 2>&1; then
  warn "NVIDIA no está activo todavía (posible driver recién instalado)."
  warn "Reinicia esta PC, vuelve a conectar el USB y ejecuta de nuevo:"
  warn "  sudo bash auto_setup.sh ${NODE}"
  exit 2
fi

if [[ "${NUM}" -eq 1 ]]; then
  log "pc01 es el coordinador. Comprobando workers..."
  missing=0
  for n in 2 3 4 5 6; do
    wip="192.168.1.$((10 + n))"
    if ping -c 1 -W 1 "${wip}" >/dev/null 2>&1; then
      printf '  %s OK\n' "${wip}"
    else
      printf '  %s SIN RESPUESTA\n' "${wip}"
      missing=1
    fi
  done

  if [[ "${missing}" -ne 0 ]]; then
    warn "Faltan workers. Ejecuta auto_setup.sh en pc02..pc06 y vuelve a ejecutar:"
    warn "  sudo bash auto_setup.sh pc01"
    exit 1
  fi

  log "Workers visibles; configurando el clúster desde pc01..."
  bash "${SCRIPT_DIR}/setup_head.sh"
else
  log "Worker ${NODE} bootstrapeado; aplicando hardening..."
  bash "${SCRIPT_DIR}/harden_node.sh"
  log "Worker ${NODE} listo y cerrado."
  log "Cuando estén todos, ejecuta en pc01: sudo bash auto_setup.sh pc01"
fi

log "Terminado."
