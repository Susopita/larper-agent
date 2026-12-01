#!/usr/bin/env bash
# =============================================================================
# discover_nodes.sh - (Mac/Linux) Escanea la LAN, detecta las PCs con SSH y
# genera ansible/inventory/hosts.yml automáticamente.
#
#   bash scripts/discover_nodes.sh
#   LAB_CIDR=192.168.1.0/24 bash scripts/discover_nodes.sh
#
# Requisitos: nmap (recomendado: brew install nmap) y la llave ~/.ssh/labcluster
# creada por prepare_usb.sh / bootstrap.
# =============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${OUT:-${REPO_ROOT}/ansible/inventory/hosts.yml}"
KEY="${LAB_SSH_KEY:-${HOME}/.ssh/labcluster}"
USER="${LAB_USER:-trainer}"

log()  { printf '\n\033[1;34m[stk-discover]\033[0m %s\n' "$*"; }
warn() { printf '\n\033[1;33m[stk-discover][aviso]\033[0m %s\n' "$*" >&2; }
die()  { printf '\n\033[1;31m[stk-discover][error]\033[0m %s\n' "$*" >&2; exit 1; }

[[ -f "${KEY}" ]] || die "No existe la llave ${KEY}. Ejecuta antes scripts/prepare_usb.sh."

# ------------------------------------------------------------------ subred
# Prioridad: LAB_CIDR explícito > bridge100 (Internet Sharing del Mac) > default.
if [[ -n "${LAB_CIDR:-}" ]]; then
  CIDR="${LAB_CIDR}"
elif [[ "$(uname -s)" == "Darwin" ]] && ipconfig getifaddr bridge100 >/dev/null 2>&1; then
  IP="$(ipconfig getifaddr bridge100)"
  CIDR="${IP%.*}.0/24"
  log "Detectado Internet Sharing en bridge100 (${IP})."
else
  if [[ "$(uname -s)" == "Darwin" ]]; then
    IFACE="$(route -n get default 2>/dev/null | awk '/interface:/{print $2; exit}')"
    IP="$(ipconfig getifaddr "${IFACE:-en0}" 2>/dev/null || true)"
  else
    IFACE="$(ip -o -4 route show default 2>/dev/null | awk '{print $5; exit}')"
    IP="$(ip -4 -o addr show "${IFACE:-}" 2>/dev/null | awk '{print $4}' | cut -d/ -f1 | head -1)"
  fi
  [[ -n "${IP:-}" ]] || die "No se pudo detectar la IP local. Pasa LAB_CIDR=192.168.1.0/24."
  CIDR="${IP%.*}.0/24"
fi
log "Escaneando ${CIDR} en busca del puerto 22..."

# --------------------------------------------------------------- descubrir
TMP="$(mktemp -t stk-scan.XXXXXX)"
trap 'rm -f "${TMP}"' EXIT

if command -v nmap >/dev/null 2>&1; then
  nmap -n -p 22 --open -oG - "${CIDR}" \
    | awk '/Ports: 22\/open/{print $2}' > "${TMP}"
else
  warn "nmap no está instalado; usando escaneo bash (más lento)."
  PREFIX="${CIDR%.*/*}."
  for i in $(seq 1 254); do
    ip="${PREFIX}${i}"
    (exec 3<>"/dev/tcp/${ip}/22") 2>/dev/null && { echo "${ip}" >> "${TMP}"; exec 3>&- 2>/dev/null; } || true
  done
fi

if [[ ! -s "${TMP}" ]]; then
  die "No se encontraron hosts con SSH abierto en ${CIDR}."
fi

# ----------------------------------------------------- hostname por host
log "Consultando hostname vía SSH (solo hosts con la llave correcta)..."
FOUND="$(mktemp -t stk-found.XXXXXX)"
trap 'rm -f "${TMP}" "${FOUND}"' EXIT

while IFS= read -r ip; do
  host="$(ssh -i "${KEY}" -o BatchMode=yes -o ConnectTimeout=4 \
            -o StrictHostKeyChecking=accept-new "${USER}@${ip}" \
            "hostname -s" 2>/dev/null || true)"
  if [[ -z "${host}" ]]; then
    warn "SSH falló en ${ip} (¿bootstrap pendiente?). Se omite."
    continue
  fi
  echo "${host} ${ip}" >> "${FOUND}"
  log "  ${host} -> ${ip}"
done < "${TMP}"

[[ -s "${FOUND}" ]] || die "Ningún host aceptó la llave ${KEY}."

# ------------------------------------------------------------- inventory
sort -o "${FOUND}" "${FOUND}"   # pc01..pc04 ordenan bien con cero a la izquierda
HEAD="$(awk '$1=="pc01"{print $1; exit}' "${FOUND}")"
if [[ -z "${HEAD}" ]]; then
  HEAD="$(head -1 "${FOUND}" | awk '{print $1}')"
  warn "No se encontró 'pc01'; se usará '${HEAD}' como head. Corrige hosts.yml si no es correcto."
fi

mkdir -p "$(dirname "${OUT}")"
{
  cat <<EOF
# Generado por scripts/discover_nodes.sh el $(date '+%Y-%m-%d %H:%M:%S')
all:
  vars:
    ansible_user: ${USER}
    ansible_ssh_private_key_file: ${KEY}
    ansible_python_interpreter: /usr/bin/python3
  children:
    ray_cluster:
      children:
        ray_head:
          hosts:
EOF

  awk -v head="${HEAD}" '$1==head{printf "            %s:\n              ansible_host: %s\n", $1, $2}' "${FOUND}"

  cat <<EOF
        ray_workers:
          hosts:
EOF

  awk -v head="${HEAD}" '$1!=head{printf "            %s:\n              ansible_host: %s\n", $1, $2}' "${FOUND}"
} > "${OUT}"

log "Inventory escrito en ${OUT} (head: ${HEAD})."
echo
echo "Sugerencia para ansible/inventory/group_vars/all.yml:"
echo "  nfs_client_cidr: \"${CIDR}\""
echo
echo "Verifica la conexión con:"
echo "  cd ${REPO_ROOT}/ansible && ansible all -m ping"
