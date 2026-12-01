#!/usr/bin/env bash
# =============================================================================
# bootstrap_usb.sh - Prepara una PC del laboratorio (Ubuntu) para el clúster.
# Se ejecuta UNA vez por PC, desde el USB, como root:
#
#   sudo bash bootstrap_usb.sh pc01 192.168.1.11/24 192.168.1.1
#   sudo bash bootstrap_usb.sh pc02 192.168.1.12/24 192.168.1.1
#   sudo bash bootstrap_usb.sh pc03 192.168.1.13/24 192.168.1.1
#   sudo bash bootstrap_usb.sh pc04 192.168.1.14/24 192.168.1.1
#   sudo bash bootstrap_usb.sh pc03 --with-deps    # instalar stack aquí (sin Ansible)
#
# El router es el gateway/DHCP de la red en 192.168.1.1.
#
# Requiere que junto a este script estén:
#   - labcluster.pub   (llave pública generada por scripts/prepare_usb.sh)
#   - deps_worker.sh   (opcional; si está, instala todas las dependencias)
#   - NVIDIA-Linux-*.run (opcional; driver offline si no hay internet)
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NODE="${1:-}"
shift || true
STATIC_CIDR=""
GATEWAY=""
WITH_DEPS=""
for arg in "$@"; do
  case "${arg}" in
    --with-deps) WITH_DEPS="--with-deps" ;;
    *)
      if [[ -z "${STATIC_CIDR}" ]]; then
        STATIC_CIDR="${arg}"
      elif [[ -z "${GATEWAY}" ]]; then
        GATEWAY="${arg}"
      else
        echo "Argumento desconocido: ${arg}" >&2
        exit 2
      fi
      ;;
  esac
done
PUBKEY_FILE="${SCRIPT_DIR}/labcluster.pub"
APP_USER="trainer"
NEED_REBOOT=0

log()  { printf '\n\033[1;34m[stk-bootstrap]\033[0m %s\n' "$*"; }
warn() { printf '\n\033[1;33m[stk-bootstrap][aviso]\033[0m %s\n' "$*" >&2; }
die()  { printf '\n\033[1;31m[stk-bootstrap][error]\033[0m %s\n' "$*" >&2; exit 1; }

[[ "${EUID}" -eq 0 ]] || die "Ejecuta con sudo: sudo bash bootstrap_usb.sh <pcXX> [ip/prefijo] [gateway]"
[[ "${NODE}" =~ ^pc[0-9]{2}$ ]] || die "Nombre de nodo inválido '${NODE}'. Usa pc01..pc99."
[[ -f "${PUBKEY_FILE}" ]] || die "Falta ${PUBKEY_FILE}. Ejecuta scripts/prepare_usb.sh en tu Mac."

# --------------------------------------------------------------------- SO
if [[ -r /etc/os-release ]]; then
  # shellcheck disable=SC1091
  . /etc/os-release
else
  die "No se pudo leer /etc/os-release."
fi
if [[ "${ID:-}" != "ubuntu" && "${ID_LIKE:-}" != *ubuntu* ]]; then
  die "Sistema '${PRETTY_NAME:-desconocido}'. Este proyecto asume Ubuntu 22.04/24.04."
fi
GLIBC="$(getconf GNU_LIBC_VERSION 2>/dev/null | awk '{print $2}')"
if [[ -z "${GLIBC}" ]]; then
  die "No se pudo detectar glibc."
fi
python3 - "${GLIBC}" <<'PY' || die "glibc ${GLIBC} < 2.34: PySuperTuxKart2==0.7.4 no funcionará. Actualiza a Ubuntu 22.04/24.04."
import sys
sys.exit(0 if tuple(int(x) for x in sys.argv[1].split(".")[:2]) >= (2, 34) else 1)
PY
log "OS: ${PRETTY_NAME} (${VERSION_ID:-?}), glibc ${GLIBC}."

# --------------------------------------------------------------- identidad
log "Configurando hostname '${NODE}'..."
hostnamectl set-hostname "${NODE}"

log "Creando usuario '${APP_USER}' (UID/GID 1004) con sudo sin contraseña..."
APP_UID=1004
APP_GID=1004
OLD_UID=""
OLD_GID=""
if getent passwd "${APP_USER}" >/dev/null 2>&1; then
  OLD_UID="$(id -u "${APP_USER}")"
  OLD_GID="$(id -g "${APP_USER}")"
fi

# El NFS del head usa sec=sys: el UID/GID debe coincidir exactamente en todas
# las PCs. Si el usuario/group ya existe (p. ej. venía de una instalación
# anterior), se migra; si el 1004 está ocupado por otro usuario, se aborta.
if getent group "${APP_GID}" >/dev/null 2>&1; then
  [[ "$(getent group "${APP_GID}" | cut -d: -f1)" == "${APP_USER}" ]] || \
    die "El GID ${APP_GID} ya está ocupado por otro grupo; no puedo crear '${APP_USER}'."
  if getent group "${APP_USER}" >/dev/null 2>&1 && \
     [[ "$(getent group "${APP_USER}" | cut -d: -f3)" != "${APP_GID}" ]]; then
    groupmod -g "${APP_GID}" "${APP_USER}"
  fi
elif getent group "${APP_USER}" >/dev/null 2>&1; then
  groupmod -g "${APP_GID}" "${APP_USER}"
else
  groupadd -g "${APP_GID}" "${APP_USER}"
fi

if getent passwd "${APP_UID}" >/dev/null 2>&1; then
  [[ "$(getent passwd "${APP_UID}" | cut -d: -f1)" == "${APP_USER}" ]] || \
    die "El UID ${APP_UID} ya está ocupado por otro usuario; no puedo crear '${APP_USER}'."
fi

if ! id -u "${APP_USER}" >/dev/null 2>&1; then
  useradd -u "${APP_UID}" -g "${APP_GID}" -m -s /bin/bash "${APP_USER}"
else
  if [[ "${OLD_UID}" != "${APP_UID}" || "${OLD_GID}" != "${APP_GID}" ]]; then
    warn "Migrando '${APP_USER}' de UID/GID ${OLD_UID}:${OLD_GID} a ${APP_UID}:${APP_GID}..."
    usermod -u "${APP_UID}" -g "${APP_GID}" "${APP_USER}"
    [[ -d /home/${APP_USER} ]] && \
      find "/home/${APP_USER}" -xdev \( -user "${OLD_UID}" -o -group "${OLD_GID}" \) \
        -exec chown -h "${APP_UID}:${APP_GID}" {} + 2>/dev/null || true
    [[ -d /data/stk ]] && \
      find /data/stk -xdev \( -user "${OLD_UID}" -o -group "${OLD_GID}" \) \
        -exec chown -h "${APP_UID}:${APP_GID}" {} + 2>/dev/null || true
  fi
fi
log "Usuario '${APP_USER}' listo: $(id -u "${APP_USER}"):$(id -g "${APP_USER}")"
echo "${APP_USER} ALL=(ALL) NOPASSWD:ALL" > "/etc/sudoers.d/90-stk-${APP_USER}"
chmod 440 "/etc/sudoers.d/90-stk-${APP_USER}"

# Directorio compartido: debe existir ya para que sync_data.sh pueda escribir
# en el head ANTES de ejecutar Ansible.
log "Creando ${SHARED_DIR:-/srv/dldata}..."
install -d -m 0775 -o "${APP_USER}" -g "${APP_USER}" "${SHARED_DIR:-/srv/dldata}"

# -------------------------------------------------------------------- SSH
log "Instalando OpenSSH y autorizando la llave del clúster..."
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq openssh-server curl git rsync ufw python3 python3-venv pciutils ubuntu-drivers-common

install -d -m 700 -o "${APP_USER}" -g "${APP_USER}" "/home/${APP_USER}/.ssh"
cat "${PUBKEY_FILE}" > "/home/${APP_USER}/.ssh/authorized_keys"
chown "${APP_USER}:${APP_USER}" "/home/${APP_USER}/.ssh/authorized_keys"
chmod 600 "/home/${APP_USER}/.ssh/authorized_keys"
install -d -m 0755 /etc/stk
install -m 0644 "${PUBKEY_FILE}" /etc/stk/labcluster.pub
systemctl enable --now ssh

# ---------------------------------------------------------------- firewall
log "Abriendo puertos del clúster (SSH, NFS, Ray, Jupyter)..."
ufw allow 22/tcp >/dev/null
# Tráfico interno del clúster: Ray usa puertos dinámicos para health-checks.
ufw allow from 192.168.1.0/24 >/dev/null
ufw allow 111/tcp >/dev/null
ufw allow 111/udp >/dev/null
ufw allow 2049/tcp >/dev/null
ufw allow 6379/tcp >/dev/null          # Ray GCS
ufw allow 8076/tcp >/dev/null          # Ray dashboard agent / raylet
ufw allow 8000:9000/tcp >/dev/null    # dashboard (8265), jupyter (8888)
ufw allow 10000:11000/tcp >/dev/null  # puertos efímeros de Ray
ufw allow 52365/tcp >/dev/null        # dashboard agent
ufw --force enable >/dev/null
log "Puertos abiertos."

# ------------------------------------------------------------- IP estática
if [[ -n "${STATIC_CIDR}" ]]; then
  # Preferir SIEMPRE la interfaz cableada; las PCs tienen WiFi y la ruta
  # por defecto suele ser wlan, pero el clúster debe ir por Ethernet.
  IFACE="$(ip -o link show | awk -F': ' '$2 ~ /^(en|eth)/ {print $2; exit}')"
  if [[ -z "${IFACE}" ]]; then
    IFACE="$(ip -o -4 route show default 2>/dev/null | awk '{print $5; exit}')"
  fi
  if [[ -z "${IFACE}" ]]; then
    IFACE="$(ip -o link show | awk -F': ' '$2 != "lo" {print $2; exit}')"
  fi
  [[ -n "${IFACE}" ]] || die "No se pudo detectar la interfaz de red."

  if [[ -z "${GATEWAY}" ]]; then
    GATEWAY="$(ip -o -4 route show default 2>/dev/null | awk '{print $3; exit}')"
  fi
  [[ -n "${GATEWAY}" ]] || die "No se pudo detectar el gateway. Pásalo como tercer argumento."

  log "Fijando IP ${STATIC_CIDR} en ${IFACE} (gateway ${GATEWAY})..."
  cat > /etc/netplan/99-stk-static.yaml <<EOF
network:
  version: 2
  ethernets:
    ${IFACE}:
      dhcp4: false
      addresses:
        - ${STATIC_CIDR}
      routes:
        - to: default
          via: ${GATEWAY}
      nameservers:
        addresses: [1.1.1.1, 8.8.8.8]
EOF
  chmod 600 /etc/netplan/99-stk-static.yaml
  netplan apply
  warn "Si la IP no era la esperada, conecta un monitor/teclado y revisa /etc/netplan/99-stk-static.yaml."
else
  log "IP por DHCP (se recomienda reserva DHCP por MAC en el router del laboratorio)."
fi

# --------------------------------------------------------- driver NVIDIA
if ! command -v nvidia-smi >/dev/null 2>&1 || ! nvidia-smi >/dev/null 2>&1; then
  log "No se detecta driver NVIDIA. Intentando instalar..."
  shopt -s nullglob
  RUNFILES=("${SCRIPT_DIR}"/NVIDIA-Linux-*.run)
  if (( ${#RUNFILES[@]} > 0 )); then
    log "Usando driver offline: ${RUNFILES[0]}"
    sh "${RUNFILES[0]}" --silent --dkms --no-questions || warn "El instalador NVIDIA devolvió error."
  else
    ubuntu-drivers install || warn "ubuntu-drivers no pudo instalar el driver (¿sin internet?)."
  fi
  shopt -u nullglob
  NEED_REBOOT=1
else
  log "Driver NVIDIA presente: $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | head -1)"
fi

# ------------------------------------------------------- dependencias stack
# Por defecto NO se instalan aquí: ansible-playbook setup.yml las instala en
# paralelo en todos los nodos (mucho más rápido que PC por PC). Usa --with-deps
# solo si quieres dejar la PC lista sin Ansible (modo offline).
if [[ -f "${SCRIPT_DIR}/deps_worker.sh" ]]; then
  install -m 0755 "${SCRIPT_DIR}/deps_worker.sh" /usr/local/sbin/stk-deps.sh
fi
if [[ "${WITH_DEPS}" == "--with-deps" ]]; then
  [[ -f /usr/local/sbin/stk-deps.sh ]] || die "Falta deps_worker.sh en el USB para --with-deps."
  log "Instalando dependencias del clúster (puede tardar varios minutos)..."
  /usr/local/sbin/stk-deps.sh || warn "deps_worker.sh falló; se puede reintentar luego con sudo stk-deps.sh."
else
  log "Dependencias Python se instalarán luego con Ansible (setup.yml) en paralelo."
fi

# ---------------------------------------------------------------- resumen
IP_LIST="$(hostname -I 2>/dev/null || true)"
log "Nodo '${NODE}' listo. IP(s): ${IP_LIST:-desconocida}"
echo
echo "  Siguiente paso (en tu Mac): anota la IP y ejecuta scripts/discover_nodes.sh"
echo "  o edita ansible/inventory/hosts.yml a mano."
if (( NEED_REBOOT )); then
  warn "Se instaló/actualizó el driver NVIDIA: REINICIA esta PC antes de usarla."
fi
