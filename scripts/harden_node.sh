#!/usr/bin/env bash
# =============================================================================
# harden_node.sh - Cierra una PC del clúster y bloquea usuarios/llaves ajenas.
#
# Uso (root):
#   sudo bash harden_node.sh
#
# Qué hace:
#   - Deja en authorized_keys de 'trainer' SOLO la llave pública del clúster.
#   - Bloquea (NO borra) los demás usuarios humanos y sus procesos.
#   - Elimina llaves SSH y cron de esos usuarios.
#   - Prohíbe login de root, contraseñas SSH y limita SSH a 'trainer'.
#   - Firewall: solo LAN del laboratorio + Tailscale.
#
# No borra /home de nadie. Es idempotente.
# =============================================================================

set -uo pipefail

APP_USER="trainer"
EXPECTED_UID=1004
INVOKER="${SUDO_USER:-}"
LAN_CIDR="192.168.1.0/24"
PUB="/etc/stk/labcluster.pub"
SSHD_DROPIN="/etc/ssh/sshd_config.d/99-stk-hardening.conf"

log() { printf '\n\033[1;34m[stk-harden]\033[0m %s\n' "$*"; }
warn() { printf '\n\033[1;33m[stk-harden][aviso]\033[0m %s\n' "$*" >&2; }
die() { printf '\n\033[1;31m[stk-harden][error]\033[0m %s\n' "$*" >&2; exit 1; }

[[ "${EUID}" -eq 0 ]] || die "Ejecuta con sudo/root."
id -u "${APP_USER}" >/dev/null 2>&1 || die "No existe el usuario ${APP_USER}."
[[ "$(id -u "${APP_USER}")" == "${EXPECTED_UID}" ]] || \
  warn "${APP_USER} tiene UID $(id -u "${APP_USER}"), se esperaba ${EXPECTED_UID}."

log "Restaurando authorized_keys de ${APP_USER}..."
if [[ -f "${PUB}" ]]; then
  install -d -m 700 -o "${APP_USER}" -g "${APP_USER}" "/home/${APP_USER}/.ssh"
  cat "${PUB}" > "/home/${APP_USER}/.ssh/authorized_keys"
  chown "${APP_USER}:${APP_USER}" "/home/${APP_USER}/.ssh/authorized_keys"
  chmod 600 "/home/${APP_USER}/.ssh/authorized_keys"
else
  die "Falta ${PUB}. Ejecuta antes bootstrap_usb.sh."
fi

log "Bloqueando usuarios ajenos (sin borrar sus /home)..."
while IFS=: read -r user _ uid _ _ home _; do
  [[ "${user}" == "${APP_USER}" ]] && continue
  (( uid >= 1000 && uid < 60000 )) || continue
  [[ "${user}" == "nobody" ]] && continue
  if id "${user}" >/dev/null 2>&1; then
    # No matar la sesión desde la que se está ejecutando el propio USB/setup.
    if [[ -z "${INVOKER}" || "${user}" != "${INVOKER}" ]]; then
      pkill -9 -u "${uid}" 2>/dev/null || true
    fi
    usermod -L -s /usr/sbin/nologin "${user}" 2>/dev/null || true
    if [[ -d "${home}" ]]; then
      rm -f "${home}/.ssh/authorized_keys" 2>/dev/null || true
      find "${home}/.ssh" -maxdepth 1 -type f -name 'authorized_keys*' \
        -exec rm -f {} \; 2>/dev/null || true
    fi
    crontab -r -u "${user}" 2>/dev/null || true
  fi
done < <(getent passwd)

# root sin llaves de acceso remoto
rm -f /root/.ssh/authorized_keys 2>/dev/null || true

log "Endureciendo sshd..."
install -d -m 755 /etc/ssh/sshd_config.d
cat > "${SSHD_DROPIN}" <<EOF
# Generado por stk-harden.sh
PermitRootLogin no
PasswordAuthentication no
KbdInteractiveAuthentication no
PubkeyAuthentication yes
AllowUsers ${APP_USER}
X11Forwarding no
EOF
chmod 644 "${SSHD_DROPIN}"
sshd -t 2>/dev/null || die "sshd -t falló; no reinicio SSH para no dejar la PC inaccesible."
systemctl reload ssh 2>/dev/null || systemctl restart ssh 2>/dev/null || warn "No se pudo recargar ssh."

log "Firewall..."
ufw default deny incoming >/dev/null 2>&1 || true
ufw default allow outgoing >/dev/null 2>&1 || true
ufw allow from "${LAN_CIDR}" >/dev/null 2>&1 || true
# Tailscale usa el rango CGNAT 100.64.0.0/10. Hace falta también en los
# workers cuando se accede a ellos a través del subnet router del head.
ufw allow from 100.64.0.0/10 >/dev/null 2>&1 || true
if ip link show tailscale0 >/dev/null 2>&1; then
  ufw allow in on tailscale0 >/dev/null 2>&1 || true
fi
ufw --force enable >/dev/null 2>&1 || warn "ufw no disponible."

log "Desactivando servicios no esenciales..."
for svc in avahi-daemon cups cups-browsed bluetooth; do
  systemctl disable --now "${svc}.service" >/dev/null 2>&1 || true
done

log "Hecho: ${APP_USER} es el único usuario interactivo con SSH."
log "Acceso: LAN ${LAN_CIDR} o Tailscale (si está instalado)."
