#!/usr/bin/env bash
# =============================================================================
# setup_head.sh - Configura el coordinador pc01 a partir del USB.
#
# Uso (en pc01, después de bootstrapear pc02..pc06):
#   sudo bash stk-bootstrap/setup_head.sh
#
# Requiere en el mismo directorio:
#   repo.tar.gz                  código del repo
#   labcluster                   llave privada SSH del clúster
#   labcluster.pub               llave pública
#   secrets/tailscale-pc01.key   auth key one-off de Tailscale (opcional)
#   harden_node.sh
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_TAR="${SCRIPT_DIR}/repo.tar.gz"
PRIV="${SCRIPT_DIR}/labcluster"
PUB="${SCRIPT_DIR}/labcluster.pub"
TSKEY="${SCRIPT_DIR}/secrets/tailscale-pc01.key"
REPO="/srv/dldata/repo"
DATA_ROOT="/data"
SHARED="/srv/dldata"
GATEWAY="192.168.1.1"
HEAD_IP="192.168.1.11"

log()  { printf '\n\033[1;34m[stk-head]\033[0m %s\n' "$*"; }
warn() { printf '\n\033[1;33m[stk-head][aviso]\033[0m %s\n' "$*" >&2; }
die()  { printf '\n\033[1;31m[stk-head][error]\033[0m %s\n' "$*" >&2; exit 1; }

[[ "${EUID}" -eq 0 ]] || die "Ejecuta con sudo/root."
[[ "$(hostname -s)" == "pc01" ]] || die "Este script debe ejecutarse en pc01 (hostname actual: $(hostname -s))."
[[ -f "${REPO_TAR}" ]] || die "Falta ${REPO_TAR}"
[[ -f "${PRIV}" ]] || die "Falta ${PRIV} (llave privada)."
[[ -f "${PUB}" ]] || die "Falta ${PUB} (llave pública)."

# ------------------------------------------------------------- /data y repo
log "Preparando /data..."
if ! mountpoint -q "${DATA_ROOT}"; then
  part="$(lsblk -b -l -n -o NAME,SIZE,FSTYPE,TYPE 2>/dev/null \
    | awk '$4=="part" && $3=="ext4" && $2>400000000000 {print "/dev/"$1; exit}')"
  [[ -n "${part}" ]] || die "No hay /data montado ni una partición ext4 >400 GB. Revisa el disco de pc01."
  mkdir -p "${DATA_ROOT}"
  mount "${part}" "${DATA_ROOT}" || die "No se pudo montar ${part} en ${DATA_ROOT}"
  uuid="$(blkid -s UUID -o value "${part}")"
  grep -q "UUID=${uuid}[[:space:]]\+${DATA_ROOT}" /etc/fstab 2>/dev/null || \
    printf 'UUID=%s %s ext4 defaults,noatime,nofail 0 2\n' "${uuid}" "${DATA_ROOT}" >> /etc/fstab
fi
mkdir -p "${DATA_ROOT}/dldata" "${DATA_ROOT}/stk/ray_tmp"
chown -R trainer:trainer "${DATA_ROOT}/dldata" "${DATA_ROOT}/stk"

log "Montando ${SHARED}..."
mkdir -p "${SHARED}"
if ! mountpoint -q "${SHARED}"; then
  mount --bind "${DATA_ROOT}/dldata" "${SHARED}"
  grep -q "^${DATA_ROOT}/dldata[[:space:]]\+${SHARED}[[:space:]]\+none[[:space:]]\+bind" /etc/fstab 2>/dev/null || \
    printf '%s %s none bind 0 0\n' "${DATA_ROOT}/dldata" "${SHARED}" >> /etc/fstab
fi

log "Instalando llave del clúster..."
install -d -m 700 -o trainer -g trainer /home/trainer/.ssh
install -m 600 -o trainer -g trainer "${PRIV}" /home/trainer/.ssh/labcluster
install -d -m 755 /etc/stk
install -m 644 "${PUB}" /etc/stk/labcluster.pub

log "Extrayendo el repo en ${DATA_ROOT}/dldata/repo..."
mkdir -p "${DATA_ROOT}/dldata/repo"
tar -xzf "${REPO_TAR}" -C "${DATA_ROOT}/dldata/repo"
chown -R trainer:trainer "${DATA_ROOT}/dldata/repo"

# ------------------------------------------------------------- entorno local
if [[ -f "${SCRIPT_DIR}/secrets/cluster.env" ]]; then
  install -m 600 "${SCRIPT_DIR}/secrets/cluster.env" "${REPO}/.env"
  set -a
  # shellcheck disable=SC1090
  . "${SCRIPT_DIR}/secrets/cluster.env"
  set +a
  log "Entorno del clúster copiado a ${REPO}/.env"
fi

# --------------------------------------------------------------- inventario
log "Generando inventario de 6 PCs..."
cat > "${REPO}/ansible/inventory/hosts.yml" <<EOF
all:
  vars:
    ansible_user: trainer
    ansible_ssh_private_key_file: /home/trainer/.ssh/labcluster
    ansible_python_interpreter: /usr/bin/python3
  children:
    ray_cluster:
      children:
        ray_head:
          hosts:
            pc01:
              ansible_host: 192.168.1.11
        ray_workers:
          hosts:
            pc02:
              ansible_host: 192.168.1.12
            pc03:
              ansible_host: 192.168.1.13
            pc04:
              ansible_host: 192.168.1.14
            pc05:
              ansible_host: 192.168.1.15
            pc06:
              ansible_host: 192.168.1.16
EOF
chown trainer:trainer "${REPO}/ansible/inventory/hosts.yml"

log "Comprobando SSH a los workers..."
for n in 2 3 4 5 6; do
  ip="192.168.1.$((10+n))"
  if ! ssh -i /home/trainer/.ssh/labcluster -o BatchMode=yes -o ConnectTimeout=5 \
       -o StrictHostKeyChecking=accept-new "trainer@${ip}" true 2>/dev/null; then
    die "No puedo entrar por SSH a ${ip}. Ejecuta antes auto_setup.sh en pc0${n}."
  fi
  printf '  %s OK\n' "${ip}"
done

# ------------------------------------------------------------------- Ansible
log "Instalando Ansible y colecciones..."
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq ansible rsync
command -v ansible-playbook >/dev/null || die "ansible-playbook no quedó instalado."
ansible-galaxy collection install -r "${REPO}/ansible/requirements.yml" --force >/dev/null

# ---------------------------------------------------------------- provisioning
log "Ejecutando setup.yml (instala NFS, Ray, Jupyter y dependencias)..."
cd "${REPO}/ansible"
ansible-playbook playbooks/setup.yml

log "Arrancando Ray/NFS..."
ansible-playbook playbooks/cluster_start.yml

# ------------------------------------------------------------------ Tailscale
log "Configurando Tailscale en pc01..."
if [[ -f "${TSKEY}" ]]; then
  if ! command -v tailscale >/dev/null 2>&1; then
    curl -fsSL https://tailscale.com/install.sh | sh
  fi
  systemctl enable --now tailscaled
  printf 'net.ipv4.ip_forward=1\nnet.ipv6.conf.all.forwarding=1\n' > /etc/sysctl.d/99-tailscale.conf
  sysctl -p /etc/sysctl.d/99-tailscale.conf >/dev/null
  tailscale up --auth-key="$(cat "${TSKEY}")" --advertise-routes=192.168.1.0/24
  ufw allow in on tailscale0 >/dev/null 2>&1 || true
  ufw reload >/dev/null 2>&1 || true
  rm -f "${TSKEY}"
  log "Tailscale activo. Aprueba en la consola de Tailscale la ruta 192.168.1.0/24."
else
  warn "No hay ${TSKEY}; Tailscale queda pendiente."
fi

# ------------------------------------------------------------------ hardening
log "Aplicando hardening al head..."
bash "${SCRIPT_DIR}/harden_node.sh"
log "Aplicando hardening a los workers..."
ansible ray_workers -i "${REPO}/ansible/inventory/hosts.yml" -b \
  -m script -a "${SCRIPT_DIR}/harden_node.sh"

# Los secretos ya están instalados en pc01; no se necesitan en el USB.
rm -f "${PRIV}" "${SCRIPT_DIR}/secrets/cluster.env"

log "===== LISTO ====="
echo "Head:      ${HEAD_IP}"
echo "Jupyter:   http://${HEAD_IP}:8888/"
echo "Ray:       http://${HEAD_IP}:8265"
echo "SSH:       ssh -i ~/.ssh/labcluster trainer@${HEAD_IP}"
echo
echo "Tailscale: aprueba la subnet route 192.168.1.0/24 en la consola."
echo "Luego, desde tu portátil con Tailscale:"
echo "  ssh -i ~/.ssh/labcluster trainer@${HEAD_IP}"
