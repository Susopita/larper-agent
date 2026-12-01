#!/usr/bin/env bash
# =============================================================================
# check_health.sh - Diagnóstico de hardware/salud para las PCs del clúster.
#
# Uso:
#   sudo bash check_health.sh
#   sudo bash check_health.sh --stress     # añade 2 min de CPU/RAM
#   bash check_health.sh --out /ruta/reporte.log
#
# No instala paquetes ni modifica configuración. Los chequeos que necesitan
# smartctl/dmidecode/ethtool/sensors se omiten si la herramienta no existe.
# Pensado para Ubuntu 22.04/24.04; también se puede ejecutar en la Mac para
# probar el script (mostrará "no disponible" en las herramientas Linux).
# =============================================================================

set -uo pipefail

HOST="$(hostname -s 2>/dev/null || hostname)"
STRESS=0
OUT=""
while [ $# -gt 0 ]; do
  case "$1" in
    --stress) STRESS=1 ;;
    --out) shift; OUT="${1:-}" ;;
    -h|--help)
      sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *) echo "Opción desconocida: $1" >&2; exit 2 ;;
  esac
  shift
done

if [ -z "$OUT" ]; then
  OUT="$PWD/stk-health-${HOST}-$(date +%Y%m%d-%H%M%S).log"
fi
if ! touch "$OUT" 2>/dev/null; then
  OUT="/tmp/stk-health-${HOST}-$(date +%Y%m%d-%H%M%S).log"
  touch "$OUT" 2>/dev/null || { echo "No puedo escribir el reporte en $OUT" >&2; exit 1; }
fi
exec > >(tee "$OUT") 2>&1

if [ "$(id -u)" -eq 0 ]; then
  SUDO=""
elif command -v sudo >/dev/null 2>&1; then
  SUDO="sudo"
else
  SUDO=""
fi
run_priv() {
  if [ -n "$SUDO" ]; then
    $SUDO "$@"
  else
    "$@"
  fi
}

section() { printf '\n===== %s =====\n' "$*"; }
note()    { printf '%s\n' "$*"; }
warn()    { printf '[REVISAR] %s\n' "$*"; }
have()    { command -v "$1" >/dev/null 2>&1; }

note "Reporte de salud del clúster"
note "Host: $HOST"
note "Fecha: $(date -Is 2>/dev/null || date)"
note "Reporte: $OUT"

section "Sistema"
if [ -r /etc/os-release ]; then
  . /etc/os-release
  note "OS: ${PRETTY_NAME:-desconocido}"
fi
note "Kernel: $(uname -r)"
note "Arquitectura: $(uname -m)"
note "Uptime: $(uptime -p 2>/dev/null || uptime)"
if command -v getconf >/dev/null 2>&1; then
  note "glibc: $(getconf GNU_LIBC_VERSION 2>/dev/null || echo 'n/d')"
fi
if command -v systemctl >/dev/null 2>&1; then
  failed="$(systemctl --failed --no-legend --no-pager 2>/dev/null | head -20)"
  if [ -n "$failed" ]; then
    warn "Servicios systemd fallidos:"
    printf '%s\n' "$failed"
  else
    note "Servicios systemd fallidos: ninguno"
  fi
fi

section "CPU"
if command -v lscpu >/dev/null 2>&1; then
  lscpu | grep -E 'Architecture|Model name|^CPU\(s\)|Thread|Core|Socket|Virtualization|Hypervisor|CPU max MHz' || true
else
  warn "lscpu no disponible"
fi
note "nproc: $(nproc 2>/dev/null || echo 'n/d')"

section "Memoria"
if command -v free >/dev/null 2>&1; then
  free -h
fi
if have dmidecode && { [ "$(id -u)" -eq 0 ] || $SUDO -n true 2>/dev/null; }; then
  note "Módulos de memoria (resumen):"
  run_priv dmidecode -t memory 2>/dev/null |
    awk -F: '/^[[:space:]]*Size:/{gsub(/^[ \t]+|[ \t]+$/,"",$2); if ($2 != "No Module Installed") print "  "$2}' |
    head -20
else
  note "dmidecode: se necesitan permisos root para el detalle de slots"
fi

section "GPU"
if have nvidia-smi; then
  nvidia-smi --query-gpu=name,memory.total,driver_version,temperature.gpu,power.draw,utilization.gpu --format=csv,noheader 2>/dev/null || nvidia-smi -L
  nvidia-smi -L 2>/dev/null | head -10
else
  warn "nvidia-smi no disponible; comprobando PCI:"
  if have lspci; then
    lspci -nn | grep -Ei 'vga|3d|display|nvidia' || true
  fi
fi

section "Discos y SMART"
if have lsblk; then
  lsblk -o NAME,MODEL,SIZE,TYPE,FSTYPE,MOUNTPOINTS 2>/dev/null || lsblk -o NAME,MODEL,SIZE,TYPE,FSTYPE,MOUNTPOINT
else
  warn "lsblk no disponible"
fi
if have df; then
  df -h / /data /srv/dldata 2>/dev/null || df -h /
  df -i / 2>/dev/null || true
fi
if have smartctl; then
  disks=()
  while IFS= read -r d; do
    [ -n "$d" ] && disks+=("$d")
  done < <(lsblk -dn -o NAME,TYPE 2>/dev/null | awk '$2=="disk"{print $1}')
  if [ ${#disks[@]} -eq 0 ]; then
    warn "No se encontraron discos físicos en lsblk"
  fi
  for disk in "${disks[@]}"; do
    note "--- /dev/$disk ---"
    run_priv smartctl -H "/dev/$disk" 2>&1 | grep -Ei 'SMART overall|result|PASSED|FAILED|error|unavailable' | head -10 || true
  done
else
  warn "smartctl no instalado; no se puede leer SMART (instala smartmontools)"
fi

section "Red"
if have ip; then
  ip -br link 2>/dev/null || ip link
  note "Rutas:"
  ip route 2>/dev/null | head -20
  note "Direcciones:"
  ip -4 -br addr 2>/dev/null || ip -4 addr
  iface="$(ip route 2>/dev/null | awk '/default/{print $5; exit}')"
  if [ -n "${iface:-}" ]; then
    if have ethtool; then
      note "Enlace $iface:"
      ethtool "$iface" 2>/dev/null | grep -E 'Speed|Duplex|Link detected|Auto-negotiation' || true
    else
      note "Enlace $iface (sysfs): $(cat /sys/class/net/$iface/speed 2>/dev/null || echo '?') Mbps, duplex=$(cat /sys/class/net/$iface/duplex 2>/dev/null || echo '?')"
    fi
    note "Estadísticas $iface:"
    ip -s link show "$iface" 2>/dev/null | tail -8
  fi
else
  warn "ip no disponible"
fi
if have ping; then
  if ping -c 3 -W 1 192.168.1.1 >/dev/null 2>&1; then
    note "Ping gateway 192.168.1.1: OK"
  else
    warn "Ping gateway 192.168.1.1: sin respuesta"
  fi
fi

section "Errores del kernel"
if have dmesg && { [ "$(id -u)" -eq 0 ] || $SUDO -n true 2>/dev/null; }; then
  run_priv dmesg -T --level=err,warn 2>/dev/null | tail -40
  if [ -z "$(run_priv dmesg -T --level=err,warn 2>/dev/null | tail -1)" ]; then
    note "Sin errores/warnings recientes en dmesg"
  fi
else
  note "dmesg: se necesitan permisos root"
fi
if have journalctl; then
  note "journalctl -p 3 (boot actual):"
  run_priv journalctl -p 3 -b --no-pager 2>/dev/null | tail -30 || true
fi

section "Temperaturas"
if have sensors; then
  sensors 2>/dev/null | head -30
else
  note "sensors no instalado (opcional: lm-sensors)"
fi
if have nvidia-smi; then
  nvidia-smi --query-gpu=temperature.gpu,temperature.memory,power.draw,power.limit --format=csv 2>/dev/null || true
fi

section "Identidad del usuario del clúster"
if id trainer >/dev/null 2>&1; then
  id trainer
  uid="$(id -u trainer)"
  if [ "$uid" -ne 1004 ]; then
    warn "trainer tiene UID $uid; el estándar del clúster es 1004"
  fi
else
  note "trainer no existe todavía (normal antes del bootstrap)"
fi

section "Resumen / huella"
cpu="$(lscpu 2>/dev/null | awk -F: '/Model name/{gsub(/^[ \t]+/,"",$2); print $2; exit}')"
cores="$(nproc 2>/dev/null || echo '?')"
ram="$(free -h 2>/dev/null | awk '/^Mem:/{print $2; exit}')"
gpu="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | paste -sd ',' -)"
disk="$(lsblk -dn -o MODEL,SIZE 2>/dev/null | paste -sd ';' -)"
note "CPU=${cpu:-?}"
note "Cores=${cores}"
note "RAM=${ram:-?}"
note "GPU=${gpu:-no-detectada}"
note "Discos=${disk:-?}"
note "Llave UID trainer=${uid:-no-existe}"
note "Reporte completo: $OUT"

if [ "$STRESS" -eq 1 ]; then
  section "Estrés CPU/RAM (2 min)"
  if have stress-ng; then
    run_priv stress-ng --cpu "${cores}" --vm 2 --vm-bytes 70% --timeout 120s --metrics-brief
  else
    warn "stress-ng no instalado; instala stress-ng para el test de estrés"
  fi
fi

note ""
note "Fin del reporte. Si aparece [REVISAR], anota el mensaje y revisa ese componente."
