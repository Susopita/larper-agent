#!/usr/bin/env bash
# =============================================================================
# mac_ansible_setup.sh - (Mac) Instala Ansible en .local/ansible-venv.
# No requiere Homebrew; usa el Python del sistema (/usr/bin/python3).
#
#   bash scripts/mac_ansible_setup.sh
# =============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="${REPO_ROOT}/.local/ansible-venv"
PYTHON_BIN="${MAC_ANSIBLE_PYTHON:-/usr/bin/python3}"

log()  { printf '\n\033[1;34m[stk-ansible]\033[0m %s\n' "$*"; }
die()  { printf '\n\033[1;31m[stk-ansible][error]\033[0m %s\n' "$*" >&2; exit 1; }

[[ "$(uname -s)" == "Darwin" ]] || die "Este script es solo para macOS."
[[ -x "${PYTHON_BIN}" ]] || PYTHON_BIN="$(command -v python3 || true)"
[[ -n "${PYTHON_BIN}" && -x "${PYTHON_BIN}" ]] || die "No encontré un python3 utilizable."

log "Usando $("${PYTHON_BIN}" --version 2>&1) (${PYTHON_BIN})."
mkdir -p "${REPO_ROOT}/.local"
if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
  log "Creando venv de Ansible en ${VENV_DIR}..."
  rm -rf "${VENV_DIR}"
  PYTHONPATH= "${PYTHON_BIN}" -m venv "${VENV_DIR}"
fi

log "Instalando ansible (incluye ansible.posix)..."
PYTHONPATH= "${VENV_DIR}/bin/python" -m pip install --quiet --upgrade pip
PYTHONPATH= "${VENV_DIR}/bin/python" -m pip install --quiet ansible uv

if ! PYTHONPATH= "${VENV_DIR}/bin/ansible-galaxy" collection list 2>/dev/null | grep -q "ansible.posix"; then
  PYTHONPATH= "${VENV_DIR}/bin/ansible-galaxy" collection install ansible.posix
fi

log "Ansible listo:"
PYTHONPATH= "${VENV_DIR}/bin/ansible-playbook" --version | head -2
