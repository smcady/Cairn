#!/usr/bin/env bash
# Cairn plugin bootstrap: creates/updates the Python venv in CLAUDE_PLUGIN_DATA.
# Called on SessionStart and by run-mcp.sh; a lock keeps concurrent callers from racing.
set -euo pipefail

PLUGIN_ROOT="${CLAUDE_PLUGIN_ROOT:?}"
DATA_DIR="${CLAUDE_PLUGIN_DATA:?}"
VENV_DIR="${DATA_DIR}/.venv"
PYPROJECT="${PLUGIN_ROOT}/pyproject.toml"
CACHED_ROOT="${DATA_DIR}/.plugin_root"
CACHED_PYPROJECT="${DATA_DIR}/pyproject.toml"
# The voyage extra is always installed: a VOYAGE_API_KEY in .env.local selects Voyage, and
# falling back to local embeddings would delete the stored Voyage embeddings.
INSTALL_SPEC="${PLUGIN_ROOT}[voyage]"
CACHED_SPEC="${DATA_DIR}/.install_spec"
LOCK_DIR="${DATA_DIR}/.bootstrap.lock"

needs_install() {
    [ ! -f "${CACHED_ROOT}" ] || [ "$(cat "${CACHED_ROOT}")" != "${PLUGIN_ROOT}" ] && return 0
    ! diff -q "${PYPROJECT}" "${CACHED_PYPROJECT}" >/dev/null 2>&1 && return 0
    [ "$(cat "${CACHED_SPEC}" 2>/dev/null)" != "${INSTALL_SPEC}" ] && return 0
    [ ! -x "${VENV_DIR}/bin/python" ] && return 0
    return 1
}

needs_install || exit 0

mkdir -p "${DATA_DIR}"
# mkdir is atomic; wait up to 5 minutes for another installer, then assume it died.
for _ in $(seq 1 300); do
    mkdir "${LOCK_DIR}" 2>/dev/null && break
    sleep 1
done
mkdir -p "${LOCK_DIR}"
trap 'rmdir "${LOCK_DIR}" 2>/dev/null || true' EXIT

if needs_install; then
    python3 -m venv "${VENV_DIR}" 2>/dev/null || python -m venv "${VENV_DIR}"
    "${VENV_DIR}/bin/pip" install --quiet --disable-pip-version-check "${INSTALL_SPEC}" >&2
    cp "${PYPROJECT}" "${CACHED_PYPROJECT}"
    echo "${INSTALL_SPEC}" > "${CACHED_SPEC}"
    echo "${PLUGIN_ROOT}" > "${CACHED_ROOT}"
fi
