#!/usr/bin/env bash
# Runs a Cairn hook script with the plugin venv; exits quietly if the venv isn't installed yet.
VENV_PY="${CLAUDE_PLUGIN_DATA:-}/.venv/bin/python"
[ -x "${VENV_PY}" ] || exit 0
exec "${VENV_PY}" "$@"
