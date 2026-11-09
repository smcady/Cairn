#!/usr/bin/env bash
# Launches the Cairn MCP server from the plugin venv, installing it first if needed.
set -euo pipefail

VENV="${CLAUDE_PLUGIN_DATA:?}/.venv"
bash "${CLAUDE_PLUGIN_ROOT:?}/scripts/bootstrap.sh"
exec "${VENV}/bin/python" -m cairn.mcp_server "$@"
