"""Structural checks on plugin packaging that unit tests of the Python code can't catch."""

import json
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_plugin_bootstrap_installs_voyage_extra():
    # A VOYAGE_API_KEY in .env.local selects Voyage; without the package the MCP server crashes.
    assert 'INSTALL_SPEC="${PLUGIN_ROOT}[voyage]"' in (ROOT / "scripts" / "bootstrap.sh").read_text()


def test_runtime_dependencies_have_upper_bounds():
    # Fresh plugin installs resolve from PyPI; an unbounded major bump (mcp 2.x) broke the server.
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    deps = project["dependencies"] + project["optional-dependencies"]["voyage"]
    unbounded = [d for d in deps if "<" not in d]
    assert not unbounded, unbounded


def test_plugin_versions_agree():
    version = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
    plugin = json.loads((ROOT / ".claude-plugin" / "plugin.json").read_text())
    market = json.loads((ROOT / ".claude-plugin" / "marketplace.json").read_text())
    assert plugin["version"] == version
    assert all(p["version"] == version for p in market["plugins"] if p["name"] == "cairn")


def test_hook_timeouts_are_seconds():
    hooks = json.loads((ROOT / "hooks" / "hooks.json").read_text())["hooks"]
    for entries in hooks.values():
        for entry in entries:
            for hook in entry["hooks"]:
                assert hook.get("timeout", 0) <= 60, hook
