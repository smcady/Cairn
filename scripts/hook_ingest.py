#!/usr/bin/env python3
"""
Claude Code Stop hook: prompt Claude to classify cognitive events via cairn_classify.

On each turn:
- If stop_hook_active is true: allow stop (prevents infinite loop)
- If cairn_classify was already called this turn: allow stop
- Otherwise: return a block decision asking Claude to call cairn_classify

No Cairn imports — this runs as a lightweight process before any venv is needed.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


BLOCK_REASON = (
    "Classify cognitive events from this conversation turn. "
    "Call cairn_classify with any durable events: NEW_PROPOSITION, SUPPORT, "
    "CONTRADICTION, REFINEMENT, NEW_QUESTION, QUESTION_RESOLVED, CONNECTION, "
    "TENSION_IDENTIFIED, TERRITORY_IDENTIFIED, REFRAME, SYNTHESIS, ABANDONMENT. "
    "Describe target nodes in plain text (not IDs). "
    "Pass an empty list if no durable cognitive events occurred this turn."
)


def _turn_has_cairn_classify(transcript_path: str) -> bool:
    """Scan the transcript backward for a cairn_classify tool_use in the current turn.

    Reads the JSONL transcript and looks for a tool_use block with name 'cairn_classify'
    in the most recent assistant message. Stops scanning at the previous user message.
    """
    try:
        lines = Path(transcript_path).read_text().splitlines()
    except OSError:
        return False

    # Walk backward through entries
    seen_assistant = False
    for raw in reversed(lines):
        raw = raw.strip()
        if not raw:
            continue
        try:
            entry = json.loads(raw)
        except json.JSONDecodeError:
            continue

        entry_type = entry.get("type")

        if entry_type == "assistant":
            seen_assistant = True
            msg = entry.get("message", {})
            content = msg.get("content", [])
            if isinstance(content, list):
                for block in content:
                    if (
                        isinstance(block, dict)
                        and block.get("type") == "tool_use"
                        and block.get("name") == "cairn_classify"
                    ):
                        return True

        elif entry_type == "user" and seen_assistant:
            # Reached the user message that preceded this assistant turn — stop
            break

    return False


def main() -> None:
    try:
        data = json.load(sys.stdin)
    except (json.JSONDecodeError, EOFError):
        sys.exit(0)

    # If this is a re-entry after we already blocked, allow stop unconditionally
    if data.get("stop_hook_active"):
        sys.exit(0)

    transcript_path = data.get("transcript_path", "")
    if not transcript_path:
        sys.exit(0)

    if _turn_has_cairn_classify(transcript_path):
        sys.exit(0)

    # cairn_classify not yet called — ask Claude to do it
    print(json.dumps({"decision": "block", "reason": BLOCK_REASON}))
    sys.exit(0)


if __name__ == "__main__":
    main()
