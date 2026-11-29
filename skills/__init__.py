"""
Agent skills, vendored from K-Dense-AI/scientific-agent-skills (see LICENSE-kdense.md).

A skill is a SKILL.md file of plain guidance for the model. `load` hands it back as
text, trimmed to a budget so it cannot crowd out the task.
"""

from __future__ import annotations

import re
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(name: str, max_chars: int = 4000) -> str:
    """The text of skills/<name>/SKILL.md, cut to max_chars. Empty string if it is missing."""
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", name or ""):
        return ""
    path = HERE / name / "SKILL.md"
    try:
        return path.read_text(encoding="utf-8")[:max(0, max_chars)]
    except OSError:
        return ""
