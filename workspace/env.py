"""
Keys from .env.local, so the laptop app finds the OpenAI key without it being
typed into a shell.

Only the names in ALLOWED are set, and only when the environment does not
already have them: the shell wins. That includes a name exported empty
(`export OPENAI_API_KEY=`): it stays empty and the file's value is not used,
so an empty export is how to switch a key off for one shell. The caller gets
back the names that were set, never a value, and nothing here prints or
raises with a value in it.

Lines are KEY=VALUE (an `export ` in front is allowed); blank lines and lines
starting with # are skipped; a UTF-8 byte-order mark is ignored. One pair of
matching quotes around a value is taken off, and a comment after it
(`"value"  # note`) is dropped. An unquoted value ends at a # that follows
whitespace (`value # note`); a # with no space before it is part of the value.

Call it before importing evidence.llm: that module reads EVIDENCE_LOCAL_URL
and EVIDENCE_LOCAL_MODEL once, at import.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ALLOWED = ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "EVIDENCE_LOCAL_URL", "EVIDENCE_LOCAL_MODEL",
           "LIVE_PASSWORD")


def _value(raw: str) -> str:
    v = raw.strip()
    if v[:1] in ("'", '"'):
        end = v.find(v[0], 1)
        if end > 0:
            rest = v[end + 1:].strip()
            if not rest or rest.startswith("#"):
                return v[1:end]
        return v
    return re.split(r"\s#", v, maxsplit=1)[0].strip()


def load(path: str | os.PathLike = ".env.local") -> list[str]:
    """
    Set the allowed keys from `path` (relative paths are taken from the repo
    root) that are not set yet. Returns the names set. A missing or unreadable
    file sets nothing.
    """
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    try:
        lines = p.read_text(encoding="utf-8-sig").splitlines()
    except (OSError, UnicodeDecodeError):
        return []
    names: list[str] = []
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, raw = line.split("=", 1)
        name = name.strip()
        if name.startswith("export "):
            name = name[len("export "):].strip()
        value = _value(raw)
        if name not in ALLOWED or not value or name in os.environ:
            continue
        os.environ[name] = value
        names.append(name)
    return names
