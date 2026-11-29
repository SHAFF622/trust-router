"""
Workspace sessions, one JSON file each: data/sessions/<id>.json.

The shape is the contract with the page (see the "Data shape" section of
docs/superpowers/specs/2026-11-29-research-workspace-design.md):
{id, title, created, turns: [...], log: [...]}.

Session files hold the asker's questions, so git ignores them and Vercel never
uploads them. On Vercel only /tmp can be written to, so sessions go there.

Writes are atomic (a temp file, then a rename) and go through one lock, the
same pattern as evidence/topics.py: the page polls a session every 500 ms
while a turn runs, and must never read half a file. Ids are made here and
checked on every read, so a request cannot reach outside the folder.
"""

from __future__ import annotations

import json
import os
import re
import secrets
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SESSIONS = ROOT / "data" / "sessions"
DIR = Path("/tmp/trust-router-sessions") if os.environ.get("VERCEL") else SESSIONS
LOCK = threading.RLock()   # re-entrant: the agent changes a session and saves it under one hold
ID = re.compile(r"[0-9]{8}-[0-9]{6}-[0-9a-f]{6}")
MAX_TITLE = 80


def valid_id(sid) -> bool:
    """Only what new_id() could produce: no dots, slashes or other ways out of the folder."""
    return isinstance(sid, str) and ID.fullmatch(sid) is not None


def new_id() -> str:
    """'20261129-141503-a1b2c3': sorts by time, and the random tail keeps two at once apart."""
    return f"{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(3)}"


def _path(sid: str, folder: Path | None = None) -> Path:
    if not valid_id(sid):
        raise ValueError("That is not a session id.")
    folder = folder or DIR
    p = (folder / f"{sid}.json").resolve()
    if p.parent != folder.resolve():
        raise ValueError("That is not a session id.")
    return p


def new_session(title: str, folder: Path | None = None) -> dict:
    """A new, saved, empty session titled with the first words of `title`."""
    title = " ".join((title or "").split())
    if len(title) > MAX_TITLE:
        title = title[:MAX_TITLE - 1].rsplit(" ", 1)[0] + "…"
    session = {"id": new_id(), "title": title or "Untitled", "created": time.time(), "turns": [], "log": []}
    save(session, folder)
    return session


def load(sid: str, folder: Path | None = None) -> dict | None:
    """The saved session, or None if `sid` is not a session id or there is no such session."""
    try:
        p = _path(sid, folder)
    except ValueError:
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None


def save(session: dict, folder: Path | None = None) -> Path:
    """Write the session in one step, under the lock, so a reader never sees half a file."""
    folder = folder or DIR
    p = _path(session.get("id"), folder)
    with LOCK:
        folder.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=folder, prefix=f".{session['id']}.", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(session, f, indent=1, ensure_ascii=False)
            os.replace(tmp, p)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise
    return p


def list_sessions(folder: Path | None = None) -> list[dict]:
    """Every session, newest first: id, title, created, how many turns, and the last question asked."""
    folder = folder or DIR
    out = []
    for p in folder.glob("*.json") if folder.exists() else []:
        if not valid_id(p.stem):
            continue
        try:
            s = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        turns = s.get("turns") or []
        out.append({"id": p.stem, "title": s.get("title", ""), "created": s.get("created"),
                    "turns": len(turns), "last": turns[-1].get("question", "") if turns else ""})
    return sorted(out, key=lambda x: (x["created"] or 0, x["id"]), reverse=True)
