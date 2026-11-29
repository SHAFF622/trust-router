"""
The run log: what ran, written by code only, hash-chained.

Each entry is {seq, time, session, turn, step_id, event, tool, args, result,
files, ms, prev, hash}. `prev` is the hash of the entry before it ("0" * 64
for the first), and hash = sha256(prev + the entry's canonical JSON without
its hash). Canonical JSON is sorted keys, no spaces, UTF-8. So changing,
taking out or reordering any entry breaks the chain at that entry, and
verify() names the first seq that no longer checks out.

The chain covers the whole session: a second question's entries carry on
from the first question's last hash. It shows edits; it does not stop
someone who rewrites every hash after theirs, which would need a key kept
off this laptop.

The chain alone cannot show entries cut off the end: what is left still
checks out. So append() also keeps the last hash in the session as "head",
and verify_session() (or verify(log, head=...)) checks the log still ends
there. That catches a cut tail, not someone who cuts it and edits "head" too.
A session saved before "head" existed is checked by the chain alone.
"""

from __future__ import annotations

import hashlib
import json
import time

GENESIS = "0" * 64
EVENTS = ("start", "end", "fail", "skip", "file")
FIELDS = ("turn", "step_id", "event", "tool", "args", "result", "files", "ms")


def _canonical(entry: dict) -> str:
    return json.dumps({k: v for k, v in entry.items() if k != "hash"},
                      sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _hash(prev: str, entry: dict) -> str:
    return hashlib.sha256((prev + _canonical(entry)).encode("utf-8")).hexdigest()


def append(session: dict, **entry) -> dict:
    """
    Add one entry to session["log"] and return it. Pass event (one of EVENTS)
    and any of turn, step_id, tool, args, result, files, ms; seq, time,
    session, prev and hash are filled in here. Values are passed through JSON
    first, so the entry hashed is the entry saved.
    """
    unknown = set(entry) - set(FIELDS)
    if unknown:
        raise TypeError(f"Unknown run log fields: {sorted(unknown)}")
    if entry.get("event") not in EVENTS:
        raise ValueError(f"A run log event is one of {EVENTS}.")
    log = session.setdefault("log", [])
    prev = log[-1]["hash"] if log else GENESIS
    e = {"seq": len(log) + 1, "time": time.time(), "session": session.get("id"),
         "turn": None, "step_id": None, "tool": None, "args": {}, "result": None, "files": [], "ms": None,
         **entry, "prev": prev}
    e = json.loads(json.dumps(e, default=str))
    e["hash"] = _hash(prev, e)
    log.append(e)
    session["head"] = e["hash"]
    return e


def verify(log: list[dict], head: str | None = None) -> int | None:
    """
    The seq of the first entry that does not check out, or None if the whole
    chain holds. With `head` (the session's last hash), a log that no longer
    ends there names the first missing seq: entries were cut off the end.
    """
    prev = GENESIS
    for i, e in enumerate(log or [], 1):
        if not isinstance(e, dict) or e.get("seq") != i or e.get("prev") != prev or e.get("hash") != _hash(prev, e):
            return i
        prev = e["hash"]
    if head is not None and prev != head:
        return len(log or []) + 1
    return None


def verify_session(session: dict) -> int | None:
    """verify() on the session's log, checked against its "head" when it has one."""
    return verify(session.get("log") or [], session.get("head"))
