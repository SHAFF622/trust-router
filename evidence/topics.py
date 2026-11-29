"""
Saved compound graphs and the chat kept beside each one.

A topic is one compound's evidence graph saved as data/topics/<slug>.json, with
two extras added here: "safety" (the safety record, fetched once and kept) and
"chat" (every question asked about it, and each answer with what it cited).

On Vercel only /tmp can be written to, so there the saved graphs are read from
the repo and every write (chat history, a fresh safety record) goes to /tmp,
the same way app.py moves the paper cache. A copy in the write folder wins over
the one in the repo.

Writes are atomic (a temp file, then a rename) and go through one lock, so two
questions asked at once cannot lose each other's history.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import threading
import time
from pathlib import Path

from evidence import chat

ROOT = Path(__file__).resolve().parent.parent
TOPICS = ROOT / "data" / "topics"
WRITE_DIR = Path("/tmp/trust-router-topics") if os.environ.get("VERCEL") else TOPICS
LOCK = threading.Lock()
MAX_QUESTION = 500
SLUG = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


def slug(compound: str) -> str:
    """'BPC-157' -> 'bpc-157'. Lowercase, anything else becomes '-'. ValueError if nothing is left."""
    s = re.sub(r"[^a-z0-9]+", "-", (compound or "").lower()).strip("-")[:80]
    if not s:
        raise ValueError("Type a compound name first.")
    return s


def valid_slug(s: str) -> bool:
    """Only what slug() could produce: no dots, slashes or other ways out of the folder."""
    return isinstance(s, str) and len(s) <= 80 and SLUG.fullmatch(s) is not None


def _path(folder: Path, s: str) -> Path:
    if not valid_slug(s):
        raise ValueError("That is not a topic name.")
    p = (folder / f"{s}.json").resolve()
    if p.parent != folder.resolve():
        raise ValueError("That is not a topic name.")
    return p


def load(s: str, read_dirs: tuple[Path, ...] | None = None) -> dict | None:
    """The saved topic, or None if there is none."""
    for folder in read_dirs or (WRITE_DIR, TOPICS):
        p = _path(folder, s)
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
    return None


def save(s: str, topic: dict, folder: Path | None = None) -> Path:
    """Write the topic in one step, so a reader never sees half a file."""
    folder = folder or WRITE_DIR
    p = _path(folder, s)
    folder.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=folder, prefix=f".{s}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(topic, f, indent=1, ensure_ascii=False)
        os.replace(tmp, p)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return p


def listing(read_dirs: tuple[Path, ...] | None = None) -> list[dict]:
    """Every saved topic: slug, compound, tier and how many papers were read."""
    seen: dict[str, dict] = {}
    for folder in read_dirs or (WRITE_DIR, TOPICS):
        for p in sorted(folder.glob("*.json")) if folder.exists() else []:
            if p.stem in seen or not valid_slug(p.stem):
                continue
            try:
                t = json.loads(p.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            seen[p.stem] = {"slug": p.stem, "compound": t.get("compound", p.stem),
                            "tier": t.get("tier"), "papers": (t.get("stats") or {}).get("papers")}
    return list(seen.values())


def safety_names(topic: dict) -> list[str]:
    """The compound's other names, leaving out search expressions such as '"PL-10" AND pentadecapeptide'."""
    return [x for x in topic.get("synonyms") or [] if '"' not in x and " AND " not in x]


def with_safety(s: str, topic: dict, record, folder: Path | None = None) -> dict:
    """
    The topic with its safety record, fetched once (`record` is safety.record)
    and kept in the file. A failed fetch is reported, not saved, so the next
    load tries again.
    """
    if "safety" in topic:
        return topic
    try:
        rec = record(topic.get("compound", s), safety_names(topic))
    except Exception as e:  # noqa: BLE001 - the graph is still worth showing without it
        return {**topic, "safety_error": f"The safety record could not be fetched ({e.__class__.__name__})."}
    with LOCK:
        fresh = load(s, (folder,) if folder else None) or topic
        fresh["safety"] = rec
        save(s, fresh, folder)
    return fresh


def ask(s: str, question: str, llm, family: str, folder: Path | None = None,
        read_dirs: tuple[Path, ...] | None = None, fallback: str | None = None) -> dict:
    """
    Answer a question about topic `s` and add both turns to its history.

    The model call happens outside the lock; only reading and writing the file
    is inside it, and the file is read again there so a turn saved meanwhile
    is kept. `fallback` is the family to retry on once if `family` raises.
    """
    question = (question or "").strip()[:MAX_QUESTION]
    if not question:
        raise ValueError("Type a question first.")
    topic = load(s, read_dirs)
    if topic is None:
        raise LookupError("There is no saved graph for this compound.")
    got = chat.answer(topic, topic.get("chat") or [], question, llm, family=family, fallback=fallback)
    now = time.time()
    turns = [{"role": "user", "content": question, "at": now},
             {"role": "assistant", "content": got["answer"], "cited": got["cited"],
              "model": got["model"], "at": now}]
    with LOCK:
        fresh = load(s, read_dirs) or topic
        fresh["chat"] = (fresh.get("chat") or []) + turns
        save(s, fresh, folder)
    return {**got, "chat": fresh["chat"]}
