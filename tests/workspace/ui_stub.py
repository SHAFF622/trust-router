"""
A stand-in for the workspace backend, for trying the Workspace page by hand.

It lives under tests/ so it never ships with the hosted site, and nothing in
the app imports it. It plays a scripted turn that follows the
session shape in docs/superpowers/specs/2026-11-29-research-workspace-design.md
(plan, then evidence, claim, safety and answer steps over about five seconds),
so the page's running and finished states can be seen without a model or a key.

    PORT=8802 .venv/bin/python tests/workspace/ui_stub.py     then http://localhost:8802

A question with "fail" in it makes the claim step fail; one with "tamper" edits a
run-log entry after the turn, so the chain check reports where it broke.
"""

from __future__ import annotations

import hashlib
import json
import os
import runpy
import sys
import threading
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SESSIONS: dict[str, dict] = {}
LOCK = threading.Lock()


def _canon(entry: dict) -> str:
    return json.dumps({k: v for k, v in entry.items() if k != "hash"}, sort_keys=True, separators=(",", ":"))


def _append(session: dict, **entry) -> None:
    log = session["log"]
    prev = log[-1]["hash"] if log else ""
    e = {"seq": len(log) + 1, "time": time.time(), "session": session["id"], **entry, "prev": prev}
    e["hash"] = hashlib.sha256((prev + _canon(e)).encode()).hexdigest()
    log.append(e)


def verify_session(session: dict) -> int | None:
    return verify(session["log"])


def verify(log: list) -> int | None:
    prev = ""
    for e in log:
        if e.get("prev") != prev or e.get("hash") != hashlib.sha256((prev + _canon(e)).encode()).hexdigest():
            return e.get("seq")
        prev = e["hash"]
    return None


def load(sid: str) -> dict | None:
    with LOCK:
        s = SESSIONS.get(sid)
        return json.loads(json.dumps(s)) if s else None


def list_sessions() -> list[dict]:
    with LOCK:
        return sorted(({"id": s["id"], "title": s["title"], "created": s["created"]} for s in SESSIONS.values()),
                      key=lambda x: -x["created"])


def _topic() -> dict:
    try:
        return json.loads((ROOT / "data/topics/bpc-157.json").read_text())
    except (OSError, ValueError):
        return {"papers": [], "votes": [], "tier": "CHECK", "trust": 0.5, "stats": {}}


def _play(sid: str, ti: int, question: str, hosted: bool) -> None:
    topic = _topic()
    pmids = [p["pmid"] for p in topic.get("papers", [])[:3]] or ["43065586"]

    def edit(fn):
        with LOCK:
            fn(SESSIONS[sid], SESSIONS[sid]["turns"][ti])

    plan = [("evidence", {"compound": "BPC-157"}, "Find what the papers on BPC-157 add up to."),
            ("claim", {"text": "BPC-157 heals tendons in humans"}, "Trace the claim in the question to its sources."),
            ("safety", {"compound": "BPC-157"}, "The question asks if it is safe."),
            ("answer", {"compound": "BPC-157"}, "Answer from the papers read.")]
    labels = {"evidence": "Read the evidence", "claim": "Trace the claim", "safety": "Safety record",
              "answer": "Write the answer"}
    t0 = time.time()
    edit(lambda s, t: (t["steps"][0].update(state="running", started=t0),
                       _append(s, turn=ti + 1, step_id=f"t{ti + 1}-s0", event="start", tool="plan",
                               args={"spend_cap": 1.0}, result=None, files=[], ms=None)))
    time.sleep(0.5)
    fallback = "fallback" in question.lower()
    ms0 = int((time.time() - t0) * 1000)
    edit(lambda s, t: (t.update(plan={"tools": [{"tool": a, "args": b, "why": c} for a, b, c in plan],
                                      "source": "fallback" if fallback else "model",
                                      **({"reason": "the model named an unknown tool"} if fallback else {})}),
                       t["steps"][0].update(state="done", ms=ms0, summary="4 steps"),
                       t["steps"].extend({"id": f"t{ti + 1}-s{i + 1}", "tool": a, "label": labels[a],
                                          "state": "pending", "started": None, "ms": None, "summary": "",
                                          "input": b, "output_preview": "", "files": [], "progress": None,
                                          "cached": False, "error": None} for i, (a, b, _) in enumerate(plan)),
                       t["notebook"].append({"step_id": f"t{ti + 1}-s0", "by": "code" if fallback else "model",
                                             "text": "Plan: " + "; ".join(f"{a}: {c}" for a, _, c in plan)}),
                       _append(s, turn=ti + 1, step_id=f"t{ti + 1}-s0", event="end", tool="plan", args=None,
                               result={"spend": 0.001}, files=[], ms=ms0)))

    def run(i, work, seconds, summary, output="", files=(), cached=False, fail=None, notes="", progress=None):
        i += 1   # steps[0] is the plan
        sid_ = f"t{ti + 1}-s{i}"
        t0 = time.time()
        edit(lambda s, t: (t["steps"][i].update(state="running", started=t0),
                           _append(s, turn=ti + 1, step_id=sid_, event="start", tool=work,
                                   args=t["steps"][i]["input"], result=None, files=[], ms=None)))
        if progress:
            for k in range(1, progress + 1):
                time.sleep(seconds / progress)
                edit(lambda s, t: t["steps"][i].update(progress={"done": k, "total": progress},
                                                       summary=f"Reading paper {k} of {progress}"))
        else:
            time.sleep(seconds)
        ms = int((time.time() - t0) * 1000)
        if fail:
            edit(lambda s, t: (t["steps"][i].update(state="failed", ms=ms, error=fail, summary="The step failed."),
                               _append(s, turn=ti + 1, step_id=sid_, event="fail", tool=work, args=None,
                                       result=fail, files=[], ms=ms)))
            return
        edit(lambda s, t: (t["steps"][i].update(state="done", ms=ms, summary=summary, output_preview=output,
                                                files=list(files), cached=cached),
                           t["notebook"].append({"step_id": sid_, "text": notes, "by": "model"}),
                           _append(s, turn=ti + 1, step_id=sid_, event="end", tool=work, args=None,
                                   result=summary, files=list(files), ms=ms),
                           [_append(s, turn=ti + 1, step_id=sid_, event="file", tool=work, args=None,
                                    result=None, files=[f], ms=None) for f in files]))

    run(0, "evidence", 1.6, f"{len(topic.get('papers', []))} papers, 17 labs, {topic.get('tier')}",
        output=json.dumps({"tier": topic.get("tier"), "trust": topic.get("trust"),
                           "papers": len(topic.get("papers", []))}, indent=1),
        files=["data/topics/bpc-157.json"], cached=True, progress=8,
        notes="A saved graph for BPC-157 exists, so it was loaded rather than read again.")
    run(1, "claim", 1.1, "No human study supports tendon healing; the claim traces to rat studies.",
        output="verdict: UNSUPPORTED in humans\nsources: 3 rat studies",
        fail="TimeoutError: the claim tracer did not answer in 60s" if "fail" in question.lower() else None,
        notes="The question asks about people, so the claim is traced to the population each source studied.")
    run(2, "safety", 0.9, "FDA lists it as a compounding risk; no case report shows harm caused by it.",
        output="reported: 0 FAERS reports\nflagged: FDA 503A category 2",
        notes="Safety was asked about directly, so the FDA lists and case reports were checked.")
    run(3, "answer", 1.2, "Answered from the saved graph, citing 3 papers.",
        notes="The answer may use only the papers read and the counts above.")
    text = (f"Most of the work on BPC-157 comes from one lab, and it is in rats [PMID:{pmids[0]}]. "
            f"No controlled trial in people has been published [PMID:{pmids[min(1, len(pmids) - 1)]}]. "
            f"The FDA lists it as a compounding risk; that is a listing, not a report of harm "
            f"[PMID:{pmids[-1]}].")
    edit(lambda s, t: t.update(answer={"text": text, "cited": pmids, "tier": topic.get("tier"),
                                        "trust": topic.get("trust"), "votes": topic.get("votes", []),
                                        "model": "gpt-4.1 (stub)"}, spend=0.0123, state="done"))
    if "tamper" in question.lower():
        edit(lambda s, t: s["log"][2].update(result="edited by hand"))


def start_turn(session_id: str | None, question: str, hosted: bool) -> str:
    with LOCK:
        if session_id is None:
            session_id = time.strftime("%Y%m%d-%H%M%S-") + os.urandom(3).hex()
            SESSIONS[session_id] = {"id": session_id, "title": question[:80], "created": time.time(),
                                    "turns": [], "log": []}
        s = SESSIONS[session_id]
        s["turns"].append({"question": question, "asked": time.time(),
                           "plan": {"tools": [], "source": None},
                           "steps": [{"id": f"t{len(s['turns']) + 1}-s0", "tool": "plan", "label": "Plan the steps",
                                      "state": "pending", "started": None, "ms": None, "summary": "",
                                      "input": {"question": question}, "output_preview": "", "files": [],
                                      "progress": None, "cached": False, "error": None}],
                           "notebook": [], "answer": None, "spend": 0.0, "state": "running"})
        ti = len(s["turns"]) - 1
    threading.Thread(target=_play, args=(session_id, ti, question, hosted), daemon=True).start()
    return session_id


def _install() -> None:
    """Put this stand-in where app.py looks for the real workspace modules."""
    pkg = sys.modules.get("workspace") or types.ModuleType("workspace")
    for name, attrs in {"agent": {"start_turn": start_turn, "load_session": load},
                        "store": {"load": load, "list_sessions": list_sessions},
                        "runlog": {"verify": verify, "verify_session": verify_session}}.items():
        mod = types.ModuleType(f"workspace.{name}")
        mod.__dict__.update(attrs)
        sys.modules[f"workspace.{name}"] = mod
        setattr(pkg, name, mod)
    sys.modules["workspace"] = pkg


if __name__ == "__main__":
    _install()
    os.environ.setdefault("OPENAI_API_KEY", "stub-not-used")   # app.py refuses to start with no model at all
    sys.path.insert(0, str(ROOT))
    sys.argv = [str(ROOT / "app.py")]
    runpy.run_path(str(ROOT / "app.py"), run_name="__main__")
