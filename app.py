"""
Ask a research question, watch the agents work, see what to believe.

    ANTHROPIC_API_KEY=sk-ant-... python3 app.py      then http://localhost:8800

You type a question. Three agents work on it, each given different material so
they fail in different ways:

  Data analyst   Proposes specific findings the question implies, from what it
                 knows. Each one is written as a claim you could check.
  Librarian      Searches published papers for real passages about the question
                 and writes a cited answer. This reuses Quorum's literature
                 code: Europe PMC search, full text from PubMed Central, and
                 passage ranking.
  Critic         Reads each claim with the paper passages beside it and says
                 whether the evidence actually supports it. Never sees who
                 wrote the claim.

Then plain code sorts each claim into act on it, check first, or set aside.
No model assigns a tier; a referee can lower trust but never raise it.

Everything streams to the page as it happens.

The Workspace tab (the default) takes a question in plain words: an agent plans
which of our tools to run (workspace/agent.py), each tool call shows as a step
while it works, and the answer comes last with its tier and cited papers.

The Peptide page works on one compound instead of one question: its papers,
grouped into independent labs and tiered (evidence/graph.py), and a side chat
that answers only from those papers (evidence/chat.py). It runs on the local
model alone, so with no Anthropic or OpenAI key the server still starts, with
only that tab working:

    EVIDENCE_LOCAL_URL=http://localhost:11434/v1 EVIDENCE_LOCAL_MODEL=granite3.1-dense:8b python3 app.py
"""

from __future__ import annotations

import json
import os
import re
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

HERE = Path(__file__).resolve().parent
PORT = int(os.environ.get("PORT", "8800"))
# Keys from .env.local (workspace/env.py), before anything below reads the environment.
# It sets only names that are not set already, and never prints a value.
try:
    from workspace import env as _ws_env
    _ws_env.load(str(HERE / ".env.local"))
except ImportError:
    pass
LABELS = {"ACT_ON": "Act on it", "CHECK": "Check first", "SET_ASIDE": "Set aside"}
# Which AI service to use. If there is an Anthropic key, the agents run on
# Claude, as before. If there is only an OpenAI key, they run on three
# different OpenAI models instead. Three different models still disagree in
# useful ways; three copies of the same model would just agree with each other.
USE_OPENAI = bool(os.environ.get("OPENAI_API_KEY")) and not os.environ.get("ANTHROPIC_API_KEY")
if USE_OPENAI:
    ANALYST, LIBRARIAN, CRITIC = "gpt-4.1", "gpt-4.1-mini", "gpt-4o"
else:
    ANALYST, LIBRARIAN, CRITIC = "claude-sonnet-5-5", "claude-haiku-5-5", "claude-opus-5-5"
# Dollars per million tokens (in, out), so the spending cap counts correctly.
PRICES = {"claude-sonnet-5-5": (2, 10), "claude-haiku-5-5": (0.10, 0.50),
          "claude-opus-5-5": (4, 20),
          "gpt-4.1": (2, 8), "gpt-4.1-mini": (0.40, 1.60), "gpt-4o": (2.50, 10)}

# Quorum already solved paper search, so borrow it rather than writing a worse
# version here. vendor/quorum holds a copy of that one file, so the app works the
# same on this laptop and on the hosted site (see vendor/quorum/__init__.py).
sys.path.insert(0, str(HERE / "vendor"))
try:
    from quorum import literature as LIT
    if os.environ.get("VERCEL"):
        # On Vercel only /tmp can be written to, so the paper cache goes there.
        LIT.CACHE = Path("/tmp/quorum-papers")
except Exception:  # noqa: BLE001 - the app still works without papers
    LIT = None
import knowledge  # noqa: E402 - the world model (Quorum's), optional
import safety  # noqa: E402 - what has been reported about a compound's harms
from evidence import topics  # noqa: E402 - saved compound graphs and their chat
from evidence.llm import LLM, LOCAL_MODEL, LOCAL_URL, OPENAI_CHAT_MODEL, available_families  # noqa: E402
import explain  # noqa: E402 - which check decided each tier, and swarm telemetry

try:
    WORLD = knowledge.open_world()
except Exception:  # noqa: BLE001 - the app works without it, as before
    WORLD = None

# The panel needs an Anthropic or OpenAI key. Without one the server can still
# run the Peptide tab on the local model, and the panel says it needs a key.
PANEL_READY = bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("OPENAI_API_KEY"))
NO_KEY = ("Ask the panel needs an Anthropic or OpenAI key, and this server started without one. "
          "The Peptide tab works without it.")

STATE: dict = {"status": "idle", "question": "", "steps": [], "claims": [],
               "papers": [], "lit_stats": {}, "spend": 0.0, "calls": 0, "error": "",
               "trace": {"shared": [], "lanes": []},
               "panel_ready": PANEL_READY,
               "topic": None}   # the compound on the Peptide tab, and its build steps for the brain view
LOCK = threading.Lock()
PASSAGES = ""  # the paper passages from the last run, so a fix is checked against the same evidence
LIB: dict = {}  # the last paper search, so each finding can be matched to its own best passages


def step(text: str, done: bool = False) -> None:
    with LOCK:
        STATE["steps"].append({"t": text, "done": done, "at": time.time()})
        STATE["tick"] = time.time()   # proof the run is still alive


STALE_AFTER = 180  # seconds without a step before a run counts as dead


def alive() -> bool:
    """Is a run genuinely in progress, or did one die and leave the flag set?"""
    return (STATE.get("status") == "running"
            and time.time() - STATE.get("tick", 0) < STALE_AFTER)


def shared_node(key: str, label: str, agent: str, state: str, detail: str = "") -> None:
    """
    A step every finding shares: reading papers, proposing the findings.

    These sit above the per-finding lanes in the map, because they happen once
    and everything downstream depends on them.
    """
    with LOCK:
        nodes = STATE["trace"]["shared"]
        now = time.time()
        for n in nodes:
            if n["key"] == key:
                n.update(state=state, detail=detail or n["detail"], label=label)
                if state != "running":
                    n["done_at"] = now
                return
        nodes.append({"key": key, "label": label, "agent": agent,
                      "state": state, "detail": detail, "at": now,
                      "done_at": None if state == "running" else now})


def lane(i: int, claim: str) -> dict:
    """One finding's path, from the claim to the tier it ends up in."""
    with LOCK:
        while len(STATE["trace"]["lanes"]) <= i:
            STATE["trace"]["lanes"].append(
                {"claim": "", "steps": [], "tier": None, "trust": None})
        ln = STATE["trace"]["lanes"][i]
        if claim:
            ln["claim"] = claim
            ln.setdefault("at", time.time())
        return ln


def lane_step(i: int, key: str, label: str, agent: str, state: str,
              detail: str = "", vote: int | None = None, why: str = "",
              saw: str = "") -> None:
    """
    One step on a finding's path.

    Beyond what happened, this records who did it, when, how long it took, what
    evidence it was shown, and the reason it gave. A scientist auditing an
    answer needs all five; "the agent decided X" on its own is not checkable.
    """
    ln = lane(i, "")
    now = time.time()
    with LOCK:
        for s in ln["steps"]:
            if s["key"] == key:
                s.update(state=state, label=label, detail=detail or s["detail"], vote=vote)
                if state != "running":
                    s["took"] = round(now - s.get("started", now), 1)
                    s["at"] = now
                if why:
                    s["why"] = why
                if saw:
                    s["saw"] = saw
                return
        ln["steps"].append({"key": key, "label": label, "agent": agent,
                            "state": state, "detail": detail, "vote": vote,
                            "started": now, "at": now, "took": 0,
                            "why": why, "saw": saw})


class Client:
    """
    Talks to Claude, keeps the run inside its budget, and survives a dropped
    connection.

    A single timeout used to end the whole run: one call would hang, the error
    would travel up, and every finding after it was lost. A network blip is no
    reason to throw away work already paid for, so each call gets three tries
    with a growing wait. Errors that retrying cannot fix, such as a bad key,
    fail immediately.
    """

    TRIES = 3
    FATAL = ("AuthenticationError", "PermissionDeniedError",
             "BadRequestError", "NotFoundError")

    def __init__(self, cap: float = 2.0):
        # A call with no answer in two minutes is not coming back. Fail fast
        # and retry rather than holding a dead connection open.
        lib = "openai" if USE_OPENAI else "anthropic"
        try:
            if USE_OPENAI:
                from openai import OpenAI
                self.api = OpenAI(timeout=120.0, max_retries=0)
            else:
                from anthropic import Anthropic
                self.api = Anthropic(timeout=120.0, max_retries=0)
        except ImportError:
            raise RuntimeError(f"The {lib} library is missing from this Python. "
                               f"Run: {sys.executable} -m pip install {lib}") from None
        self.cap = cap

    def ask(self, model: str, prompt: str, max_tokens: int = 900) -> str:
        if STATE["spend"] >= self.cap:
            raise RuntimeError(f"Budget cap of ${self.cap:.2f} reached.")
        for attempt in range(1, self.TRIES + 1):
            try:
                if USE_OPENAI:
                    r = self.api.chat.completions.create(
                        model=model, max_completion_tokens=max_tokens,
                        messages=[{"role": "user", "content": prompt}])
                else:
                    r = self.api.messages.create(
                        model=model, max_tokens=max_tokens,
                        messages=[{"role": "user", "content": prompt}])
                break
            except Exception as e:  # noqa: BLE001 - judged by name, not by type
                name = e.__class__.__name__
                if name in self.FATAL or attempt == self.TRIES:
                    raise
                wait = 2 ** attempt            # 2s, then 4s
                step(f"{model} gave an error ({name}). Next try in {wait}s "
                     f"(try {attempt + 1} of {self.TRIES}).")
                time.sleep(wait)
        pin, pout = PRICES.get(model, (4, 20))
        # The two services name their token counts and answer text differently.
        if USE_OPENAI:
            tin, tout = r.usage.prompt_tokens, r.usage.completion_tokens
            text = r.choices[0].message.content or ""
        else:
            tin, tout = r.usage.input_tokens, r.usage.output_tokens
            text = "".join(b.text for b in r.content if b.type == "text")
        with LOCK:
            STATE["spend"] += (tin * pin + tout * pout) / 1e6
            STATE["calls"] += 1
        return text.strip()


class _Counted:
    """The model client, with each call counted under the role that made it (for the telemetry)."""

    def __init__(self, client, tel):
        self.client, self.tel = client, tel
        self.roles = {ANALYST: "analyst", LIBRARIAN: "librarian", CRITIC: "critic"}

    def ask(self, model: str, prompt: str, max_tokens: int = 900) -> str:
        return self.tel.wrap(self.client.ask, self.roles.get(model, "other"))(model, prompt, max_tokens)


def cycle_node(cycle: int, key: str, label: str, agent: str, state: str,
               detail: str = "") -> None:
    """A step in one round of the loop, for the map to draw."""
    with LOCK:
        cycles = STATE["trace"].setdefault("cycles", [])
        while len(cycles) <= cycle:
            cycles.append({"n": len(cycles) + 1, "nodes": [], "kept": 0, "dropped": 0})
        for n in cycles[cycle]["nodes"]:
            if n["key"] == key:
                n.update(state=state, detail=detail or n["detail"], label=label)
                return
        cycles[cycle]["nodes"].append({"key": key, "label": label, "agent": agent,
                                       "state": state, "detail": detail})


def parse_claims(text: str) -> list[str]:
    out = []
    for line in text.splitlines():
        line = line.strip().lstrip("-*0123456789. ").strip()
        if len(line) > 30:
            out.append(line)
    return out[:6]


def check_claim(c: "Client", i: int, claim: str, passages: str) -> None:
    """
    Check one finding: a second opinion from published papers, a review from a
    different model, and a plain-code test of whether it says anything
    measurable. Then plain code sorts it into a tier.

    This is its own function so that when a person corrects a finding in the
    brain view, exactly these checks re-run on the corrected wording.
    """
    # This finding's own evidence: paper findings about what it names, then the
    # passages that match its words best. Before, every finding got the same
    # first 3,000 characters of passages, whatever it said.
    known = knowledge.known_about(WORLD, claim) if WORLD is not None else []
    own = knowledge.evidence_for(claim, known, LIB, LIT, chars=3000) if (known or LIB) else ""
    passages = own or passages
    # Verifiers stay blind to each other: the librarian and the critic each see the finding and the
    # evidence, never the other's vote. Sharing helps explorers (s³); between verifiers it lets one
    # model's mistake become both votes. tests/test_explain.py checks this.
    step(f"Librarian: checking finding {i} against the papers")
    lane_step(i-1, "lit", "Papers check",
              f"Librarian · {LIBRARIAN}", "running")
    second = c.ask(LIBRARIAN, (
        "Judge whether published work supports this statement. Reply "
        "SUPPORTED, UNSUPPORTED or UNCLEAR, a dash, then under 20 words.\n\n"
        f"Statement: {claim}\n\n"
        f"Passages from papers:\n{passages[:3000] or '(none available)'}"
    ), max_tokens=120)

    step(f"Critic: checking finding {i}")
    lane_step(i-1, "critic", "Critic check",
              f"Critic · {CRITIC}", "running")
    review = c.ask(CRITIC, (
        "You are reviewing a proposed research finding. You do not know "
        "whether it is true. Judge only whether it is specific enough to "
        "test and whether the passages support it. Reply SOUND or SHAKY, "
        "a dash, then under 20 words.\n\n"
        f"Finding: {claim}\n\n"
        f"Passages:\n{passages[:3000] or '(none available)'}"
    ), max_tokens=120)

    votes = []
    if second.upper().startswith("SUPPORTED"):
        votes.append({"c": "papers", "n": "The papers support it", "v": 1, "d": second[:120]})
    elif second.upper().startswith("UNSUPPORTED"):
        votes.append({"c": "papers", "n": "The papers contradict it", "v": -1, "d": second[:120]})
    else:
        votes.append({"c": "papers", "n": "The papers are unclear", "v": 0, "d": second[:120]})

    if review.upper().lstrip().startswith("SHAKY"):
        votes.append({"c": "critic", "n": "The critic rejects it", "v": -1, "d": review[:120]})
    else:
        votes.append({"c": "critic", "n": "The critic accepts it", "v": 1, "d": review[:120]})

    # Is it specific enough that an experiment could settle it?
    testable = any(w in claim.lower() for w in
                   ("increase", "decrease", "higher", "lower", "%", "more", "less",
                    "correlat", "predict", "associat", "reduce", "greater"))
    votes.append({"c": "measurable", "n": "It states something measurable" if testable
                  else "It states nothing measurable",
                  "v": 1 if testable else -1,
                  "d": "It names a direction or an amount that a test can check."
                  if testable else "It names no direction or amount. No test can settle it."})

    # Each check becomes a node on this finding's path, so the map shows
    # exactly which evidence pushed it up or down.
    saw = (f"{len(known)} findings from the world model and "
           f"{len(passages)//1000}k characters of evidence chosen for this finding"
           if known else
           f"{len(STATE['papers'])} papers and "
           f"{len(passages)//1000}k characters of the passages that best match this finding"
           if passages else "no papers")
    lane_step(i-1, "lit", "Papers check", f"Librarian · {LIBRARIAN}",
              "done", votes[0]["n"], votes[0]["v"],
              why=second.strip()[:300], saw=saw)
    lane_step(i-1, "critic", "Critic check", f"Critic · {CRITIC}",
              "done", votes[1]["n"], votes[1]["v"],
              why=review.strip()[:300], saw=f"the finding and {saw}")
    lane_step(i-1, "testable", "Measurable check", "Plain code", "done",
              votes[2]["n"], votes[2]["v"],
              why=votes[2]["d"], saw="only the words of the finding")

    score = sum(v["v"] for v in votes)
    doubts = sum(1 for v in votes if v["v"] < 0)
    tier = explain.swarm_tier(votes)
    # Which check decided it: the tier again with each check removed, and with each saying the opposite.
    cfs = explain.counterfactuals(votes)
    decided = explain.decided_by(votes)
    decisive = [v["c"] for v, cf in zip(votes, cfs) if cf["decisive"]]
    trust = round(max(0, min(1, .5 + score / 6)), 2)
    rule = ("no doubts, and a score of 2 or more" if tier == "ACT_ON"
            else "2 or more doubts" if tier == "SET_ASIDE"
            else "some support and some doubt")
    lane_step(i-1, "route", "Jev router", "Plain code \u00b7 no model", "done",
              f"Score {score:+d} from {len(votes)} checks. {doubts} doubt"
              f"{'' if doubts == 1 else 's'}.", None,
              why=f"Verdict: {LABELS[tier]}. The rule for this verdict is {rule}. "
                  f"An AI model does not choose the verdict. {decided}",
              saw="only the 3 checks above")
    ln = lane(i-1, "")
    with LOCK:
        ln["world"] = [f.id for f in known]  # the world-model findings this finding was judged against
        # The lane steps of the checks that decided the tier, for the brain view to mark.
        ln["decisive"] = [{"papers": "lit", "critic": "critic", "measurable": "testable"}[c] for c in decisive]
        ln["decided_by"] = decided
        ln["tier"], ln["trust"] = tier, trust
        ln["problem"] = any(v["v"] < 0 for v in votes[:2])  # papers or reviewer object
        ln["votes"] = votes
        while len(STATE["claims"]) < i:
            STATE["claims"].append(None)
        STATE["claims"][i-1] = {"text": claim, "tier": tier,
                                "trust": trust, "votes": votes}
        run_id, question = STATE.get("run_id", ""), STATE.get("question", "")
    if WORLD is not None and run_id:
        try:
            WORLD.record_routed(run_id, question, f"{run_id}-{i}-{len(ln.get('fixes', []))}", claim, tier, votes)
        except Exception:  # noqa: BLE001 - storing helps later runs; it must not stop this one
            traceback.print_exc()
    step(f"Finding {i}: {LABELS[tier]}", done=True)


def run(question: str, cap: float) -> None:
    try:
        with LOCK:
            STATE.update({"status": "running", "tick": time.time(), "started": time.time(),
                          "fixing": None,
                          "question": question, "steps": [],
                          "claims": [], "papers": [], "lit_stats": {}, "spend": 0.0, "calls": 0,
                          "error": "", "trace": {"shared": [], "lanes": []},
                          "run_id": f"app-{time.strftime('%Y%m%d-%H%M%S')}", "world": None,
                          "telemetry": None})
        tel = explain.Telemetry()
        c = _Counted(Client(cap), tel)
        global PASSAGES, LIB
        PASSAGES, LIB = "", {}

        # 1. Papers first, so the critic has real evidence to judge against.
        passages = ""
        shared_node("papers", "Searching the papers", "Librarian", "running")
        if LIT is not None:
            step("Librarian: searching the papers")
            try:
                lib = LIT.library(question, extra=12, shelf=False, general=True)
                tel.searched(question)
                with LOCK:
                    # Keep what the panel shows: how well each paper matched,
                    # whether the full text was read, and the best passage.
                    STATE["papers"] = [{
                        "pmid": p.get("pmid", ""),
                        "title": (p.get("title") or "")[:220],
                        "authors": (p.get("authors") or "")[:90],
                        "journal": p.get("journal", ""), "year": p.get("year", ""),
                        "shelf": p.get("shelf", ""),
                        "relevance": p.get("relevance", 0),
                        "full_text": bool(p.get("full_text")),
                        "paragraphs": p.get("paragraphs", 0),
                        "passage": ((p.get("best_passage") or {}).get("text") or "")[:300],
                    } for p in sorted(lib.get("papers", []),
                                      key=lambda x: -x.get("relevance", 0))[:14]]
                    STATE["lit_stats"] = {
                        "papers": len(lib.get("papers", [])),
                        "full": sum(1 for p in lib.get("papers", []) if p.get("full_text")),
                        "passages": len(lib.get("passages", [])),
                        "ranked_for": question,
                    }
                passages = LIT.context_for(lib)[:6000]
                PASSAGES, LIB = passages, lib
                found = (f"{len(lib.get('papers', []))} papers and "
                         f"{len(lib.get('passages', []))} good passages")
                shared_node("papers", "Read the papers", "Librarian", "done", found)
                step(f"Librarian: found {found}", done=True)
            except Exception as e:  # noqa: BLE001 - no internet must not stop the run
                shared_node("papers", "No papers", "Librarian", "skipped",
                            f"The paper search failed ({e.__class__.__name__}).")
                step(f"Librarian: the paper search failed ({e.__class__.__name__}). "
                     f"The run continues without papers.", done=True)
        else:
            shared_node("papers", "No papers", "Librarian", "skipped",
                        "The Quorum paper code is missing.")
            step("Librarian: the Quorum paper code is missing. "
                 "The run continues without papers.", done=True)

        # 1b. The world model reads new passages into findings (each passage once,
        #     ever), so findings about the same things are known in later runs.
        if WORLD is not None and LIB:
            shared_node("world", "Reading into the world model", f"Librarian · {LIBRARIAN}", "running")
            try:
                got = knowledge.learn(WORLD, LIB, c.ask, LIBRARIAN)
                total = WORLD.stats()
                with LOCK:  # what the brain view draws: the findings it holds for this question
                    STATE["world"] = {"findings": knowledge.findings_from(WORLD, got.get("ids", [])),
                                      "stats": total.model_dump()}
                shared_node("world", "World model", f"Librarian · {LIBRARIAN}", "done",
                            f"{got['kept']} new findings from {got['passages']} new passages; "
                            f"{got['skipped']} passages read before. It holds {total.findings} findings "
                            f"from {total.papers} papers.")
                step(f"World model: {got['kept']} new findings, {total.findings} in all", done=True)
            except Exception as e:  # noqa: BLE001 - optional
                shared_node("world", "World model", "Librarian", "skipped",
                            f"Could not read the passages ({e.__class__.__name__}).")

        # 2. The analyst proposes specific, checkable claims.
        shared_node("propose", "Writing findings", f"Analyst · {ANALYST}", "running")
        step("Analyst: writing findings")
        claims = parse_claims(c.ask(ANALYST, (
            "You are a research analyst. For the question below, write 4 to 6 "
            "specific findings that could be true, each one a single sentence "
            "stating something concrete enough to be checked. No hedging, no "
            "preamble, one per line.\n\n"
            f"Question: {question}"
        )))
        shared_node("propose", "Wrote findings", f"Analyst · {ANALYST}", "done",
                    f"{len(claims)} findings. Each finding gets its own checks.")
        step(f"Analyst: wrote {len(claims)} findings", done=True)
        for i, claim in enumerate(claims):
            lane(i, claim)

        # 3. A second opinion on each claim, from a different model family, so
        #    it does not make the same mistakes as the analyst.
        #    The findings are checked at the same time, not one after another:
        #    each check waits on the network, so running them side by side
        #    finishes in roughly the time of the slowest one.
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=max(1, min(6, len(claims)))) as pool:
            list(pool.map(lambda ic: check_claim(c, ic[0], ic[1], passages), enumerate(claims, 1)))

        # How the swarm worked, not just what it answered: calls by role, repeated findings,
        # cost per kept finding, and which checks decided the tiers.
        with LOCK:
            done_claims = [x for x in STATE["claims"] if x]
            lanes = STATE["trace"]["lanes"]
            STATE["telemetry"] = tel.report(
                findings=[x["text"] for x in done_claims],
                kept=sum(1 for x in done_claims if x["tier"] != "SET_ASIDE"),
                spend=STATE["spend"], tiers=[x["tier"] for x in done_claims],
                decisive=[[{"lit": "papers", "testable": "measurable"}.get(k, k) for k in ln.get("decisive", [])]
                          for ln in lanes if ln.get("claim")])
        step("Done", done=True)
        with LOCK:
            STATE["status"] = "done"
    except Exception as e:  # noqa: BLE001 - surface the failure on the page
        traceback.print_exc()
        with LOCK:
            STATE["status"] = "error"
            STATE["error"] = f"{e.__class__.__name__}: {e}"


def fix_claim(i: int, claim: str, cap: float) -> None:
    """
    A person corrected finding i in the brain view. Keep a record of what it
    said before, then re-run only that finding's checks on the new wording.
    Nothing else in the run changes, the same way fixing one wrong step should
    not mean redoing the whole piece of work.
    """
    try:
        ln = lane(i, "")
        with LOCK:
            ln.setdefault("fixes", []).append(
                {"before": ln["claim"], "after": claim, "at": time.time()})
            ln["claim"], ln["steps"], ln["dismissed"] = claim, [], False
            STATE["fixing"], STATE["tick"] = i, time.time()
        step(f"You corrected finding {i+1}. The librarian and the critic check it again.")
        check_claim(Client(cap), i + 1, claim, PASSAGES)
    except Exception as e:  # noqa: BLE001 - show the failure on the page
        traceback.print_exc()
        with LOCK:
            STATE["error"] = f"The fix failed: {e.__class__.__name__}: {e}"
    finally:
        with LOCK:
            STATE["fixing"] = None


# ---- The Peptide tab --------------------------------------------------------

MAX_BODY = 64 * 1024   # bytes of request body either server will read
CHAT_CAP = 0.5   # dollars of Claude or OpenAI per chat answer, at most
_family_seen = (0.0, None)   # (when, family): asking the local server every question is slow


def chat_family() -> str | None:
    """The best model family that can answer right now: Claude, then OpenAI, then the local model, else None."""
    global _family_seen
    if os.environ.get("ANTHROPIC_API_KEY"):
        return "claude"
    if os.environ.get("OPENAI_API_KEY"):
        return "openai"
    if os.environ.get("VERCEL"):
        return None   # a hosted server has no local model to ask
    when, fam = _family_seen
    if time.time() - when > 30:
        fam = "local" if "local" in available_families() else None
        _family_seen = (time.time(), fam)
    return fam


def topic_step(key: str, label: str, state: str) -> None:
    """graph.build's on_step: one stage of the compound build, for the brain view."""
    with LOCK:
        t = STATE.get("topic")
        if t is None:
            return
        now = time.time()
        for s in t["steps"]:
            if s["key"] == key:
                s.update(label=label, state=state, at=now)
                return
        t["steps"].append({"key": key, "label": label, "state": state, "started": now, "at": now})


def topic_summary(topic: dict) -> dict:
    """What the brain view shows about a finished graph: the tier, the votes and the counts behind it."""
    s = topic.get("stats") or {}
    return {"tier": topic.get("tier"), "trust": topic.get("trust"), "votes": topic.get("votes") or [],
            "families": topic.get("families") or [],
            "models": (topic.get("built") or {}).get("models") or {},
            "stats": {k: s.get(k) for k in ("papers", "found", "pubmed_hits", "groups", "all_groups",
                                            "human_papers", "animal_papers", "human_n", "human_trials",
                                            "agreement")},
            "top_groups": [{"label": g["label"], "papers": g["papers"]}
                           for g in (topic.get("groups") or [])[:5]]}


def saved_steps(topic: dict) -> list[dict]:
    """
    The build stages of a graph loaded from disk. They are marked done, with
    the counts the build saved; the brain view plays them in order but knows
    no timings for them (the topic carries "saved": True).
    """
    s, now = topic.get("stats") or {}, time.time()
    steps = [("search", f"Found {s.get('found', s.get('papers', 0))} papers")]
    steps += [(f"extract:{f}", f"Read {s.get('papers', 0)} papers ({f})") for f in topic.get("families") or []]
    steps += [("group", f"{s.get('all_groups', 0)} groups"), ("tier", topic.get("tier") or "")]
    return [{"key": k, "label": label, "state": "done", "started": now, "at": now} for k, label in steps]


def show_topic(slug: str, topic: dict) -> None:
    """Put a saved graph on the brain view, unless a build is running."""
    with LOCK:
        if (STATE.get("topic") or {}).get("status") == "running":
            return
        STATE["topic"] = {"status": "done", "compound": topic.get("compound", slug), "slug": slug,
                          "started": time.time(), "saved": True, "steps": saved_steps(topic),
                          "error": "", "summary": topic_summary(topic)}


def build_topic(compound: str, slug: str) -> None:
    """
    Search again, read, group and tier a compound (minutes), then save it.
    Progress goes to STATE["topic"]. The search skips the cache, so a rebuild
    finds papers published since; the saved safety record and chat are kept.
    """
    from evidence import graph   # only needed for a build
    try:
        llm, t0 = LLM(cap=2.0), time.time()
        g = graph.build(compound, llm=llm, on_step=topic_step, fresh=True)
        g["built"] = {"seconds": round(time.time() - t0, 1), "model_calls": llm.calls,
                      "models": {f: (f"{LOCAL_MODEL} at {LOCAL_URL}" if f == "local" else llm.model(f))
                                 for f in g["families"]},
                      "spend": round(llm.spend, 4), "at": time.strftime("%Y-%m-%d %H:%M")}
        with topics.LOCK:
            old = topics.load(slug) or {}
            if old.get("safety"):
                g["safety"] = old["safety"]   # fetched before; a rebuild does not fetch it again
            topics.save(slug, g)   # the chat lives in its own file and is left as it is
        with LOCK:
            STATE["topic"].update(status="done", summary=topic_summary(g))
    except Exception as e:  # noqa: BLE001 - show the failure on the page
        traceback.print_exc()
        with LOCK:
            STATE["topic"].update(status="error", error=f"{e.__class__.__name__}: {e}")


def topic_get(path: str) -> tuple[int, dict]:
    """GET /api/topics and GET /api/topic/<slug>, as (HTTP status, body)."""
    if path == "/api/topics":
        return 200, {"topics": topics.listing()}
    slug = path[len("/api/topic/"):]
    if not topics.valid_slug(slug):
        return 400, {"error": "That is not a topic name."}
    topic = topics.load(slug)
    if topic is None:
        return 404, {"error": "There is no saved graph for this compound yet.", "missing": True}
    if os.environ.get("VERCEL"):
        # A hosted request must not go out to FDA and PubMed, and this GET is public: the chat
        # history goes only to the password holder, in the reply to their question.
        show_topic(slug, topic)
        return 200, {**topic, "slug": slug}
    topic = topics.with_safety(slug, topic, safety.record)
    show_topic(slug, topic)
    return 200, {**topic, "slug": slug, "chat": topics.load_chat(slug)}


def topic_post(path: str, body) -> tuple[int, dict]:
    """POST /api/topic {compound} starts a build; POST /api/topic/<slug>/chat {question} answers one."""
    if not isinstance(body, dict):
        return 400, {"error": "The request body must be a JSON object."}
    if path == "/api/topic":
        try:
            slug = topics.slug(str(body.get("compound") or ""))
        except ValueError as e:
            return 400, {"error": str(e)}
        with LOCK:
            if (STATE.get("topic") or {}).get("status") == "running":
                return 409, {"error": "A compound is being built. Wait until it stops."}
            compound = str(body["compound"]).strip()
            STATE["topic"] = {"status": "running", "compound": compound, "slug": slug,
                              "started": time.time(), "saved": False, "steps": [], "error": "",
                              "summary": None}
        threading.Thread(target=build_topic, args=(compound, slug), daemon=True).start()
        return 200, {"ok": True, "slug": slug}
    m = re.fullmatch(r"/api/topic/([^/]+)/chat", path)
    if not m or not topics.valid_slug(m.group(1)):
        return 400, {"error": "That is not a topic name."}
    family = chat_family()
    if family is None:
        if os.environ.get("VERCEL"):
            return 503, {"error": "Chat needs ANTHROPIC_API_KEY or OPENAI_API_KEY. The site owner must set one."}
        return 503, {"error": "No model is available to answer. Start the local model or set "
                              "ANTHROPIC_API_KEY or OPENAI_API_KEY."}
    # If a paid model fails, the local model gets one try; the answer says which one answered.
    fallback = "local" if family != "local" and not os.environ.get("VERCEL") \
        and "local" in available_families() else None
    try:
        return 200, topics.ask(m.group(1), str(body.get("question") or ""),
                               LLM(cap=CHAT_CAP, openai_model=OPENAI_CHAT_MODEL), family, fallback=fallback)
    except ValueError as e:
        return 400, {"error": str(e)}
    except LookupError as e:
        return 404, {"error": str(e)}
    except Exception as e:  # noqa: BLE001 - say what failed rather than drop the connection
        traceback.print_exc()
        return 502, {"error": f"The answer failed: {e.__class__.__name__}: {e}"}


# ---- The workspace ----------------------------------------------------------
# A question in plain words; the agent (workspace/agent.py) plans which of our
# tools to run and saves the session as each step changes. The page polls it.

MAX_ASK = 2000   # characters of one workspace question
SESSION_ID = re.compile(r"[a-z0-9]+(?:[-_][a-z0-9]+)*")   # like a topic slug; "_" allowed too
WS_MISSING = (503, {"error": "The workspace backend is missing from this server."})
SETTLED_WAIT = 5   # seconds a finished turn may still be writing its answer


def workspace():
    """(agent, store, runlog) from the workspace package, or None when it is not installed."""
    try:
        from workspace import agent, runlog, store
    except ImportError:
        return None
    return agent, store, runlog


def valid_session(s, store=None) -> bool:
    """Only plain ids: no dots, slashes or other ways out of the sessions folder. The store's own rule wins."""
    if store is not None and hasattr(store, "valid_id"):
        return bool(store.valid_id(s))
    return isinstance(s, str) and len(s) <= 80 and SESSION_ID.fullmatch(s) is not None


def turn_state(session: dict) -> str:
    """The last turn: "idle" (none), "running" (still working) or "settled"."""
    turns = (session or {}).get("turns") or []
    if not turns:
        return "idle"
    if "state" in turns[-1]:   # the agent says so itself: running, done or failed
        return "running" if turns[-1]["state"] == "running" else "settled"
    steps = turns[-1].get("steps") or []
    if not steps or any(st.get("state") in ("pending", "running") for st in steps):
        return "running"
    return "settled"


def _load_session(store, sid: str) -> dict | None:
    try:
        return store.load(sid)
    except (FileNotFoundError, LookupError):
        return None


def session_get(path: str) -> tuple[int, dict]:
    """GET /api/sessions, /api/session/<id> and /api/session/<id>/verify, as (HTTP status, body)."""
    ws = workspace()
    if ws is None:
        return WS_MISSING
    agent, store, runlog = ws
    if path == "/api/sessions":
        return 200, {"sessions": store.list_sessions()}
    m = re.fullmatch(r"/api/session/([^/]+)(/verify)?", path)
    if not m or not valid_session(m.group(1), store):
        return 400, {"error": "That is not a session id."}
    try:
        session = _load_session(store, m.group(1))
    except ValueError as e:
        return 400, {"error": str(e)}
    if session is None:
        return 404, {"error": "There is no session with that id.", "missing": True}
    if m.group(2):
        broken = runlog.verify(session.get("log") or [])
        return 200, {"ok": broken is None, "broken_at": broken}
    # Saved as running, but no thread here runs it: the server stopped mid-turn.
    if turn_state(session) == "running" and hasattr(agent, "running") and not agent.running(m.group(1)):
        session = {**session, "interrupted": True}
    return 200, session


def ask_post(body, hosted: bool = False) -> tuple[int, dict]:
    """POST /api/ask {session?, question}: start a turn in a thread, answer {session} at once."""
    if not isinstance(body, dict):
        return 400, {"error": "The request body must be a JSON object."}
    ws = workspace()
    if ws is None:
        return WS_MISSING
    agent, store, _ = ws
    question = str(body.get("question") or "").strip()
    if not question:
        return 400, {"error": "Type a question first."}
    if len(question) > MAX_ASK:
        return 400, {"error": f"The question is too long. Keep it under {MAX_ASK} characters."}
    sid = body.get("session") or None
    if sid is not None:
        if not valid_session(sid, store):
            return 400, {"error": "That is not a session id."}
        if _load_session(store, sid) is None:
            return 404, {"error": "There is no session with that id.", "missing": True}
    try:
        return 200, {"session": agent.start_turn(sid, question, hosted)}
    except ValueError as e:
        return 400, {"error": str(e)}
    except LookupError as e:
        return 404, {"error": str(e), "missing": True}
    except RuntimeError as e:   # a question is still running in this session
        return 409, {"error": str(e)}
    except Exception as e:  # noqa: BLE001 - say what failed rather than drop the connection
        traceback.print_exc()
        return 500, {"error": f"The question could not start: {e.__class__.__name__}: {e}"}


def page(name: str = "app.html") -> str:
    """
    Read the page from disk on every request.

    Loading it once at startup means an edit to app.html does nothing until the
    server is restarted, which is a confusing way to lose ten minutes.
    """
    f = HERE / name
    return f.read_text() if f.exists() else f"<h1>{name} is missing</h1>"


class Handler(BaseHTTPRequestHandler):
    def _send(self, body: bytes, ctype: str, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/api/state":
            with LOCK:
                out = dict(STATE)
                out["now"] = time.time()   # so the brain view can line its clock up with ours
                if out.get("status") == "running" and not alive():
                    out["status"] = "error"
                    out["error"] = ("The run stopped before the end. "
                                    "Click Run the panel again.")
                self._send(json.dumps(out).encode(), "application/json")
        elif path == "/api/topics" or path.startswith("/api/topic/"):
            status, out = topic_get(path)
            self._send(json.dumps(out).encode(), "application/json", status)
        elif path == "/api/sessions" or path.startswith("/api/session/"):
            status, out = session_get(path)
            self._send(json.dumps(out).encode(), "application/json", status)
        elif path == "/source.js":
            self._send(page("source.js").encode(), "text/javascript; charset=utf-8")
        elif path == "/brain":
            self._send(page("brain.html").encode(), "text/html; charset=utf-8")
        else:
            self._send(page().encode(), "text/html; charset=utf-8")

    def _same_origin(self) -> bool:
        """A browser page on another site can POST here too; only this app's own pages may."""
        ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
        origin = self.headers.get("Origin")
        return ctype == "application/json" and (
            origin is None or origin in (f"http://localhost:{PORT}", f"http://127.0.0.1:{PORT}"))

    def do_POST(self):
        path = urlparse(self.path).path
        try:
            n = int(self.headers.get("Content-Length", 0))
        except ValueError:
            n = -1
        if not 0 <= n <= MAX_BODY:
            self.close_connection = True   # the body is not read, so the connection cannot be reused
            return self._send(json.dumps({"error": "The request is too large." if n > 0
                                          else "Bad Content-Length."}).encode(),
                              "application/json", 413 if n > 0 else 400)
        raw = self.rfile.read(n)
        is_topic = path == "/api/topic" or path.startswith("/api/topic/")
        if (is_topic or path == "/api/ask") and not self._same_origin():
            return self._send(b'{"error": "Not allowed from here."}', "application/json", 403)
        try:
            body = json.loads(raw or b"{}")
        except ValueError:
            body = None
        if not isinstance(body, dict):
            return self._send(json.dumps({"error": "The request body must be a JSON object."}).encode(),
                              "application/json", 400)
        reply = lambda d: self._send(json.dumps(d).encode(), "application/json")
        if is_topic:
            status, out = topic_post(path, body)
            return self._send(json.dumps(out).encode(), "application/json", status)
        if path == "/api/ask":
            status, out = ask_post(body)
            return self._send(json.dumps(out).encode(), "application/json", status)
        if path in ("/api/fix", "/api/dismiss"):
            i = int(body.get("i", -1))
            if not 0 <= i < len(STATE["trace"]["lanes"]):
                return reply({"error": "This finding does not exist."})
            if alive() or STATE.get("fixing") is not None:
                return reply({"error": "A run is in progress. Wait until it stops."})
            if path == "/api/dismiss":
                with LOCK:
                    STATE["trace"]["lanes"][i]["dismissed"] = True
                return reply({"ok": True})
            claim = (body.get("claim") or "").strip()
            if len(claim) < 10:
                return reply({"error": "Type the corrected finding first."})
            with LOCK:
                STATE["fixing"] = i   # claim the slot now, so a double click cannot start two
            threading.Thread(target=fix_claim, args=(i, claim, float(body.get("budget", 2))),
                             daemon=True).start()
            return reply({"ok": True})
        if path != "/api/run":
            return self._send(b"{}", "application/json")
        q = (body.get("question") or "").strip()
        if not PANEL_READY:
            return reply({"error": NO_KEY})
        if alive():
            return self._send(json.dumps({"error": "A run is in progress. Wait until it stops."}).encode(),
                              "application/json")
        if not q:
            return self._send(json.dumps({"error": "Type a question first."}).encode(),
                              "application/json")
        threading.Thread(target=run, args=(q, float(body.get("budget", 2))),
                         daemon=True).start()
        self._send(json.dumps({"ok": True}).encode(), "application/json")

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    if PANEL_READY:
        print(f"Agents on {'OpenAI' if USE_OPENAI else 'Claude'}: "
              f"{ANALYST}, {LIBRARIAN}, {CRITIC}")
    elif "local" in available_families():
        print(f"No Anthropic or OpenAI key, so only the Peptide tab works, on {LOCAL_MODEL} at {LOCAL_URL}.")
    else:
        sys.exit("Set an API key first, either one:\n"
                 "  ANTHROPIC_API_KEY=sk-ant-... python3 app.py\n"
                 "  OPENAI_API_KEY=sk-...        python3 app.py\n"
                 "Or start the local model for the Peptide tab alone (see evidence/llm.py).")
    print(f"Open http://localhost:{PORT}  (ctrl-C to stop)")
    print(f"Papers: {'on, via Quorum' if LIT else 'off'}")
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
