"""
The fixed tool menu the workspace agent plans from. The agent never writes
code; it picks from these, and each one calls a package that already has its
own tests.

  evidence  search, read, group and tier every paper on a compound
            (evidence.graph), or load the saved graph when there is one
  claim     trace one claim to the paper behind it (claims.trace)
  safety    FDA adverse event reports, FDA compounding lists, PubMed case
            reports (safety.record), or the record saved with the graph
  predict   grade predictions of a peptide property on held-out sequences
            (python -m predict, the same path as the command line)
  answer    answer the question from the compound's graph alone, citing
            papers (evidence.chat.answer), with the graph's tier and votes

A tool gets its arguments and a Ctx, and returns a Result. It never raises
for a reason it can name: a skip ("needs the laptop app") or an error goes in
the Result. The agent catches anything else and marks the step failed.

The hosted site never starts paid paper reading: evidence there only loads a
saved graph, and predict runs only on the laptop.
"""

from __future__ import annotations

import csv
import json
import re
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from claims.trace import quote_system, trace
from evidence import chat, topics
from evidence.llm import LOCAL_MODEL, LOCAL_URL, available_families
from safety import record as safety_record
from workspace import store

ROOT = Path(__file__).resolve().parent.parent
PREDICT_DATA = ROOT / "predict" / "data"
UPLOADS = store.DIR / "uploads"
LAPTOP = "needs the laptop app"
NO_ABSTRACT = "no abstract to read"   # claims.trace's reason when the closest paper could not be read
READ_LIMIT = 200          # papers read by a fresh build, graph.build's default
PREDICT_TIMEOUT = 600     # seconds
LABELS = chat.LABELS
# The model sometimes echoes the <paper pmid="..."> wrappers it was shown around a citation.
PAPER_TAG = re.compile(r"</?paper\b[^>]*>", re.I)


@dataclass
class Result:
    """What a tool hands back. `skipped` or `error` set means it did not produce `output`."""
    summary: str = ""
    output: object = None
    cached: bool = False
    skipped: str = ""
    error: str = ""


class Ctx:
    """
    What a tool may use while it runs. `step(progress=, summary=)` updates its
    live step card, `note(text)` adds a line to the notebook, `file(path)`
    records a file it wrote. `memory` is shared by the steps of one turn
    (graphs loaded, by slug). `llm` reads papers and traces claims;
    `chat_llm` writes the answer (the larger OpenAI model). `family` is the
    model family to ask, None when none is available.
    """

    def __init__(self, llm=None, chat_llm=None, family: str | None = None, fallback: str | None = None,
                 hosted: bool = False, history=(), on_step=None, on_note=None, on_file=None):
        self.llm = llm
        self.chat_llm = chat_llm if chat_llm is not None else llm
        self.family = family
        self.fallback = fallback
        self.hosted = hosted
        self.history = list(history)
        self.memory: dict = {"topics": {}}
        self._on_step = on_step or (lambda progress, summary: None)
        self._on_note = on_note or (lambda text: None)
        self._on_file = on_file or (lambda path: None)

    def step(self, progress: dict | None = None, summary: str | None = None) -> None:
        self._on_step(progress, summary)

    def note(self, text: str) -> None:
        self._on_note(text)

    def file(self, path) -> None:
        self._on_file(shown_path(path))


@dataclass(frozen=True)
class Tool:
    name: str
    label: str
    description: str          # one line, for the planner
    args: dict                # JSON schema of the arguments, for the planner and the check
    run: Callable[[dict, Ctx], Result]
    hosted_ok: bool           # may run on the hosted site at all
    needs_reading: bool       # may start paid paper reading
    calls_model: Callable[[dict], bool]   # whether running it with these args asks a model


def shown_path(path) -> str:
    """A path inside the repo as repo-relative ('data/topics/bpc-157.json'); others as they are."""
    p = Path(path).resolve()
    try:
        return p.relative_to(ROOT).as_posix()
    except ValueError:
        return str(p)


def _schema(required: dict, optional: dict | None = None) -> dict:
    props = {k: {"type": "string", "description": v} for k, v in {**required, **(optional or {})}.items()}
    return {"type": "object", "properties": props, "required": list(required), "additionalProperties": False}


def _saved(compound: str) -> dict | None:
    try:
        return topics.load(topics.slug(compound))
    except ValueError:
        return None


def _pct(x) -> str:
    return f"{x:.0%}" if isinstance(x, (int, float)) else "unknown"


# --- evidence ----------------------------------------------------------------

def evidence_summary(topic: dict) -> str:
    """Papers, labs, the largest lab's share and the tier, in one line, from the graph's own counts."""
    s = topic.get("stats") or {}
    found = f" of {s['found']} found" if s.get("found") else ""
    return (f"{s.get('papers', 0)} papers read{found}; {s.get('groups', 0)} independent labs with original data; "
            f"the largest has {_pct(s.get('top_group_share'))} of the original-data papers; "
            f"tier {LABELS.get(topic.get('tier'), topic.get('tier'))} (trust {topic.get('trust')}).")


def evidence_preview(topic: dict) -> dict:
    s = topic.get("stats") or {}
    keys = ("papers", "found", "pubmed_hits", "groups", "all_groups", "top_group_share", "human_papers",
            "animal_papers", "human_trials", "human_n", "agreement")
    return {"compound": topic.get("compound"), "tier": topic.get("tier"), "trust": topic.get("trust"),
            "families": topic.get("families") or [], "stats": {k: s.get(k) for k in keys},
            "top_groups": [{"label": g.get("label"), "papers": g.get("papers")} for g in (topic.get("groups") or [])[:5]],
            "votes": topic.get("votes") or [], "built": topic.get("built")}


class _Counting:
    """The LLM, with every finished ask_json counted, so paper reading shows how far it has got."""

    def __init__(self, llm, tick):
        self._llm, self._tick = llm, tick

    def __getattr__(self, name):
        return getattr(self._llm, name)

    def ask_json(self, *a, **kw):
        try:
            return self._llm.ask_json(*a, **kw)
        finally:
            self._tick()


def _evidence(args: dict, ctx: Ctx) -> Result:
    compound = args["compound"].strip()
    try:
        s = topics.slug(compound)
    except ValueError as e:
        return Result(error=str(e))
    topic = topics.load(s)
    if topic is not None:
        ctx.memory["topics"][s] = topic
        built = (topic.get("built") or {}).get("at")
        return Result(summary=f"Loaded the saved graph{f' (built {built})' if built else ''}: {evidence_summary(topic)}",
                      output=evidence_preview(topic), cached=True)
    if ctx.hosted:
        return Result(skipped=f"{LAPTOP}: there is no saved graph for {compound}, and papers are read only there")
    families = available_families()
    if not families:
        return Result(error="No model family is available to read papers. Start the local model or set a key.")

    from evidence import graph   # only a fresh build needs it (it imports router.py)
    lock, seen = threading.Lock(), {"done": 0, "total": 0}

    def tick():
        with lock:
            seen["done"] += 1
            progress = {"done": min(seen["done"], seen["total"]), "total": seen["total"]}
        if progress["total"]:
            ctx.step(progress=progress)

    def on_step(key, label, state):
        if key == "search" and state == "done":
            m = re.search(r"\d+", label)
            with lock:
                seen["total"] = min(int(m.group()) if m else 0, READ_LIMIT) * len(families)
            ctx.step(progress={"done": 0, "total": seen["total"]}, summary=label)
        elif key.startswith("extract:") and state == "done":
            ctx.step(progress={"done": seen["total"], "total": seen["total"]}, summary=label)
        else:
            ctx.step(summary=label)

    t0 = time.time()
    g = graph.build(compound, families=families, llm=_Counting(ctx.llm, tick), on_step=on_step, limit=READ_LIMIT)
    g["built"] = {"seconds": round(time.time() - t0, 1), "model_calls": ctx.llm.calls,
                  "models": {f: (f"{LOCAL_MODEL} at {LOCAL_URL}" if f == "local" else ctx.llm.model(f))
                             for f in g["families"]},
                  "spend": round(ctx.llm.spend, 4), "at": time.strftime("%Y-%m-%d %H:%M")}
    with topics.LOCK:
        old = topics.load(s) or {}
        if old.get("safety"):
            g["safety"] = old["safety"]   # saved meanwhile; keep it, as app.build_topic does
        ctx.file(topics.save(s, g))
    ctx.memory["topics"][s] = g
    return Result(summary=f"Read and tiered: {evidence_summary(g)}", output=evidence_preview(g))


# --- claim -------------------------------------------------------------------

def _paper_ref(p: dict | None) -> dict | None:
    if not p:
        return None
    return {k: p.get(k) for k in ("pmid", "title", "journal", "year")}


PLURAL = {"mouse": "mice", "sheep": "sheep", "zebrafish": "zebrafish"}
NOT_PEOPLE = {"animal_in_vivo": "animals", "ex_vivo_tissue": "tissue taken from the body (ex vivo)",
              "in_vitro": "cell culture", "unknown": "an unstated system"}


def only_in(out: dict) -> str:
    """
    Where a SUPPORTED claim was shown when that is not people: "rats",
    "cell culture", ... ("" when it was shown in people, or not supported).
    A claim that names no population is checked against any system, so this
    is what keeps an animal result from reading as one in people.
    """
    if out.get("verdict") != "SUPPORTED" or out.get("quote_system") not in NOT_PEOPLE:
        return ""
    species = set()
    if out.get("quote_system") == "animal_in_vivo":
        _, species = quote_system(out.get("quote") or "", (out.get("primary") or {}).get("abstract") or "")
    if species:
        return "/".join(PLURAL.get(sp, sp + "s") for sp in sorted(species))
    return NOT_PEOPLE[out["quote_system"]]


def _claim(args: dict, ctx: Ctx) -> Result:
    if ctx.family is None:
        return Result(error="No model is available to read papers against the claim.")
    out = trace(args["text"].strip(), ctx.llm, family=ctx.family)
    closest = out.get("closest") or {}
    where = only_in(out)
    preview = {"claim": out["claim"], "verdict": out["verdict"], "reason": out["reason"], "quote": out["quote"],
               "chain": out["chain"], "population_match": out["population_match"],
               "quote_system": out["quote_system"], "abstract_system": out["abstract_system"],
               "primary": _paper_ref(out["primary"]),
               "closest": {"paper": _paper_ref(closest.get("paper")), "verdict": closest.get("verdict"),
                           "quote": closest.get("quote")} if closest else None}
    if where:
        pmid = out["primary"].get("pmid")
        summary = f"SUPPORTED in {where} only, not shown in people: PMID {pmid}"
        preview["caveat"] = (f"The claim \"{out['claim']}\" is supported in {where} only, not shown in people "
                             f"(PMID {pmid}).")
    elif out["primary"]:
        summary = f"SUPPORTED by PMID {out['primary'].get('pmid')}: {out['reason'] or 'quote found'}"
    elif closest.get("reason") == NO_ABSTRACT:
        summary = f"{out['verdict']}: no paper with an abstract could be checked against the claim"
    elif closest:
        summary = (f"{out['verdict']}: the closest paper, PMID {closest['paper'].get('pmid')}, "
                   f"falls short ({out['reason']})")
    else:
        summary = f"{out['verdict']}: {out['reason']}"
    return Result(summary=summary, output=preview)


# --- safety ------------------------------------------------------------------

def safety_summary(rec: dict) -> str:
    s = rec.get("summary") or {}
    parts = list(s.get("reported") or [])
    if s.get("flagged"):
        parts.append(f"{len(s['flagged'])} FDA flag{'s' if len(s['flagged']) != 1 else ''}")
    if s.get("not_found"):
        parts.append("nothing found in " + ", ".join(s["not_found"]))
    text = "; ".join(parts) or "Nothing reported."
    return text if len(text) <= 300 else text[:299].rsplit(" ", 1)[0] + "…"


def _synonyms(compound: str) -> list[str]:
    try:
        from evidence.graph import synonyms_for   # imports router.py, which the hosted site leaves out
    except ImportError:
        return []
    return synonyms_for(compound)


def _safety(args: dict, ctx: Ctx) -> Result:
    compound = args["compound"].strip()
    try:
        s = topics.slug(compound)
    except ValueError as e:
        return Result(error=str(e))
    topic = ctx.memory["topics"].get(s) or topics.load(s)
    if topic is not None and topic.get("safety"):
        return Result(summary="From the record saved with the graph: " + safety_summary(topic["safety"]),
                      output=topic["safety"], cached=True)
    if topic is not None:
        got = topics.with_safety(s, topic, safety_record)
        if "safety" not in got:
            return Result(error=got.get("safety_error") or "The safety record could not be fetched.")
        ctx.memory["topics"][s] = got
        ctx.file(topics.WRITE_DIR / f"{s}.json")
        return Result(summary=safety_summary(got["safety"]), output=got["safety"])
    rec = safety_record(compound, _synonyms(compound))
    return Result(summary=safety_summary(rec), output=rec)


# --- predict -----------------------------------------------------------------

def allowed_file(path: str) -> Path | None:
    """The file, if it is a CSV under predict/data/ or the uploads folder; None for anything else."""
    if not isinstance(path, str) or not path.strip():
        return None
    p = Path(path.strip())
    p = (p if p.is_absolute() else ROOT / p).resolve()
    if p.suffix.lower() != ".csv" or not p.is_file():
        return None
    for folder in (PREDICT_DATA, UPLOADS):
        if p.is_relative_to(folder.resolve()):
            return p
    return None


def _predict(args: dict, ctx: Ctx) -> Result:
    data = allowed_file(args["path"])
    if data is None:
        return Result(error="Only CSV files under predict/data/ or the uploads folder can be graded.")
    pred = None
    if args.get("pred"):
        pred = allowed_file(args["pred"])
        if pred is None:
            return Result(error="The predictions file must be a CSV under predict/data/ or the uploads folder.")
    with data.open(newline="") as f:
        header = next(csv.reader(f), [])
    seq_col = args.get("seq_col") or (header[0] if header else "")
    y_col = args.get("y_col") or (header[1] if len(header) > 1 else "")
    if seq_col not in header or y_col not in header:
        return Result(error=f"The file's columns are {header}; name the sequence and measurement columns.")
    cmd = [sys.executable, "-m", "predict", "--data", str(data), "--seq-col", seq_col, "--y-col", y_col]
    if pred is not None:
        cmd += ["--pred", str(pred)]
    ctx.step(summary=f"Grading {shown_path(data)} on held-out sequence families")
    run = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=PREDICT_TIMEOUT)
    if run.returncode != 0:
        lines = (run.stdout.strip() or run.stderr.strip() or "no output").splitlines()
        return Result(error=f"python -m predict failed: {lines[-1][:300]}")
    out = json.loads(run.stdout)
    who = "the predictions" if pred is not None else "the baseline (no predictions file given)"
    summary = (f"{who}: {'AUROC' if out.get('task') == 'binary' else 'Spearman'} {out['metric']:.3f} vs "
               f"{out['baseline']} {out['baseline_metric']:.3f} on {out.get('n_test')} held-out sequences; "
               f"{'beats' if out['beats_baseline'] else 'does not beat'} the baseline")
    return Result(summary=summary, output=out)


# --- answer ------------------------------------------------------------------

def _graph_for(compound: str, ctx: Ctx) -> dict | None:
    """The graph for `compound` (loaded this turn, else saved), or the last one loaded this turn."""
    if compound:
        try:
            s = topics.slug(compound)
        except ValueError:
            return None
        return ctx.memory["topics"].get(s) or topics.load(s)
    loaded = list(ctx.memory["topics"].values())
    return loaded[-1] if loaded else None


def _answer(args: dict, ctx: Ctx) -> Result:
    compound = (args.get("compound") or "").strip()
    graph = _graph_for(compound, ctx)
    if graph is None:
        return Result(skipped=f"there is no evidence graph for {compound or 'this question'} to answer from")
    if ctx.family is None:
        return Result(error="No model is available to write the answer.")
    got = chat.answer(graph, ctx.history, args["question"].strip(), ctx.chat_llm,
                      family=ctx.family, fallback=ctx.fallback)
    text = re.sub(r"[ \t]{2,}", " ", PAPER_TAG.sub("", got["answer"])).strip()
    out = {"text": text, "cited": got["cited"], "tier": graph.get("tier"), "trust": graph.get("trust"),
           "votes": graph.get("votes") or [], "model": got["model"], "compound": graph.get("compound")}
    tier = f"tier {LABELS.get(out['tier'], out['tier'])} (trust {out['trust']})"
    if not got["cited"]:
        return Result(summary=f"The papers in this graph do not cover it; {tier}.", output=out)
    return Result(summary=f"Answered citing {len(got['cited'])} paper{'s' if len(got['cited']) != 1 else ''}; {tier}.",
                  output=out)


TOOLS: dict[str, Tool] = {t.name: t for t in (
    Tool("evidence", "Find and tier the evidence",
         "Find every paper on a compound, read them, group them by lab and tier the whole body of work "
         "(loads the saved graph when there is one).",
         _schema({"compound": "the compound's name, e.g. BPC-157"}), _evidence,
         hosted_ok=True, needs_reading=True, calls_model=lambda a: _saved(a.get("compound", "")) is None),
    Tool("claim", "Trace a claim",
         "Trace one specific claim (compound + effect + population) to the primary paper behind it, "
         "and say whether that paper really supports it.",
         _schema({"text": "the claim as one sentence, e.g. 'BPC-157 heals tendons in humans'"}), _claim,
         hosted_ok=True, needs_reading=False, calls_model=lambda a: True),
    Tool("safety", "Safety record",
         "What has been reported about a compound's harms: FDA adverse event reports, FDA compounding "
         "lists and PubMed case reports.",
         _schema({"compound": "the compound's name"}), _safety,
         hosted_ok=True, needs_reading=False, calls_model=lambda a: False),
    Tool("predict", "Grade predictions",
         "Grade predictions of a measured peptide property on held-out sequence families against a "
         "simple baseline (only for a CSV under predict/data/).",
         _schema({"path": "the data CSV, e.g. predict/data/hemopi2.csv"},
                 {"seq_col": "sequence column", "y_col": "measurement column",
                  "pred": "a CSV of predictions (sequence column, pred, optional trust)"}), _predict,
         hosted_ok=False, needs_reading=False, calls_model=lambda a: False),
    Tool("answer", "Answer from the papers",
         "Answer the question from the compound's evidence graph alone, citing papers, with the graph's "
         "tier and votes. Always the last step.",
         _schema({"question": "the researcher's question"}, {"compound": "the compound the answer is about"}),
         _answer, hosted_ok=True, needs_reading=False, calls_model=lambda a: True),
)}
