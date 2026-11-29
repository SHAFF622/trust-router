"""Planner and agent loop with a fake model and fake tools: no network, sessions and topics in tmp."""

import dataclasses
import json
import time

import pytest

from ws_fakes import SAVED, FakeLLM, topics_in

from evidence import chat  # noqa: E402
from workspace import agent, runlog, store  # noqa: E402
from workspace import tools as T  # noqa: E402

Q = "Is BPC-157 safe and does it work for tendons in people?"
PMID = str(SAVED["papers"][0]["pmid"])
GOOD_PLAN = {"tools": [
    {"tool": "evidence", "args": {"compound": "BPC-157"}, "why": "Get the tiered papers."},
    {"tool": "claim", "args": {"text": "BPC-157 heals tendons in humans"}, "why": "Check the tendon claim."},
    {"tool": "safety", "args": {"compound": "BPC-157"}, "why": "Check the harms."},
    {"tool": "answer", "args": {"question": Q, "compound": "BPC-157"}, "why": "Answer from the papers."}]}


def _trace(text, llm, family):
    return {"claim": text, "primary": None, "quote": "", "chain": [], "verdict": "UNSUPPORTED",
            "is_review_only": True, "population_match": None, "quote_system": "unknown",
            "abstract_system": "unknown", "closest": None, "reason": "no primary study backs the claim"}


def _llm(plan=GOOD_PLAN, cost=0.0, note="The papers are mostly one lab's rat studies."):
    def reply(family, prompt, system):
        if system == agent.NOTE_SYSTEM:
            return note
        if system == chat.SYSTEM:
            return f"Only animal studies show tendon healing [PMID:{PMID}]."
        return "?"
    return FakeLLM(reply=reply, json_reply=lambda family, prompt: plan, cost=cost)


@pytest.fixture
def ws(tmp_path, monkeypatch):
    """Sessions and topics in tmp, claims and safety offline, no local model."""
    monkeypatch.setattr(store, "DIR", tmp_path / "sessions")
    topics_in(tmp_path, monkeypatch)
    monkeypatch.setattr(T, "trace", _trace)
    monkeypatch.setattr(T, "safety_record", lambda *a, **k: pytest.fail("the saved safety record is used"))
    monkeypatch.setattr(T, "available_families", lambda: [])
    monkeypatch.setattr(agent, "available_families", lambda: [])
    return tmp_path


def _run(session, question=Q, llm=None, hosted=False, **kw):
    agent.run_turn(session, question, llm if llm is not None else _llm(), hosted, family="openai", **kw)
    return session["turns"][-1]


def _states(turn):
    return {s["tool"]: s["state"] for s in turn["steps"]}


# --- planner -----------------------------------------------------------------------

def test_model_plan_is_used_when_valid():
    p = agent.plan(Q, _llm(), "openai")
    assert p["source"] == "model" and [s["tool"] for s in p["tools"]] == ["evidence", "claim", "safety", "answer"]


@pytest.mark.parametrize("reply, reason", [
    (None, "not a JSON plan"),                                   # prose: ask_json found no object
    ({"tools": []}, "empty"),
    ({"tools": [{"tool": "shell", "args": {"cmd": "rm -rf /"}, "why": "x"}]}, "unknown tool 'shell'"),
    ({"tools": [{"tool": "evidence", "args": {"compound": "BPC-157", "x": "1"}}, {"tool": "answer",
      "args": {"question": Q}}]}, "wrong arguments"),
    ({"tools": [{"tool": "evidence", "args": {"compound": "BPC-157"}}]}, "did not end with one answer"),
    ({"tools": [{"tool": "answer", "args": {"question": ""}}]}, "empty or overlong"),
    ({"tools": "evidence then answer"}, "empty"),
    ({"tools": [{"tool": ["evidence"], "args": {}}]}, "unknown tool"),
    ({"tools": [{"tool": "answer", "args": {"question": Q}, "why": None}]}, "malformed"),
])
def test_bad_plans_fall_back(reply, reason):   # Review Focus 1
    p = agent.plan(Q, _llm(plan=reply), "openai")
    assert p["source"] == "fallback" and reason in p["reason"]
    assert [s["tool"] for s in p["tools"]] == ["evidence", "claim", "safety", "answer"]
    assert p["tools"][-1]["args"] == {"question": Q, "compound": "BPC-157"}


def test_planner_failure_or_no_model_falls_back():
    p = agent.plan(Q, FakeLLM(json_reply=lambda f, pr: (_ for _ in ()).throw(TimeoutError("slow"))), "openai")
    assert p["source"] == "fallback" and "planner call failed (TimeoutError: slow)" in p["reason"]
    assert agent.plan(Q, None, None)["source"] == "fallback"


def test_fallback_rules():
    names = lambda q: [s["tool"] for s in agent.fallback_plan(q, "")["tools"]]  # noqa: E731
    assert names("What is the weather like?") == ["answer"]
    assert names("Is semaglutide safe?") == ["evidence", "safety", "answer"]
    assert names("Does TB-500 heal muscle in rats?") == ["evidence", "claim", "answer"]
    assert names("Grade predict/data/hemopi2.csv") == ["predict", "answer"]
    assert names("Grade /etc/hosts.csv") == ["answer"]


def test_prose_plan_runs_the_fallback_without_crashing(ws):   # Review Focus 1, end to end
    s = store.new_session(Q)
    turn = _run(s, llm=_llm(plan=None))
    assert turn["plan"]["source"] == "fallback" and turn["state"] == "done"
    assert "Fallback plan" in turn["steps"][0]["summary"]


# --- the loop ------------------------------------------------------------------------

def test_a_full_turn(ws):
    s = store.new_session(Q)
    turn = _run(s)
    assert _states(turn) == {"plan": "done", "evidence": "done", "claim": "done", "safety": "done", "answer": "done"}
    ev = turn["steps"][1]
    assert ev["cached"] and ev["id"] == "t1-s1" and ev["ms"] is not None and ev["input"] == {"compound": "BPC-157"}
    assert json.loads(ev["output_preview"])["tier"] == SAVED["tier"]
    a = turn["answer"]
    assert a["cited"] == [PMID] and a["tier"] == SAVED["tier"] and a["votes"] == SAVED["votes"]
    assert "Not used" not in a["text"]
    assert [n["step_id"] for n in turn["notebook"]] == [f"t1-s{i}" for i in range(5)]
    assert {n["by"] for n in turn["notebook"][1:]} == {"model"}
    saved = store.load(s["id"])
    assert saved == s and runlog.verify(saved["log"]) is None
    events = [(e["tool"], e["event"]) for e in saved["log"]]
    assert events[:2] == [("plan", "start"), ("plan", "end")] and events[-1] == ("answer", "end")
    assert saved["log"][0]["args"]["spend_cap"] == agent.SPEND_CAP


def test_every_state_change_is_saved(ws, monkeypatch):
    seen = []
    real = store.save

    def spy(session, folder=None):
        if session["turns"] and len(session["turns"][-1]["steps"]) > 2:
            seen.append(session["turns"][-1]["steps"][2]["state"])
        return real(session, folder)
    monkeypatch.setattr(store, "save", spy)
    _run(store.new_session(Q))
    order = [x for i, x in enumerate(seen) if i == 0 or seen[i - 1] != x]
    assert order == ["pending", "running", "done"]


def test_a_failing_tool_fails_its_step_and_the_rest_still_run(ws, monkeypatch):   # Review Focus 2
    def broken(*a, **k):
        raise ConnectionError("PubMed is down")
    monkeypatch.setattr(T, "trace", broken)
    s = store.new_session(Q)
    turn = _run(s)
    claim = turn["steps"][2]
    assert claim["state"] == "failed" and claim["error"] == "ConnectionError: PubMed is down"
    assert _states(turn)["safety"] == "done" and _states(turn)["answer"] == "done"
    assert 'step "Trace a claim: BPC-157 heals tendons in humans" failed (ConnectionError: PubMed is down)' \
        in turn["answer"]["text"]
    assert turn["answer"]["cited"] == [PMID]
    assert ("claim", "fail") in [(e["tool"], e["event"]) for e in s["log"]]
    assert "failed" in turn["notebook"][2]["text"] and turn["notebook"][2]["by"] == "code"


def test_two_questions_in_one_session(ws):   # Review Focus 5
    s = store.new_session(Q)
    llm = _llm()
    _run(s, llm=llm)
    end_of_first = s["log"][-1]
    _run(s, "And what dose was used?", llm=llm)
    assert len(s["turns"]) == 2 and s["turns"][1]["steps"][0]["id"] == "t2-s0"
    first_of_second = s["log"][len([e for e in s["log"] if e["turn"] == 1])]
    assert first_of_second["turn"] == 2 and first_of_second["prev"] == end_of_first["hash"]
    assert runlog.verify(store.load(s["id"])["log"]) is None
    # The second answer was asked with the first question and answer as history.
    answer_prompts = [p for f, sy, p in llm.asked if sy == chat.SYSTEM]
    assert "conversation so far" not in answer_prompts[0]
    assert f"The conversation so far:\nQuestion: {Q}" in answer_prompts[-1]


def test_hosted_never_starts_reading(ws, monkeypatch):   # Review Focus 4
    from evidence import graph
    monkeypatch.setattr(graph, "build", lambda *a, **k: pytest.fail("no paper reading on the hosted site"))
    plan = {"tools": [{"tool": "evidence", "args": {"compound": "TB-500"}, "why": "Read its papers."},
                      {"tool": "predict", "args": {"path": "predict/data/hemopi2.csv"}, "why": "Grade."},
                      {"tool": "answer", "args": {"question": "Does TB-500 work?", "compound": "TB-500"},
                       "why": "Answer."}]}
    llm = _llm(plan=plan)
    turn = _run(store.new_session("x"), "Does TB-500 work?", llm=llm, hosted=True)
    ev, pr, an = turn["steps"][1:]
    assert ev["state"] == "skipped" and ev["summary"].startswith("needs the laptop app")
    assert pr["state"] == "skipped" and pr["summary"].startswith("needs the laptop app")
    assert an["state"] == "skipped" and "no evidence graph for TB-500" in an["summary"]
    assert [n["by"] for n in turn["notebook"][1:]] == ["code", "code", "code"]
    assert [sy for f, sy, p in llm.asked] == [agent.PLANNER_SYSTEM]   # only the plan asked a model
    assert turn["answer"]["text"].startswith("No answer from the papers")
    assert "needs the laptop app" in turn["answer"]["text"]


def test_spend_cap_skips_the_paid_steps_left(ws):
    llm = _llm(cost=0.6)   # the plan costs 0.60, the first notebook line takes it to 1.20
    turn = _run(store.new_session(Q), llm=llm)
    assert _states(turn) == {"plan": "done", "evidence": "done", "claim": "skipped", "safety": "done",
                             "answer": "skipped"}
    assert turn["steps"][2]["summary"] == "spend cap reached ($1.20 of $1.00)"
    assert turn["spend"] == pytest.approx(1.2)
    assert "spend cap reached" in turn["answer"]["text"]


def test_a_crash_outside_any_tool_is_recorded(ws, monkeypatch):
    monkeypatch.setattr(agent, "_final_answer", lambda *a: (_ for _ in ()).throw(KeyError("boom")))
    s = store.new_session(Q)
    turn = _run(s)
    assert turn["state"] == "failed" and "The run stopped: KeyError" in turn["answer"]["text"]
    assert s["log"][-1]["event"] == "fail" and runlog.verify(store.load(s["id"])["log"]) is None


def test_errors_never_keep_a_key(ws, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-abcdefghijklmnop")

    def leaky(*a, **k):
        raise PermissionError("Incorrect API key provided: sk-test-abcdefghijklmnop and sk-proj-****wxyz")
    monkeypatch.setattr(T, "trace", leaky)
    s = store.new_session(Q)
    _run(s)
    text = (store.DIR / f"{s['id']}.json").read_text()
    assert "abcdefghijklmnop" not in text and "wxyz" not in text and "[hidden]" in text


def test_start_turn_runs_in_the_background(ws, monkeypatch):
    monkeypatch.setattr(agent, "LLM", lambda **kw: _llm())
    monkeypatch.setattr(agent, "_families", lambda hosted: ("openai", None))
    with pytest.raises(ValueError):
        agent.start_turn(None, "   ", False)
    with pytest.raises(LookupError):
        agent.start_turn("20990101-000000-abcdef", Q, False)
    sid = agent.start_turn(None, Q, False)
    assert store.load(sid)["turns"][0]["question"] == Q   # there before the thread gets far
    for _ in range(200):
        if not agent.running(sid):
            break
        time.sleep(0.02)
    s = store.load(sid)
    assert s["turns"][0]["state"] == "done" and s["turns"][0]["answer"]["cited"] == [PMID]
    assert store.list_sessions()[0]["id"] == sid


def test_start_turn_refuses_a_second_question_while_one_runs(ws, monkeypatch):
    gate = __import__("threading").Event()
    monkeypatch.setattr(agent, "LLM", lambda **kw: _llm())
    monkeypatch.setattr(agent, "_families", lambda hosted: (gate.wait(5), ("openai", None))[1])
    sid = agent.start_turn(None, Q, False)
    with pytest.raises(RuntimeError):
        agent.start_turn(sid, "again?", False)
    gate.set()
    for _ in range(200):
        if not agent.running(sid):
            break
        time.sleep(0.02)
    assert not agent.running(sid)


def test_tool_menu_lists_every_tool_and_is_fixed():
    m = agent.menu()
    assert all(f"- {name}: " in m for name in T.TOOLS)
    with pytest.raises(dataclasses.FrozenInstanceError):
        T.TOOLS["claim"].hosted_ok = False


# --- fix round 1 -----------------------------------------------------------------------

def _plan_with(claim=None, answer_q=Q):
    steps = [{"tool": "evidence", "args": {"compound": "BPC-157"}, "why": "Get the tiered papers."}]
    if claim:
        steps.append({"tool": "claim", "args": {"text": claim}, "why": "Check the claim."})
    steps.append({"tool": "answer", "args": {"question": answer_q, "compound": "BPC-157"}, "why": "Answer."})
    return {"tools": steps}


def test_answer_always_answers_the_researchers_question(ws):   # I1
    llm = _llm(plan=_plan_with(answer_q="Does BPC-157 work in rats?"))
    turn = _run(store.new_session(Q), llm=llm)
    assert turn["plan"]["tools"][-1]["args"]["question"] == Q
    assert turn["steps"][-1]["input"]["question"] == Q
    answer_prompts = [p for f, sy, p in llm.asked if sy == chat.SYSTEM]
    assert Q in answer_prompts[0] and "in rats" not in answer_prompts[0]


def test_claim_keeps_the_population_the_question_names(ws):   # I2
    # A claim about rats for a question about people is never traced as the researcher's claim.
    p = agent.plan(Q, _llm(plan=_plan_with("BPC-157 heals tendons in rats")), "openai")
    assert p["source"] == "fallback" and "population" in p["reason"]
    assert all("rats" not in s["args"].get("text", "") for s in p["tools"])
    # A claim with no population takes the question's.
    p = agent.plan(Q, _llm(plan=_plan_with("BPC-157 heals tendons")), "openai")
    assert p["source"] == "model" and p["tools"][1]["args"]["text"] == "BPC-157 heals tendons in humans"
    # Matching populations are left alone.
    p = agent.plan(Q, _llm(plan=_plan_with("BPC-157 heals tendons in patients")), "openai")
    assert p["source"] == "model" and p["tools"][1]["args"]["text"] == "BPC-157 heals tendons in patients"
    rq = "Does BPC-157 heal tendons in rats?"
    p = agent.plan(rq, _llm(plan=_plan_with("BPC-157 heals tendons in rats", rq)), "openai")
    assert p["source"] == "model" and p["tools"][1]["args"]["text"] == "BPC-157 heals tendons in rats"
    p = agent.plan(rq, _llm(plan=_plan_with("BPC-157 heals tendons in humans", rq)), "openai")
    assert p["source"] == "fallback"


def _stale_session():
    """A session whose turn was left "running" by a process that died."""
    s = store.new_session(Q)
    turn = agent.begin_turn(s, Q)
    turn["steps"][0]["state"] = "running"
    turn["steps"].append(agent._new_step(1, 1, "evidence", "Find and tier the evidence", {"compound": "BPC-157"}))
    store.save(s)
    return s


def test_a_turn_left_running_by_a_dead_process_is_failed(ws, monkeypatch):   # I3
    s = _stale_session()
    shown = agent.load_session(s["id"])
    old = shown["turns"][0]
    assert old["state"] == "failed"
    assert [(x["state"], x["summary"]) for x in old["steps"]] == [
        ("failed", "Failed: the app stopped mid-run"), ("skipped", "the app stopped mid-run")]
    assert "the app stopped mid-run" in old["answer"]["text"]
    assert shown["log"][-1]["event"] == "fail" and shown["log"][-1]["turn"] == 1
    assert store.load(s["id"]) == shown and runlog.verify(shown["log"]) is None
    assert agent.load_session("20990101-000000-abcdef") is None


def test_start_turn_fails_a_stale_turn_before_appending(ws, monkeypatch):   # I3
    s = _stale_session()
    monkeypatch.setattr(agent, "LLM", lambda **kw: _llm())
    monkeypatch.setattr(agent, "_families", lambda hosted: ("openai", None))
    agent.start_turn(s["id"], "And what dose?", False)
    for _ in range(200):
        if not agent.running(s["id"]):
            break
        time.sleep(0.02)
    saved = store.load(s["id"])
    assert [t["state"] for t in saved["turns"]] == ["failed", "done"]
    assert runlog.verify(saved["log"]) is None


def test_run_turn_refuses_a_second_question_while_one_runs(ws):   # I4
    import threading
    gate, started = threading.Event(), threading.Event()

    def slow_plan(family, prompt):
        started.set()
        gate.wait(5)
        return GOOD_PLAN
    s = store.new_session(Q)
    worker = threading.Thread(target=agent.run_turn, args=(s, Q, FakeLLM(json_reply=slow_plan), False),
                              kwargs={"family": "openai"})
    worker.start()
    try:
        assert started.wait(5)
        with pytest.raises(RuntimeError):
            agent.run_turn(s, "again?", _llm(), False, family="openai")
        assert len(s["turns"]) == 1
    finally:
        gate.set()
        worker.join(5)
    assert not agent.running(s["id"])
    _run(s, "And now?")   # free again once the first finishes
    assert len(s["turns"]) == 2


def test_a_key_never_reaches_a_preview_the_answer_or_a_note(ws, monkeypatch):   # M7
    key = "sk-live-abcdefghijklmnop"
    monkeypatch.setenv("OPENAI_API_KEY", key)

    def echoing(text, llm, family):
        out = _trace(text, llm, family)
        out["reason"] = f"the server said {key}"
        return out
    monkeypatch.setattr(T, "trace", echoing)

    def reply(family, prompt, system):
        if system == agent.NOTE_SYSTEM:
            return f"Note quoting {key}."
        return f"Only animal studies show tendon healing [PMID:{PMID}] {key}."
    s = store.new_session(Q)
    _run(s, llm=FakeLLM(reply=reply, json_reply=lambda f, p: GOOD_PLAN))
    text = (store.DIR / f"{s['id']}.json").read_text()
    assert key not in text and "abcdefghijklmnop" not in text


def test_plan_needs_an_explicit_family(monkeypatch):   # M9
    import inspect
    assert inspect.signature(agent.plan).parameters["family"].default is inspect.Parameter.empty
    with pytest.raises(TypeError):
        agent.plan(Q, _llm())


# --- integration rulings -----------------------------------------------------------------

NOPOP = "Does BPC-157 heal tendons?"
RAT_ABSTRACT = ("We studied transected Achilles tendons in Wistar rats. "
                "BPC-157 improved tendon healing in rats compared with controls.")


def _rat_supported(text, llm, family):
    return {"claim": text, "primary": {"pmid": "111", "title": "Tendon healing", "abstract": RAT_ABSTRACT},
            "quote": "BPC-157 improved tendon healing in rats compared with controls.", "chain": ["111"],
            "verdict": "SUPPORTED", "is_review_only": False, "population_match": None,
            "quote_system": "animal_in_vivo", "abstract_system": "animal_in_vivo", "closest": None,
            "reason": "the quote states it"}


@pytest.mark.parametrize("claim, kept", [
    ("BPC-157 heals tendons in rats", "BPC-157 heals tendons"),
    ("BPC-157 heals tendons in male Wistar rats.", "BPC-157 heals tendons."),
    ("BPC-157 heals tendons in vitro", "BPC-157 heals tendons"),
    ("BPC-157 promotes tendon healing in cultured tendon fibroblasts", "BPC-157 promotes tendon healing"),
    ("BPC-157 heals tendons in animal studies", "BPC-157 heals tendons"),
    ("Rats heal faster with BPC-157", NOPOP),        # nothing clean is left: the question's own words
    ("BPC-157 heals tendons", "BPC-157 heals tendons"),
])
def test_a_claim_never_adds_a_population_the_question_does_not_name(claim, kept):   # ruling A
    p = agent.plan(NOPOP, _llm(plan=_plan_with(claim, NOPOP)), "openai")
    assert p["source"] == "model" and p["tools"][1]["args"]["text"] == kept


def test_an_animal_only_result_is_never_read_as_one_in_people(ws, monkeypatch):   # ruling A
    traced = []
    monkeypatch.setattr(T, "trace", lambda text, llm, family: (traced.append(text), _rat_supported(text, llm, family))[1])
    turn = _run(store.new_session(NOPOP), NOPOP, llm=_llm(plan=_plan_with("BPC-157 heals tendons in rats", NOPOP)))
    assert traced == ["BPC-157 heals tendons"]
    claim = turn["steps"][2]
    assert claim["state"] == "done" and claim["summary"] == "SUPPORTED in rats only, not shown in people: PMID 111"
    first = turn["answer"]["text"].split("\n")[0]
    assert first == 'The claim "BPC-157 heals tendons" is supported in rats only, not shown in people (PMID 111).'
    assert turn["answer"]["cited"] == [PMID]   # the model's answer is still there, after the caveat


@pytest.mark.parametrize("system, where", [("in_vitro", "cell culture"),
                                           ("ex_vivo_tissue", "tissue taken from the body (ex vivo)"),
                                           ("unknown", "an unstated system")])
def test_cell_and_tissue_support_is_named_too(system, where):   # ruling A
    out = {**_rat_supported("BPC-157 heals tendons", None, None), "quote_system": system}
    assert T.only_in(out) == where
    assert T.only_in({**out, "quote_system": "human_in_vivo"}) == ""
    assert T.only_in({**out, "verdict": "UNCLEAR"}) == ""


def test_the_plan_note_reads_as_a_numbered_list(ws):   # M4
    turn = _run(store.new_session(Q))
    note = turn["notebook"][0]["text"]
    assert note == ("Plan: 1. evidence: Get the tiered papers. 2. claim: Check the tendon claim. "
                    "3. safety: Check the harms. 4. answer: Answer from the papers.")


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def test_a_hosted_turn_stops_starting_steps_at_its_deadline(ws, monkeypatch):   # ruling C / I7
    clock = FakeClock()
    monkeypatch.setattr(agent, "_clock", clock)
    slow = T.TOOLS["evidence"].run

    def evidence_that_takes_four_minutes(args, ctx):
        clock.now += agent.HOSTED_DEADLINE + 1
        return slow(args, ctx)
    monkeypatch.setitem(T.TOOLS, "evidence", dataclasses.replace(T.TOOLS["evidence"], run=evidence_that_takes_four_minutes))
    llm = _llm()
    turn = _run(store.new_session(Q), llm=llm, hosted=True)
    assert _states(turn) == {"plan": "done", "evidence": "done", "claim": "skipped", "safety": "skipped",
                             "answer": "done"}
    assert turn["steps"][2]["summary"].startswith("out of time on the hosted site (240 s a question)")
    assert turn["answer"]["cited"] == [PMID] and "out of time on the hosted site" in turn["answer"]["text"]
    # Past the deadline the notebook is written by code, not by another model call.
    assert [n["by"] for n in turn["notebook"][1:]] == ["code", "code", "code", "code"]


def test_the_laptop_has_no_deadline_unless_given_one(ws, monkeypatch):   # ruling C
    clock = FakeClock()
    monkeypatch.setattr(agent, "_clock", clock)
    real = T.TOOLS["evidence"].run

    def slow(args, ctx):
        clock.now += 10_000
        return real(args, ctx)
    monkeypatch.setitem(T.TOOLS, "evidence", dataclasses.replace(T.TOOLS["evidence"], run=slow))
    assert set(_states(_run(store.new_session(Q))).values()) == {"done"}
    turn = _run(store.new_session(Q), deadline=60)
    assert _states(turn)["claim"] == "skipped" and turn["steps"][2]["summary"].startswith("out of time (60 s")


def test_a_follow_up_that_names_no_compound_uses_the_earlier_one(ws):
    follow = "What adverse events are reported?"
    p = agent.fallback_plan(follow, "test", earlier=[Q])
    assert [s["tool"] for s in p["tools"]] == ["evidence", "safety", "answer"]
    assert p["tools"][1]["args"] == {"compound": "BPC-157"} and p["tools"][-1]["args"]["compound"] == "BPC-157"
    assert [s["tool"] for s in agent.fallback_plan(follow, "test")["tools"]] == ["answer"]
    # In a session, the planner is shown the earlier question, and the fallback finds the compound in it.
    s = store.new_session(Q)
    _run(s)
    llm = _llm(plan=None)
    turn = _run(s, follow, llm=llm)
    assert f"<earlier>{Q}</earlier>" in [pr for f, sy, pr in llm.asked if sy == agent.PLANNER_SYSTEM][0]
    assert turn["plan"]["source"] == "fallback" and _states(turn)["safety"] == "done"
    assert turn["answer"]["cited"] == [PMID]


def test_the_answer_notes_are_written_from_the_answer_itself(ws):
    # Written from "Answered citing 6 papers" alone, a live note said six papers reported harms they did not.
    llm = _llm()
    _run(store.new_session(Q), llm=llm)
    notes = [p for f, sy, p in llm.asked if sy == agent.NOTE_SYSTEM]
    assert f"<answer>Only animal studies show tendon healing [PMID:{PMID}].</answer>" in notes[-1]
    assert all("<answer>" not in p for p in notes[:-1])
