"""The tool menu with fakes: no network, no model, topics in a tmp folder."""

import json

import pytest

from ws_fakes import ROOT, SAVED, FakeLLM, topics_in

from workspace import tools  # noqa: E402


def _ctx(**kw):
    events = {"steps": [], "notes": [], "files": []}
    ctx = tools.Ctx(on_step=lambda progress, summary: events["steps"].append((progress, summary)),
                    on_note=events["notes"].append, on_file=events["files"].append, **kw)
    return ctx, events


def _no_build(monkeypatch):
    from evidence import graph

    def boom(*a, **kw):
        raise AssertionError("graph.build must not run")
    monkeypatch.setattr(graph, "build", boom)
    monkeypatch.setattr(tools, "available_families", lambda: ["openai"])


def test_menu_shape():
    assert list(tools.TOOLS) == ["evidence", "claim", "safety", "predict", "answer"]
    for t in tools.TOOLS.values():
        assert t.description and t.label and t.args["type"] == "object"
    assert not tools.TOOLS["predict"].hosted_ok
    assert tools.TOOLS["evidence"].needs_reading


def test_saved_graph_is_loaded_and_marked_cached(tmp_path, monkeypatch):
    topics_in(tmp_path, monkeypatch)
    _no_build(monkeypatch)
    ctx, _ = _ctx(llm=FakeLLM(), family="openai")
    r = tools.TOOLS["evidence"].run({"compound": "BPC-157"}, ctx)
    assert r.cached and not r.error and not r.skipped
    assert r.output["tier"] == SAVED["tier"] and r.output["stats"]["papers"] == SAVED["stats"]["papers"]
    assert "Loaded the saved graph" in r.summary and "tier Check first" in r.summary
    assert "bpc-157" in ctx.memory["topics"]
    assert not tools.TOOLS["evidence"].calls_model({"compound": "BPC-157"})


def test_hosted_without_a_saved_graph_is_skipped(tmp_path, monkeypatch):   # Review Focus 4
    topics_in(tmp_path, monkeypatch, saved=False)
    _no_build(monkeypatch)
    llm = FakeLLM()
    ctx, _ = _ctx(llm=llm, family="openai", hosted=True)
    r = tools.TOOLS["evidence"].run({"compound": "TB-500"}, ctx)
    assert r.skipped.startswith("needs the laptop app") and r.output is None
    assert llm.calls == 0
    assert tools.TOOLS["evidence"].calls_model({"compound": "TB-500"})


def test_fresh_build_reports_progress_and_saves(tmp_path, monkeypatch):
    folder = topics_in(tmp_path, monkeypatch, saved=False)
    from evidence import graph
    monkeypatch.setattr(tools, "available_families", lambda: ["openai", "local"])

    def fake_build(compound, families, llm, on_step, limit):
        on_step("search", "Search", "running")
        on_step("search", "Found 2 papers", "done")
        for _ in range(4):
            llm.ask_json("openai", "read", ["x"])
        on_step("extract:openai", "Read 2 papers (openai)", "done")
        return {**{k: SAVED[k] for k in ("tier", "trust", "votes", "groups", "stats")},
                "compound": compound, "families": families, "papers": []}
    monkeypatch.setattr(graph, "build", fake_build)
    ctx, ev = _ctx(llm=FakeLLM(), family="openai")
    r = tools.TOOLS["evidence"].run({"compound": "TB-500"}, ctx)
    assert not r.cached and not r.error
    progress = [p for p, _ in ev["steps"] if p]
    assert progress[0] == {"done": 0, "total": 4} and progress[-1] == {"done": 4, "total": 4}
    assert [p["done"] for p in progress] == sorted(p["done"] for p in progress)
    assert ev["files"] == [tools.shown_path(folder / "tb-500.json")]
    assert json.loads((folder / "tb-500.json").read_text())["built"]["model_calls"] == 4


def test_safety_reuses_the_saved_block(tmp_path, monkeypatch):
    topics_in(tmp_path, monkeypatch)
    monkeypatch.setattr(tools, "safety_record", lambda *a, **k: pytest.fail("no fetch"))
    ctx, _ = _ctx()
    r = tools.TOOLS["safety"].run({"compound": "BPC-157"}, ctx)
    assert r.cached and r.output == SAVED["safety"] and "FAERS" in r.summary


def test_safety_fetch_failure_is_an_error(tmp_path, monkeypatch):   # failure -> Result.error
    folder = topics_in(tmp_path, monkeypatch, saved=False)
    (folder / "tb-500.json").write_text(json.dumps({"compound": "TB-500", "papers": []}))

    def down(*a, **k):
        raise ConnectionError("FDA is down")
    monkeypatch.setattr(tools, "safety_record", down)
    ctx, ev = _ctx()
    r = tools.TOOLS["safety"].run({"compound": "TB-500"}, ctx)
    assert r.error and "could not be fetched" in r.error and r.output is None and not ev["files"]


def test_claim_without_a_model_is_an_error_and_with_one_traces(monkeypatch):
    ctx, _ = _ctx(llm=FakeLLM(), family=None)
    assert "No model" in tools.TOOLS["claim"].run({"text": "BPC-157 heals tendons in humans"}, ctx).error
    seen = {}

    def fake_trace(text, llm, family):
        seen.update(text=text, family=family)
        return {"claim": text, "primary": None, "quote": "", "chain": ["1"], "verdict": "UNCLEAR",
                "is_review_only": False, "population_match": False, "quote_system": "animal_in_vivo",
                "abstract_system": "animal_in_vivo", "reason": "measured in live animals, not people",
                "closest": {"paper": {"pmid": "1", "title": "Rat tendon", "abstract": "long"}, "quote": "q",
                            "verdict": "UNCLEAR", "reason": "measured in live animals, not people"}}
    monkeypatch.setattr(tools, "trace", fake_trace)
    ctx, _ = _ctx(llm=FakeLLM(), family="openai")
    r = tools.TOOLS["claim"].run({"text": " BPC-157 heals tendons in humans "}, ctx)
    assert seen == {"text": "BPC-157 heals tendons in humans", "family": "openai"}
    assert r.summary.startswith("UNCLEAR: the closest paper, PMID 1")
    assert r.output["closest"]["paper"] == {"pmid": "1", "title": "Rat tendon", "journal": None, "year": None}


def test_predict_grades_files_under_predict_data_only(tmp_path):
    ctx, _ = _ctx()
    bad = tmp_path / "x.csv"
    bad.write_text("sequence,y\nAAA,1\n")
    for path in (str(bad), "../etc/passwd", "predict/data/../../app.py", "predict/data/nope.csv"):
        assert "Only CSV files" in tools.TOOLS["predict"].run({"path": path}, ctx).error
    r = tools.TOOLS["predict"].run({"path": "predict/data/hemopi2.csv"}, ctx)
    assert not r.error, r.error
    assert r.output["task"] == "binary" and r.output["n_test"] > 0
    assert "AUROC" in r.summary and "baseline" in r.summary
    assert tools.allowed_file(str(ROOT / "predict" / "data" / "hemopi2.csv"))


def test_answer_uses_the_graph_and_carries_tier_and_votes(tmp_path, monkeypatch):
    topics_in(tmp_path, monkeypatch)
    pmid = SAVED["papers"][0]["pmid"]
    chat_llm = FakeLLM(reply=lambda f, p, s: f'Only animal studies show tendon healing <paper pmid="{pmid}">[PMID:{pmid}]</paper>.')
    ctx, _ = _ctx(llm=FakeLLM(), chat_llm=chat_llm, family="openai")
    r = tools.TOOLS["answer"].run({"question": "Does it heal tendons?", "compound": "BPC-157"}, ctx)
    assert r.output["cited"] == [str(pmid)] and r.output["tier"] == SAVED["tier"]
    assert r.output["text"] == f"Only animal studies show tendon healing [PMID:{pmid}]."
    assert r.output["votes"] == SAVED["votes"] and r.output["model"] == "fake-openai (openai)"
    assert chat_llm.calls == 1


def test_answer_without_a_graph_is_skipped(tmp_path, monkeypatch):
    topics_in(tmp_path, monkeypatch, saved=False)
    ctx, _ = _ctx(llm=FakeLLM(), family="openai")
    r = tools.TOOLS["answer"].run({"question": "Is TB-500 safe?", "compound": "TB-500"}, ctx)
    assert "no evidence graph for TB-500" in r.skipped


def test_claim_whose_closest_paper_has_no_abstract_says_so(monkeypatch):   # G
    def fake_trace(text, llm, family):
        return {"claim": text, "primary": None, "quote": "", "chain": ["9"], "verdict": "UNCLEAR",
                "is_review_only": False, "population_match": None, "quote_system": "unknown",
                "abstract_system": "unknown", "reason": "no abstract to read",
                "closest": {"paper": {"pmid": "9", "title": "Tendon"}, "quote": "", "verdict": "UNCLEAR",
                            "reason": "no abstract to read"}}
    monkeypatch.setattr(tools, "trace", fake_trace)
    ctx, _ = _ctx(llm=FakeLLM(), family="openai")
    r = tools.TOOLS["claim"].run({"text": "BPC-157 heals tendons in humans"}, ctx)
    assert r.summary == "UNCLEAR: no paper with an abstract could be checked against the claim"
