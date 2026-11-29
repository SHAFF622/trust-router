"""
Which check decided each tier, swarm telemetry, each check's two sides, and blind verifiers.
Offline: fake model clients and a fake paper search (from test_world_loop).
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "vendor"), str(ROOT / "tests")]

import explain  # noqa: E402
import poles  # noqa: E402

V = lambda c, v: {"c": c, "n": c, "v": v}  # noqa: E731


def test_the_check_that_decided_the_tier_is_named():
    votes = [V("papers", 1), V("critic", -1), V("measurable", 1)]
    assert explain.swarm_tier(votes) == "CHECK"
    cf = explain.counterfactuals(votes)
    assert cf[1]["without"] == "ACT_ON" and cf[1]["decisive"]           # the critic held it back
    assert not cf[0]["decisive"] and cf[0]["sensitive"]                 # removing papers changes nothing;
    assert cf[0]["if_opposite"] == "SET_ASIDE"                          # papers saying the opposite would
    text = explain.decided_by(votes)
    assert text.startswith("Decided by \u201ccritic\u201d (without it: Act on it).")
    assert "would also change if \u201cpapers\u201d had gone the other way (Set aside)" in text


def test_no_opinion_can_only_be_removed_not_flipped():
    votes = [V("papers", 0), V("critic", 1), V("measurable", 1)]
    cf = explain.counterfactuals(votes)
    assert cf[0]["if_opposite"] == explain.swarm_tier(votes)


def test_a_tier_no_single_check_can_move_says_so():
    votes = [V("papers", -1), V("critic", -1), V("measurable", -1)]
    assert explain.swarm_tier(votes) == "SET_ASIDE"
    assert explain.decided_by(votes).startswith("No single check decided this")


def test_telemetry_counts_roles_repeats_and_cost():
    t = explain.Telemetry()
    ask = t.wrap(lambda m, p, mt=700: "ok", "critic")
    ask("m", "p")
    ask("m", "p", max_tokens=10)
    t.searched("TP53 mutation rates by ancestry")
    t.skipped()
    rep = t.report(findings=["Higher ESR1 expression predicts better survival in ER-positive tumours",
                             "Higher ESR1 expression predicts better survival in ER positive tumours.",
                             "TP53 mutation is more frequent in basal tumours"],
                   kept=2, spend=0.5, tiers=["ACT_ON", "CHECK", "SET_ASIDE"],
                   decisive=[["critic"], ["critic", "papers"], []])
    assert rep["calls_by_role"] == {"critic": 2}
    assert (rep["searches_made"], rep["searches_skipped"]) == (1, 1)
    assert rep["repeated_findings"] == 1                      # the two ESR1 sentences
    assert rep["cost_per_kept_finding"] == 0.25
    assert rep["decided_by"] == {"critic": 2, "papers": 1}


def test_each_check_is_scored_on_both_sides():
    rows = [{"was_correct": ok, "signals": [{"name": n, "vote": v}]}
            for ok, n, v in [(True, "The two models agree", 1), (True, "The two models agree", 1),
                             (False, "The two models disagree", -1), (False, "The two models agree", 1)]]
    out = poles.analyse(rows)
    agree = out["checks"]["agree"]
    assert agree["trust_side"]["accuracy"] == pytest.approx(2 / 3, abs=1e-3)
    assert agree["doubt_side"]["accuracy"] == 0.0 and agree["doubt_side"]["n"] == 1


# -- verifiers stay blind to each other ---------------------------------------

LIB_MARK, CRIT_MARK = "LIBVOTE-7Q", "CRITVOTE-9Z"


def test_live_app_verifiers_never_see_each_others_votes(monkeypatch, tmp_path):
    import app
    import test_world_loop as T
    monkeypatch.setenv("TR_WORLD_DB", str(tmp_path / "w.sqlite"))
    monkeypatch.setattr(app, "WORLD", None)
    monkeypatch.setattr(app, "LIT", T.FakeLIT())
    prompts = {"lib": [], "crit": []}

    class C(T.FakeClient):
        def __init__(self, cap=2.0):
            super().__init__()

        def ask(self, model, prompt, max_tokens=900):
            if "write 4 to 6" in prompt:
                return "Higher ESR1 expression predicts 20% better survival.\nTP53 mutation predicts 30% worse survival."
            if "Judge whether published work supports" in prompt:
                prompts["lib"].append(prompt)
                return f"SUPPORTED - {LIB_MARK}"
            if "reviewing a proposed research finding" in prompt:
                prompts["crit"].append(prompt)
                return f"SHAKY - {CRIT_MARK}"
            return super().ask(model, prompt, max_tokens)

    monkeypatch.setattr(app, "Client", C)
    app.run("Does ESR1 predict survival?", cap=1.0)
    assert app.STATE["status"] == "done", app.STATE["error"]
    assert len(prompts["lib"]) == len(prompts["crit"]) == 2
    assert not any(LIB_MARK in p for p in prompts["crit"]) and not any(CRIT_MARK in p for p in prompts["lib"])
    # The page also gets the new explanations.
    lane = app.STATE["trace"]["lanes"][0]
    assert lane["decisive"] == ["critic"] and "\u201cthe critic rejects it\u201d" in lane["decided_by"]
    tel = app.STATE["telemetry"]
    assert tel["calls_by_role"] == {"analyst": 1, "critic": 2, "librarian": 2} and tel["decided_by"] == {"critic": 2}


def test_loop_verifiers_never_see_each_others_votes(monkeypatch, tmp_path):
    import recursive
    import test_world_loop as T
    monkeypatch.setattr(recursive, "LIT", T.FakeLIT())
    monkeypatch.setattr(recursive, "HERE", tmp_path)
    prompts = {"lib": [], "crit": []}

    class C(T.FakeClient):
        def ask(self, model, prompt, max_tokens=700):
            if "Does published work support" in prompt:
                prompts["lib"].append(prompt)
                return f"SUPPORTED - {LIB_MARK}"
            if "Judge a proposed research finding" in prompt:
                prompts["crit"].append(prompt)
                return f"SOUND - {CRIT_MARK}"
            return super().ask(model, prompt, max_tokens)

    out = recursive.run("What predicts breast cancer survival?", cycles=2, width=2, cap=9, gate=True,
                        use_world=False, client=C())
    assert len(prompts["lib"]) == len(prompts["crit"]) == 4
    assert not any(LIB_MARK in p for p in prompts["crit"]) and not any(CRIT_MARK in p for p in prompts["lib"])
    tel = out["telemetry"]
    assert tel["calls_by_role"]["orchestrator"] == 3 and tel["calls_by_role"]["critic"] == 4
    assert tel["searches_made"] == 4 and tel["kept"] == 4
    assert all("decided_by" in r for r in out["record"])
