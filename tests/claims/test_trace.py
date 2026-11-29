"""Claim to source: review walk, population check, quote check, and no-hit cases. Fixtures and a fake model only."""

import json
from pathlib import Path

import pytest

import sys
ROOT = Path(__file__).resolve().parents[2]
for p in (str(ROOT), str(ROOT / "vendor")):
    if p not in sys.path:
        sys.path.insert(0, p)

from claims import trace as T  # noqa: E402

FX = json.loads((Path(__file__).resolve().parents[1] / "fixtures" / "claims" / "papers.json").read_text())


class FakeLLM:
    """Answers per paper title. `replies` maps a title fragment to the JSON dict to send back."""

    def __init__(self, replies):
        self.replies = replies
        self.asked = []

    def ask_json(self, family, prompt, schema_keys, **kw):
        self.asked.append(prompt)
        for frag, reply in self.replies.items():
            if f"Title: {frag}" in prompt:
                return reply
        return {"verdict": "UNSUPPORTED", "quote": "", "reason": "off topic"}


@pytest.fixture
def offline(monkeypatch):
    calls = {"refs": []}

    def refs(pmid):
        calls["refs"].append(pmid)
        return FX["references"] if pmid == "100" else []

    monkeypatch.setattr(T, "references", refs)
    monkeypatch.setattr(T, "fetch_papers", lambda pmids: [p for p in FX["fetched"] if p["pmid"] in pmids])
    return calls


def test_claim_only_in_a_review_follows_to_the_primary(offline, monkeypatch):
    monkeypatch.setattr(T, "search", lambda compound, **kw: FX["hits"])
    llm = FakeLLM({"BPC-157 tendon healing in patients": {
        "verdict": "SUPPORTED", "quote": "In 40 patients with chronic tendinopathy, BPC-157 injection improved tendon healing versus placebo.",
        "reason": "randomised patients"}})
    out = T.trace("BPC-157 heals tendons in humans", llm)
    assert out["verdict"] == "SUPPORTED"
    assert out["primary"]["pmid"] == "200"
    assert out["chain"] == ["100", "200"]  # review, then the primary behind it
    assert out["population_match"] is True
    assert "40 patients" in out["quote"]
    assert out["is_review_only"] is False
    assert offline["refs"] == ["100"]


def test_nothing_supports_gives_no_primary(offline, monkeypatch):
    monkeypatch.setattr(T, "search", lambda compound, **kw: FX["hits"])
    out = T.trace("BPC-157 heals tendons in humans", FakeLLM({}))
    assert out["primary"] is None
    assert out["verdict"] == "UNSUPPORTED"
    assert out["is_review_only"] is True  # a review was found, but no primary behind it backs the claim


def test_human_claim_with_rat_only_primary_is_never_supported(offline, monkeypatch):
    monkeypatch.setattr(T, "search", lambda compound, **kw: FX["rat_hits"])
    # Even a model that wrongly says SUPPORTED, with a real quote, is overruled.
    llm = FakeLLM({"BPC-157 and Achilles": {
        "verdict": "SUPPORTED", "quote": "Tendon healing improved in rats given BPC-157.", "reason": "healing improved"}})
    out = T.trace("BPC-157 heals tendons in humans", llm)
    assert out["verdict"] in ("UNSUPPORTED", "UNCLEAR")
    assert out["verdict"] != "SUPPORTED"
    assert out["population_match"] is False
    assert out["primary"]["pmid"] == "300"  # shown so the reader can see why it falls short


def test_same_rat_paper_supports_the_rat_claim(offline, monkeypatch):
    monkeypatch.setattr(T, "search", lambda compound, **kw: FX["rat_hits"])
    llm = FakeLLM({"BPC-157 and Achilles": {
        "verdict": "SUPPORTED", "quote": "Tendon healing improved in rats given BPC-157.", "reason": "rats"}})
    out = T.trace("BPC-157 accelerates tendon healing in rats", llm)
    assert out["verdict"] == "SUPPORTED"
    assert out["population_match"] is True


def test_supported_without_a_real_quote_drops_to_unclear(offline, monkeypatch):
    monkeypatch.setattr(T, "search", lambda compound, **kw: FX["rat_hits"])
    llm = FakeLLM({"BPC-157 and Achilles": {
        "verdict": "SUPPORTED", "quote": "BPC-157 cured every tendon injury in every animal ever tested.", "reason": ""}})
    out = T.trace("BPC-157 accelerates tendon healing in rats", llm)
    assert out["verdict"] == "UNCLEAR"
    assert out["quote"] == ""


def test_no_hits_does_not_crash(offline, monkeypatch):
    monkeypatch.setattr(T, "search", lambda compound, **kw: [])
    out = T.trace("BPC-517 heals tendons", FakeLLM({}))
    assert out["primary"] is None and out["verdict"] == "UNSUPPORTED" and out["reason"] == "no papers found"


def test_model_gives_nothing_usable(offline, monkeypatch):
    class Dead:
        def ask_json(self, *a, **k):
            return None
    monkeypatch.setattr(T, "search", lambda compound, **kw: FX["rat_hits"])
    out = T.trace("BPC-157 accelerates tendon healing in rats", Dead())
    assert out["verdict"] == "UNCLEAR"


def test_compound_extraction():
    assert T.find_compound("Is bpc-157 safe in humans") == "BPC-157"
    assert T.find_compound("Semaglutide cuts appetite") == "semaglutide"
    assert T.find_compound("they say PT-141 works") == "PT-141"
    assert T.find_compound("does Retatide work") == "Retatide"


def test_negated_human_mention_is_not_a_human_study():
    human, species, _ = T.populations("It has not yet been tested in humans. Rats healed faster.")
    assert human is False and species == {"rat"}


def test_human_as_the_source_of_a_molecule_is_not_a_human_study():
    text = "BPC 157 is isolated from human gastric juice. It sped up tendon outgrowth in cultured rat fibroblasts."
    assert T.populations(text)[0] is False
    assert T.population_match("BPC-157 heals tendons in humans", {"title": "", "abstract": text}) is False
    assert T.populations("In 40 patients and in rats, BPC-157 helped.")[0] is True
