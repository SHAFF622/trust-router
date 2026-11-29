"""The compound graph and its tier. Fixture papers and a fake model, no network."""

import copy
import json
import re
from pathlib import Path

from evidence_fakes import FakeLLM

from evidence import cache, graph

FX = Path(__file__).resolve().parents[1] / "fixtures" / "evidence"
ZAGREB = json.loads((FX / "zagreb_papers.json").read_text())


def animal_reading(prompt):
    n = int(re.search(r"to (\d+) Wistar", prompt).group(1)) if "Wistar" in prompt else None
    return {"population": "animal", "species": "rat", "study_type": "animal_study", "n": n,
            "dose": 10, "dose_unit": "µg/kg", "route": "intraperitoneal", "outcome": "Healing improved",
            "quotes": {}}


def use_papers(monkeypatch, papers, hits=None):
    monkeypatch.setattr(graph.sources, "search", lambda c, s, limit: copy.deepcopy(papers)[:limit])
    monkeypatch.setattr(graph.sources, "count", lambda c, s: len(papers) if hits is None else hits)


def test_zagreb_only_is_one_group_and_not_trusted(monkeypatch):
    use_papers(monkeypatch, ZAGREB, hits=500)
    steps = []
    g = graph.build("BPC-157", families=["local", "claude"],
                    llm=FakeLLM({"local": animal_reading, "claude": animal_reading}),
                    on_step=lambda *a: steps.append(a))
    assert g["stats"]["groups"] == 1 and g["stats"]["all_groups"] == 1
    assert g["tier"] in ("CHECK", "SET_ASIDE")
    names = [v["name"] for v in g["votes"]]
    assert "One independent group" in names
    assert "No human trial" in names
    one = next(v for v in g["votes"] if v["name"] == "One independent group")
    assert one["vote"] == -1 and "Sikirić P lab, University of Zagreb" in one["detail"]
    assert g["stats"]["papers"] == 6 and g["stats"]["pubmed_hits"] == 500
    assert g["stats"]["animal_papers"] == 5 and g["stats"]["human_papers"] == 0
    assert g["stats"]["agreement"] == 1.0
    assert g["groups"][0]["papers"] == 6 and g["groups"][0]["animal"] == 5
    assert g["stats"]["top_group_share"] == 1.0
    assert all(p["group"] == 1 for p in g["papers"])
    # Every paper carries its extraction and its own tier.
    for p in g["papers"]:
        assert set(p["extract"]) == {"fields", "by_family", "agree"}
        assert p["tier"] in ("ACT_ON", "CHECK", "SET_ASIDE") and 0 <= p["trust"] <= 1
    review = next(p for p in g["papers"] if p["pmid"] == "9100")
    assert review["extract"]["fields"]["population"] == "review" and review["tier"] != "ACT_ON"
    keys = {s[0] for s in steps}
    assert keys == {"search", "extract:claude", "extract:local", "group", "tier"}
    assert ("tier", g["tier"], "done") in steps
    assert g["families"] == ["claude", "local"]  # Claude's reading shown first


def test_no_papers_is_set_aside_without_crashing(monkeypatch, tmp_path):
    # Through the real search code, with the recorded zero-hit replies.
    def fake(url, params):
        return (FX / ("pubmed_esearch_zero.json" if "esearch" in url else "epmc_search_zero.json")).read_bytes()
    monkeypatch.setattr(cache, "TRANSPORT", fake)
    monkeypatch.setattr(cache, "DIR", tmp_path)
    llm = FakeLLM({"local": animal_reading})
    g = graph.build("BPC-517", families=["local"], llm=llm)
    assert g["papers"] == [] and g["groups"] == []
    assert g["tier"] == "SET_ASIDE"
    assert g["votes"] == [{"name": "No papers found", "vote": -2,
                           "detail": "Neither PubMed nor Europe PMC has a paper naming this compound or its synonyms."}]
    assert g["stats"]["papers"] == 0 and g["stats"]["agreement"] is None
    assert llm.asked == []


def test_one_family_reports_agreement_unavailable(monkeypatch):
    use_papers(monkeypatch, ZAGREB)
    g = graph.build("BPC-157", families=["local"], llm=FakeLLM({"local": animal_reading}))
    assert g["stats"]["agreement"] is None
    v = next(v for v in g["votes"] if v["name"] == "Reader agreement unavailable")
    assert v == {"name": "Reader agreement unavailable", "vote": 0, "detail": "Only one model family available"}


def test_many_groups_with_human_trials_can_reach_act_on(monkeypatch):
    papers = []
    for i, (last, uni) in enumerate([("Smith", "Stanford University"), ("Tanaka", "University of Tokyo"),
                                     ("Müller", "University of Munich")], 1):
        papers.append({"pmid": str(i), "doi": None, "pmcid": None, "title": f"Trial {i}", "year": 2024,
                       "journal": "J", "abstract": "A randomized trial in 60 adults.",
                       "pub_types": ["Randomized Controlled Trial"],
                       "authors": [{"name": last, "last": last, "initials": "J", "affiliation": f"Dept, {uni}, USA"}]})
    use_papers(monkeypatch, papers)
    human = {"population": "human", "species": "human", "study_type": "rct", "n": 60, "dose": 5,
             "dose_unit": "mg", "route": "oral", "outcome": "less pain", "quotes": {}}
    g = graph.build("X", families=["local", "claude"], llm=FakeLLM({"local": human, "claude": human}))
    assert g["stats"]["groups"] == 3 and g["stats"]["human_n"] == 180
    assert [v["vote"] for v in g["votes"]] == [1, 1, 1, 1]
    assert g["tier"] == "ACT_ON"


def test_disagreeing_readers_lower_trust(monkeypatch):
    use_papers(monkeypatch, ZAGREB)
    other = lambda p: {**animal_reading(p), "species": "mouse", "n": 999, "route": "oral", "dose": 1}  # noqa: E731
    g = graph.build("BPC-157", families=["local", "claude"],
                    llm=FakeLLM({"local": animal_reading, "claude": other}))
    assert g["stats"]["agreement"] < 0.5
    assert any(v["name"] == "Readers disagree" and v["vote"] == -1 for v in g["votes"])
    assert g["tier"] == "SET_ASIDE"


def test_no_model_available_still_groups(monkeypatch):
    use_papers(monkeypatch, ZAGREB)
    g = graph.build("BPC-157", families=[], llm=FakeLLM({}))
    assert g["stats"]["groups"] == 1
    review = next(p for p in g["papers"] if p["pmid"] == "9100")
    assert review["extract"]["fields"]["population"] == "review"
    v = next(v for v in g["votes"] if v["name"] == "Reader agreement unavailable")
    assert v["detail"] == "No model family available to read the papers"


def test_synonym_lookup():
    assert "bepecin" in graph.synonyms_for("BPC-157")
    assert "bepecin" in graph.synonyms_for("bpc 157")
    assert graph.synonyms_for("BPC 157")[0] == "BPC-157"
    assert graph.synonyms_for("semaglutide") == []
    assert graph.slug("BPC-157") == "bpc-157"


def test_human_n_counts_only_studies_of_people(monkeypatch):
    # A reader that tags a survey of 300 Google results as "human" must not add 300 people.
    survey = {"pmid": "77", "doi": None, "pmcid": None, "title": "Patients use Google", "year": 2026, "journal": "J",
              "abstract": "300 results were analysed.", "pub_types": ["Journal Article"],
              "authors": [{"name": "D Trofa", "last": "Trofa", "initials": "D", "affiliation": ""}]}
    use_papers(monkeypatch, [survey])
    careless = {"population": "human", "species": "human", "study_type": "other", "n": 300, "dose": None,
                "dose_unit": None, "route": None, "outcome": None, "quotes": {}}
    g = graph.build("X", families=["local"], llm=FakeLLM({"local": careless}))
    assert g["stats"]["human_papers"] == 1 and g["stats"]["human_n"] == 0
    assert any(v["name"] == "Few people studied" for v in g["votes"])
