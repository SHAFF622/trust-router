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
    monkeypatch.setattr(graph.sources, "search", lambda c, s, limit, fresh=False: copy.deepcopy(papers)[:limit])
    monkeypatch.setattr(graph.sources, "count", lambda c, s, fresh=False: len(papers) if hits is None else hits)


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


HUMAN_RCT = {"population": "human", "species": "human", "study_type": "rct", "n": 60, "dose": 5,
             "dose_unit": "mg", "route": "oral", "outcome": "less pain",
             "quotes": {"population": "60 adults", "n": "60 adults"}}


def three_labs(abstract="A randomized trial in 60 adults.", pub_types=("Randomized Controlled Trial",)):
    papers = []
    for i, (last, uni) in enumerate([("Smith", "Stanford University"), ("Tanaka", "University of Tokyo"),
                                     ("Müller", "University of Munich")], 1):
        papers.append({"pmid": str(i), "doi": None, "pmcid": None, "title": f"Trial {i}", "year": 2024,
                       "journal": "J", "abstract": abstract, "pub_types": list(pub_types),
                       "authors": [{"name": last, "last": last, "initials": "J", "affiliation": f"Dept, {uni}, USA"}]})
    return papers


def vote(g, *names):
    return next(v for v in g["votes"] if v["name"] in names)


def test_many_groups_with_human_trials_can_reach_act_on(monkeypatch):
    use_papers(monkeypatch, three_labs())
    g = graph.build("X", families=["local", "claude"], llm=FakeLLM({"local": HUMAN_RCT, "claude": HUMAN_RCT}))
    assert g["stats"]["groups"] == 3 and g["stats"]["human_n"] == 180 and g["stats"]["human_trials"] == 3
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


def human_paper(pmid, abstract, last="Lee", pub_types=("Journal Article",)):
    return {"pmid": pmid, "doi": None, "pmcid": None, "title": f"Paper {pmid}", "year": 2025, "journal": "J",
            "abstract": abstract, "pub_types": list(pub_types),
            "authors": [{"name": last, "last": last, "initials": "E", "affiliation": ""}]}


def test_human_n_drops_website_counts_and_observational_studies(monkeypatch):
    # The live misreads: a GLP-1 website survey read as 188 people, and a review read as an n=1 cohort.
    survey = human_paper("39776466", "Websites of 188 physical locations throughout Colorado were reviewed.", "Rao")
    review = human_paper("42937313", "Evidence is limited to one small retrospective uncontrolled case series.", "Kim")
    pilot = human_paper("39325560", "BPC-157 10 mg was injected in 12 women with interstitial cystitis.", "Lee")
    use_papers(monkeypatch, [survey, review, pilot])
    readings = {
        "39776466": {"study_type": "observational", "n": 188, "quotes": {"n": "188 physical locations throughout Colorado"}},
        "39325560": {"study_type": "uncontrolled_trial", "n": 12, "quotes": {"n": "12 women"}},
        "42937313": {"study_type": "observational", "n": 1, "quotes": {"n": "one small retrospective"}},
    }

    def reader(prompt):
        pmid = next(k for k in readings if f"Paper {k}" in prompt)
        return {"population": "human", "species": "human", "dose": None, "dose_unit": None, "route": None,
                "outcome": None, **readings[pmid]}

    g = graph.build("X", families=["local"], llm=FakeLLM({"local": reader}))
    assert g["stats"]["human_n"] == 12
    assert vote(g, "Few people studied", "Over 100 people studied")["vote"] == 0


def test_n_without_a_quote_or_quoting_things_does_not_count(monkeypatch):
    use_papers(monkeypatch, [human_paper("1", "We treated 120 patients and 300 samples.")])
    base = {"population": "human", "species": "human", "study_type": "case_report", "dose": None,
            "dose_unit": None, "route": None, "outcome": None}
    for n, quotes in ((120, {}), (300, {"n": "300 samples"})):
        g = graph.build("X", families=["local"], llm=FakeLLM({"local": {**base, "n": n, "quotes": quotes}}))
        assert g["stats"]["human_n"] == 0
    g = graph.build("X", families=["local"], llm=FakeLLM({"local": {**base, "n": 120, "quotes": {"n": "120 patients"}}}))
    assert g["stats"]["human_n"] == 120


def test_ex_vivo_human_tissue_is_not_a_human_trial(monkeypatch):
    # 42123221: artery rings from 12 bypass patients, tested in a bath. Nobody was dosed.
    abstract = "Residual IMA segments obtained from elective coronary artery bypass graft surgeries (n = 12) were used."
    use_papers(monkeypatch, [human_paper("42123221", abstract, "Pehlivanoglu")])
    rings = {"population": "human", "species": "human", "study_type": "controlled_trial", "n": 12, "dose": None,
             "dose_unit": None, "route": None, "outcome": None,
             "quotes": {"population": "Residual IMA segments obtained from elective coronary artery bypass "
                                      "graft surgeries (n = 12)", "n": "n = 12"}}
    g = graph.build("X", families=["local", "claude"], llm=FakeLLM({"local": rings, "claude": rings}))
    assert g["stats"]["human_trials"] == 0
    assert vote(g, "No human trial", "Human trial found")["vote"] == -1


def test_uncontrolled_pilots_are_listed_but_earn_nothing(monkeypatch):
    use_papers(monkeypatch, three_labs(abstract="Two adults received 10 mg in 60 adults.", pub_types=("Journal Article",)))
    pilot = {**HUMAN_RCT, "study_type": "uncontrolled_trial"}
    g = graph.build("X", families=["local", "claude"], llm=FakeLLM({"local": pilot, "claude": pilot}))
    v = vote(g, "No human trial", "Human trial found")
    assert v["vote"] == -1 and "3 uncontrolled" in v["detail"]


def test_one_family_cannot_raise_trust_on_fields_it_read(monkeypatch):
    use_papers(monkeypatch, three_labs())
    g = graph.build("X", families=["local"], llm=FakeLLM({"local": HUMAN_RCT}))
    assert g["stats"]["human_trials"] == 3 and g["stats"]["human_n"] == 180
    for name in ("Human trial found", "Over 100 people studied"):
        v = vote(g, name)
        assert v["vote"] == 0
        assert "Only one model family read the papers, so this can lower trust but not raise it." in v["detail"]
    assert g["tier"] != "ACT_ON"


def test_two_families_must_agree_before_a_trial_counts(monkeypatch):
    use_papers(monkeypatch, three_labs())
    other = {**HUMAN_RCT, "study_type": "observational", "n": 6}
    g = graph.build("X", families=["local", "claude"], llm=FakeLLM({"local": other, "claude": HUMAN_RCT}))  # Claude is shown first
    assert vote(g, "Human trial unconfirmed")["vote"] == 0
    v = vote(g, "Over 100 people studied")
    assert v["vote"] == 0 and "agree on only 0" in v["detail"]


def test_only_reviews_and_commentary_is_no_original_data(monkeypatch):
    use_papers(monkeypatch, three_labs(pub_types=("Review",)))
    g = graph.build("X", families=["local"], llm=FakeLLM({"local": HUMAN_RCT}))
    assert g["stats"]["groups"] == 0
    assert vote(g, "No original data")["vote"] == -1


def test_failed_reader_is_left_out_of_compound_agreement(monkeypatch):
    use_papers(monkeypatch, ZAGREB)
    flaky = lambda p: None if "model 1 " in p else animal_reading(p)  # noqa: E731 - fails on one paper
    g = graph.build("BPC-157", families=["local", "claude"],
                    llm=FakeLLM({"local": animal_reading, "claude": flaky}))
    failed = next(p for p in g["papers"] if p["pmid"] == "9001")
    assert failed["extract"]["agree"]["n"] is False  # the paper itself still shows the gap
    assert g["stats"]["agreement"] == 1.0
    assert not any(v["name"] == "Readers disagree" for v in g["votes"])


def test_every_hit_is_grouped_but_only_the_limit_is_read(monkeypatch):
    others = three_labs()
    use_papers(monkeypatch, others + ZAGREB)
    llm = FakeLLM({"local": HUMAN_RCT})
    g = graph.build("X", families=["local"], llm=llm, limit=3)
    s = g["stats"]
    assert len(llm.asked) == 3 and s["papers"] == 3 and s["found"] == 9
    assert s["read_groups"]["groups"] == 3
    assert s["hit_groups"]["groups"] == 4
    assert s["hit_groups"]["top"][0] == {"label": "Sikirić P lab, University of Zagreb", "papers": 6}
    assert s["hit_groups"]["top_group_share"] == round(6 / 9, 3)
    assert "first 3" in s["sample"] and "All 9 papers found were grouped" in s["sample"]


def test_retracted_papers_are_left_out_and_listed(monkeypatch):
    papers = copy.deepcopy(ZAGREB)
    papers[0]["pub_types"] = ["Journal Article", "Retracted Publication"]
    use_papers(monkeypatch, papers)
    g = graph.build("BPC-157", families=["local"], llm=FakeLLM({"local": animal_reading}))
    assert "9001" not in {p["pmid"] for p in g["papers"]}
    assert g["stats"]["papers"] == 5
    assert g["stats"]["retracted"] == [{"id": "9001", "title": papers[0]["title"]}]


def test_a_paper_every_reader_failed_on_still_counts_its_lab(monkeypatch):
    use_papers(monkeypatch, three_labs(pub_types=("Journal Article",)))
    g = graph.build("X", families=["local"], llm=FakeLLM({"local": None}))  # every reply malformed
    assert g["stats"]["groups"] == 3


def _read(fields, families, agree):
    by = {f: {**fields} for f in families}
    return {"fields": {k: v for k, v in fields.items() if k != "_quotes"}, "by_family": by,
            "agree": {f: agree for f in ("population", "species", "study_type", "n", "dose",
                                         "dose_unit", "route", "outcome")}}


def test_one_family_paper_reading_never_raises_a_papers_tier():
    # One reader says: 188 people, observational, no quote for the n. That reading can lower
    # trust but never raise it, and an n with no quote naming people is no "large sample".
    fields = {"population": "human", "species": "human", "study_type": "observational", "n": 188,
              "dose": None, "dose_unit": None, "route": None, "outcome": None, "_quotes": {}}
    p = {"pmid": "1", "pub_types": ["Journal Article"], "extract": _read(fields, ["local"], None)}
    votes = graph.paper_votes(p)
    assert max(v["vote"] for v in votes) <= 0
    assert graph.decide(votes)[0] != "ACT_ON"
    # Even quoted, one family's 188 people earns nothing.
    quoted = {**fields, "study_type": "rct", "_quotes": {"n": "188 adults"}}
    p = {"pmid": "1", "pub_types": ["Journal Article"], "extract": _read(quoted, ["local"], None)}
    assert max(v["vote"] for v in graph.paper_votes(p)) <= 0


def test_two_agreeing_families_can_raise_a_papers_tier_only_for_people_counted_with_a_quote():
    quoted = {"population": "human", "species": "human", "study_type": "rct", "n": 188, "dose": None,
              "dose_unit": None, "route": None, "outcome": None, "_quotes": {"n": "188 adults"}}
    p = {"pmid": "1", "pub_types": ["Journal Article"], "extract": _read(quoted, ["claude", "local"], True)}
    names = {v["name"]: v["vote"] for v in graph.paper_votes(p)}
    assert names["Studied in people"] == 1 and names["Large sample"] == 1
    unquoted = {**quoted, "_quotes": {}}
    p = {"pmid": "1", "pub_types": ["Journal Article"], "extract": _read(unquoted, ["claude", "local"], True)}
    assert "Large sample" not in {v["name"] for v in graph.paper_votes(p) if v["vote"] > 0}


def test_lab_count_takes_original_data_from_publication_types_not_the_reader(monkeypatch):
    # Three labs' journal articles: the reader's "other" cannot remove a lab, and its "human"
    # cannot add one that PubMed types as a review. The count rests on metadata alone.
    papers = three_labs(pub_types=("Journal Article",))
    papers[2]["pub_types"] = ["Review"]
    use_papers(monkeypatch, papers)
    unsure = {**HUMAN_RCT, "population": "other", "study_type": "other"}
    g = graph.build("X", families=["local"], llm=FakeLLM({"local": unsure}))
    assert g["stats"]["groups"] == 2
    assert vote(g, "Two independent groups")["vote"] == 0
    papers[2]["pub_types"] = ["Journal Article"]
    use_papers(monkeypatch, papers)
    g = graph.build("X", families=["local"], llm=FakeLLM({"local": unsure}))
    v = vote(g, "Three or more independent groups")
    assert v["vote"] == 1 and "publication types" in v["detail"]
    for t in (["Letter"], ["Editorial"], ["Comment"]):
        papers[2]["pub_types"] = t
        use_papers(monkeypatch, papers)
        assert graph.build("X", families=["local"], llm=FakeLLM({"local": HUMAN_RCT}))["stats"]["groups"] == 2


def test_a_retracted_paper_is_not_original_data():
    assert not graph._is_original({"pub_types": ["Journal Article", "Retracted Publication"]})
    assert graph._is_original({"pub_types": ["Journal Article"]})


def test_a_read_group_takes_the_name_of_its_lab_over_every_paper(monkeypatch):
    # Read alone, the newest Zagreb paper names its own last author; over every paper found it
    # belongs to the Sikirić lab, and the page must call it that everywhere.
    def paper(pmid, last):
        return {"pmid": pmid, "doi": None, "pmcid": None, "title": f"P{pmid}", "year": 2024, "journal": "J",
                "abstract": "Rats were given 10 µg/kg.", "pub_types": ["Journal Article"],
                "authors": [{"name": last, "last": last, "initials": "A" if last == "Skrtic" else "P",
                             "affiliation": "Department of Pharmacology, University of Zagreb, Croatia"}]}
    use_papers(monkeypatch, [paper("1", "Skrtic"), paper("2", "Sikirić"), paper("3", "Sikirić")])
    g = graph.build("X", families=["local"], llm=FakeLLM({"local": animal_reading}), limit=1)
    want = "Sikirić P lab, University of Zagreb"
    assert g["groups"][0]["label"] == want
    assert g["stats"]["read_groups"]["top"][0]["label"] == want
    assert g["stats"]["hit_groups"]["top"][0]["label"] == want


def test_retier_reworks_votes_from_saved_readings_and_keeps_the_rest(monkeypatch):
    use_papers(monkeypatch, three_labs() + ZAGREB)
    g = graph.build("X", families=["local"], llm=FakeLLM({"local": HUMAN_RCT}), limit=3)
    want = copy.deepcopy(g)
    saved = copy.deepcopy(g)
    saved.update(tier="ACT_ON", trust=1.0, votes=[{"name": "Old", "vote": 3, "detail": ""}],
                 safety={"summary": {"reported": ["kept"]}}, built={"seconds": 1})
    for p in saved["papers"]:
        p.update(tier="ACT_ON", votes=[], group=99)
    # No model is passed: a re-tier reads nothing.
    out = graph.retier(saved)
    assert out["tier"] == want["tier"] and out["votes"] == want["votes"]
    assert [p["tier"] for p in out["papers"]] == [p["tier"] for p in want["papers"]]
    assert out["safety"] == {"summary": {"reported": ["kept"]}} and out["built"] == {"seconds": 1}
    # Without every paper found, the counts over them stay as saved.
    assert out["stats"]["hit_groups"] == want["stats"]["hit_groups"] and out["stats"]["found"] == 9
    every = [p for p in three_labs() + ZAGREB]
    assert graph.retier(saved, every)["stats"]["hit_groups"] == want["stats"]["hit_groups"]


def test_retier_cli_never_reaches_the_network(monkeypatch, tmp_path, capsys):
    import sys

    from evidence import __main__ as cli
    use_papers(monkeypatch, three_labs())
    g = graph.build("X", families=["local"], llm=FakeLLM({"local": HUMAN_RCT}))
    g["safety"] = {"summary": {}}
    path = tmp_path / "x.json"
    path.write_text(json.dumps({**g, "tier": "SET_ASIDE"}))
    monkeypatch.undo()  # the real search code, through an empty cache
    monkeypatch.setattr(cache, "DIR", tmp_path / "cache")
    monkeypatch.setattr(cache, "TRANSPORT", lambda url, params: (_ for _ in ()).throw(AssertionError(url)))
    monkeypatch.setattr(sys, "argv", ["evidence", "--retier", str(path)])
    assert cli.main() == 0
    out = json.loads(path.read_text())
    assert out["tier"] == g["tier"] and out["safety"] == {"summary": {}} and "retiered" in out["built"]
    assert "not in the cache" in capsys.readouterr().err
