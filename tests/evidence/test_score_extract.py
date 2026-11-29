"""The gold-set scorer on a tiny made-up graph, so the expected numbers can be worked out by hand."""

import json
from pathlib import Path

import evidence_fakes  # noqa: F401 - puts the repo on sys.path
import pytest

from evidence.gold import score_extract as S

FIELDS = ["population", "species", "study_type", "n", "dose", "dose_unit", "route", "outcome"]


def reading(**kw):
    base = {f: None for f in FIELDS}
    base.update(kw)
    return base


def paper(pmid, fields, agree, by_family=None):
    return {"pmid": pmid, "extract": {"fields": fields, "agree": agree,
                                      "by_family": by_family or {"local": fields}}}


GOLD = {"verified_by": "test", "papers": [
    {"pmid": "1", "population": "animal", "species": "rat", "n": 20, "dose": 10, "dose_unit": "µg/kg",
     "route": "intraperitoneal", "lab": "Zagreb"},
    {"pmid": "2", "population": ["human", "in_vitro"], "species": "human", "n": 12, "dose": None,
     "dose_unit": None, "route": None, "lab": "Zagreb"},
    {"pmid": "3", "population": "review", "species": None, "n": None, "dose": None, "dose_unit": None,
     "route": None, "lab": "Ankara"},
    {"pmid": "404", "population": "animal", "species": "rat", "n": 1, "dose": None, "dose_unit": None,
     "route": None, "lab": "Nowhere"},  # not in the graph
]}

T = {f: True for f in FIELDS}


def graph():
    p1 = reading(population="animal", species="Rat", n=20, dose=0.01, dose_unit="mg/kg", route="intraperitoneal")
    # Paper 2: population right (any listed answer counts), species right, n wrong; readers disagreed on n.
    p2 = reading(population="in_vitro", species="human", n=40)
    # Paper 3: species and route wrong, readers disagreed on those two.
    p3 = reading(population="review", species="rat", route="oral")
    return {"papers": [paper("1", p1, T),
                       paper("2", p2, {**T, "n": False}),
                       paper("3", p3, {**T, "species": False, "route": False})],
            "groups": [{"id": 1, "pmids": ["1", "3"]}, {"id": 2, "pmids": ["2"]}]}


def test_per_field_accuracy():
    r = S.score(graph(), GOLD)
    assert r["gold_papers"] == 4 and r["gold_papers_in_graph"] == 3
    assert r["per_field"]["population"] == 1.0
    assert r["per_field"]["species"] == pytest.approx(0.667, abs=1e-3)
    assert r["per_field"]["n"] == pytest.approx(0.667, abs=1e-3)
    assert r["per_field"]["dose"] == 1.0  # 0.01 mg/kg is 10 µg/kg; null matches null
    assert r["per_field"]["route"] == pytest.approx(0.667, abs=1e-3)
    assert r["per_family"]["local"] == r["per_field"]


def test_agreed_versus_disagreed_split():
    r = S.score(graph(), GOLD)
    # 18 scored field-pairs: 3 disagreed (all wrong), 15 agreed (all right).
    assert r["n_disagreed"] == 3 and r["disagreed_acc"] == 0.0
    assert r["n_agreed"] == 15 and r["agreed_acc"] == 1.0


def test_unavailable_agreement_gives_none():
    g = graph()
    for p in g["papers"]:
        p["extract"]["agree"] = {f: None for f in FIELDS}
    r = S.score(g, GOLD)
    assert r["agreed_acc"] is None and r["disagreed_acc"] is None


def test_group_purity_and_counts():
    r = S.score(graph(), GOLD)
    # Group 1 mixes Zagreb and Ankara (majority 1 of 2); group 2 is pure.
    assert r["group_purity"] == pytest.approx(2 / 3, abs=1e-3)
    assert r["gold_labs"] == 2 and r["computed_groups"] == 2


def test_null_baseline():
    r = S.score(graph(), GOLD)
    # Gold nulls: paper 1 none, paper 2 dose/unit/route (3), paper 3 species/n/dose/unit/route (5).
    assert r["null_baseline_acc"] == pytest.approx(8 / 18, abs=1e-3)


def test_gold_as_plain_list_also_works():
    assert S.score(graph(), GOLD["papers"])["per_field"] == S.score(graph(), GOLD)["per_field"]


def test_shipped_gold_file_is_well_formed():
    gold = json.loads(S.GOLD.read_text())
    assert gold["verified_by"].startswith("subagent from abstracts")
    rows = gold["papers"]
    assert 25 <= len(rows) <= 40
    assert len({r["pmid"] for r in rows}) == len(rows)
    need = {"pmid", "population", "species", "n", "dose", "dose_unit", "route", "lab"}
    assert all(need <= set(r) for r in rows)
    assert len({r["lab"] for r in rows}) > 1  # more than one lab, so grouping is tested


def test_only_score_files_open_the_gold():
    root = Path(S.__file__).resolve().parents[2]
    for py in list((root / "evidence").rglob("*.py")):
        if py.name.startswith("score"):
            continue
        assert "bpc157_gold" not in py.read_text(), f"{py} mentions the gold file"


def test_inverse_purity_and_pairwise_f1():
    r = S.score(graph(), GOLD)
    # Zagreb's two papers are split over both groups, so each lab's best group holds 1 of its papers: 2 of 3.
    assert r["group_inverse_purity"] == pytest.approx(2 / 3, abs=1e-3)
    # Pairs: (1,2) same lab, split (miss); (1,3) grouped, different labs (false join); (2,3) neither. F1 = 0.
    assert r["group_pairwise_f1"] == 0.0


def test_singleton_groups_do_not_score_perfectly():
    g = graph()
    g["groups"] = [{"id": i, "pmids": [p]} for i, p in enumerate(["1", "2", "3"], 1)]
    r = S.score(g, GOLD)
    assert r["group_purity"] == 1.0  # purity alone rewards splitting everything
    assert r["group_inverse_purity"] == pytest.approx(2 / 3, abs=1e-3)
    assert r["group_pairwise_f1"] == 0.0


def test_model_read_scores_leave_out_papers_settled_by_metadata():
    g = graph()
    for p in g["papers"]:
        p.update(pub_types=["Journal Article"], abstract="Some abstract.")
    g["papers"][2]["pub_types"] = ["Review"]  # paper 3: settled without a model
    r = S.score(g, GOLD)
    m = r["model_read"]
    assert m["papers"] == 2
    # Papers 1 and 2: 12 fields, all right except paper 2's n.
    assert m["overall_acc"] == pytest.approx(11 / 12, abs=1e-3)
    assert m["per_field"]["n"] == 0.5
    assert m["null_baseline_acc"] == pytest.approx(3 / 12, abs=1e-3)
    assert r["overall_acc"] != m["overall_acc"]


def test_gold_tissue_paper_follows_referee_meaning():
    # Artery rings from bypass patients: nobody was dosed, so not "human" and no n of people.
    row = next(r for r in json.loads(S.GOLD.read_text())["papers"] if r["pmid"] == "42123221")
    assert row["population"] == "in_vitro" and row["n"] is None
