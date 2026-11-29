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
    assert out["primary"] is None  # only a SUPPORTED paper is ever the primary
    assert out["closest"]["paper"]["pmid"] == "300"  # shown so the reader can see why it falls short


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
    sys_, species = T.classify("It has not yet been tested in humans. Rats healed faster.")
    assert sys_ == "animal_in_vivo" and species == {"rat"}


def test_human_as_the_source_of_a_molecule_is_not_a_human_study():
    text = "BPC 157 is isolated from human gastric juice. It sped up tendon outgrowth in cultured rat fibroblasts."
    assert T.system(text) == "in_vitro"
    assert T.population_match("BPC-157 heals tendons in humans", {"title": "", "abstract": text}) is False
    assert T.system("In 40 patients and in rats, BPC-157 helped.") == "human_in_vivo"


# Every example sentence from the review of the first version, with the system it must get.
@pytest.mark.parametrize("text,expected", [
    ("Wistar albino animals were treated in vivo with BPC-157.", "animal_in_vivo"),
    ("Sprague-Dawley models of tendon injury healed faster.", "animal_in_vivo"),
    ("Hamsters and monkeys received the peptide.", "animal_in_vivo"),
    ("In a mouse model of tendon injury BPC-157 improved healing, suggesting benefit for patients.", "animal_in_vivo"),
    ("This may help women with tendon injuries.", "unknown"),
    ("BPC-157 accelerated outgrowth in human tendon explants.", "ex_vivo_tissue"),
    ("Human tendon tissue from surgery was treated with BPC-157.", "ex_vivo_tissue"),
    ("Biopsies were taken from the tendons.", "ex_vivo_tissue"),
    ("BPC-157 grew human tendon organoids faster.", "ex_vivo_tissue"),
    ("BPC-157 improved healing in rat tendon explants.", "ex_vivo_tissue"),
    ("Xenograft tumours shrank.", "animal_in_vivo"),
    ("BALB/c and C57BL/6 mice were injected.", "animal_in_vivo"),
    ("Rabbits, dogs, pigs and zebrafish were studied.", "animal_in_vivo"),
    ("Cells from a cell line were cultured with BPC-157.", "in_vitro"),
    ("In this human study, tendon cells were cultured; improved healing in 20 subjects.", "human_in_vivo"),
    ("In 40 patients with chronic tendinopathy, BPC-157 improved healing.", "human_in_vivo"),
    ("A randomized clinical trial of BPC-157.", "human_in_vivo"),
    ("Healing was seen in humans.", "human_in_vivo"),
    ("Rats were randomized into three groups.", "animal_in_vivo"),
    ("It was given in vivo.", "animal_in_vivo"),
    ("No human data were collected.", "unknown"),
])
def test_system_classifier(text, expected):
    assert T.system(text) == expected


def test_species_are_named():
    assert T.classify("Wistar rats and C57BL/6 mice")[1] == {"rat", "mouse"}
    assert T.classify("Macaques were studied")[1] == {"monkey"}


def test_human_claim_with_wistar_animals_is_never_supported(offline, monkeypatch):
    animal = {"pmid": "400", "title": "BPC-157 tendon healing study", "year": 2020, "journal": "J", "pub_types": ["Journal Article"],
              "abstract": "Wistar albino animals were studied in vivo. Tendon healing improved after BPC-157."}
    monkeypatch.setattr(T, "search", lambda compound, **kw: [animal])
    llm = FakeLLM({"BPC-157 tendon healing study": {
        "verdict": "SUPPORTED", "quote": "Tendon healing improved after BPC-157.", "reason": "healing improved"}})
    out = T.trace("BPC-157 heals tendons in humans", llm)
    assert out["verdict"] != "SUPPORTED" and out["primary"] is None
    assert out["abstract_system"] == "animal_in_vivo"


def test_mouse_paper_with_benefit_for_patients_is_not_human(offline, monkeypatch):
    paper = {"pmid": "401", "title": "BPC-157 tendon healing in a mouse model", "year": 2020, "journal": "J", "pub_types": [],
             "abstract": "In a mouse model, BPC-157 improved tendon healing, suggesting benefit for patients."}
    assert T.system(paper["abstract"]) == "animal_in_vivo"
    monkeypatch.setattr(T, "search", lambda compound, **kw: [paper])
    llm = FakeLLM({"BPC-157 tendon healing in a mouse": {
        "verdict": "SUPPORTED", "quote": paper["abstract"], "reason": "benefit"}})
    out = T.trace("BPC-157 heals tendons in humans", llm)
    assert out["verdict"] != "SUPPORTED" and out["primary"] is None


def test_genuine_human_study_with_cultured_cells_stays_supported(offline, monkeypatch):
    paper = {"pmid": "402", "title": "BPC-157 tendon healing human study", "year": 2021, "journal": "J", "pub_types": [],
             "abstract": "In this human study, tendon cells were cultured with BPC-157. Healing improved in 20 subjects given BPC-157."}
    monkeypatch.setattr(T, "search", lambda compound, **kw: [paper])
    llm = FakeLLM({"BPC-157 tendon healing human": {
        "verdict": "SUPPORTED", "quote": "Healing improved in 20 subjects given BPC-157.", "reason": "subjects"}})
    out = T.trace("BPC-157 heals tendons in humans", llm)
    assert out["verdict"] == "SUPPORTED" and out["primary"]["pmid"] == "402"
    assert out["quote_system"] == "human_in_vivo"
    assert out["population_match"] is True


def test_rat_claim_with_explant_quote_is_unclear(offline, monkeypatch):
    paper = {"pmid": "403", "title": "BPC-157 and tendon healing in rats", "year": 2010, "journal": "J", "pub_types": [],
             "abstract": "Wistar rats had Achilles tendon injury. BPC-157 accelerated the outgrowth of tendon explants."}
    monkeypatch.setattr(T, "search", lambda compound, **kw: [paper])
    llm = FakeLLM({"BPC-157 and tendon healing in rats": {
        "verdict": "SUPPORTED", "quote": "BPC-157 accelerated the outgrowth of tendon explants.", "reason": "faster"}})
    out = T.trace("BPC-157 accelerates tendon healing in rats", llm)
    assert out["verdict"] == "UNCLEAR" and out["primary"] is None
    assert out["quote_system"] == "ex_vivo_tissue"
    assert "ex vivo" in out["reason"] and "rat" in out["reason"]
    assert out["closest"]["paper"]["pmid"] == "403"


def test_nothing_supports_sets_closest_not_primary(offline, monkeypatch):
    monkeypatch.setattr(T, "search", lambda compound, **kw: FX["rat_hits"])
    llm = FakeLLM({"BPC-157 and Achilles": {
        "verdict": "UNCLEAR", "quote": "Tendon healing improved in rats given BPC-157.", "reason": "rats only"}})
    out = T.trace("BPC-157 heals tendons in humans", llm)
    assert out["primary"] is None
    assert set(out["closest"]) == {"paper", "quote", "verdict", "reason"}
    assert out["closest"]["paper"]["pmid"] == "300"


def _paper(pmid, review=False, abstract="BPC-157 tendon healing was studied in 30 patients.", title=None):
    return {"pmid": pmid, "doi": None, "pmcid": None, "title": title or f"BPC-157 tendon healing {pmid}", "year": 2020,
            "journal": "J", "abstract": abstract, "authors": [], "pub_types": ["Review"] if review else ["Journal Article"]}


def _graph(monkeypatch, papers, refs):
    by = {p["pmid"]: p for p in papers}
    calls = []

    def references(pmid):
        calls.append(pmid)
        return [{"pmid": r, "title": by[r]["title"], "year": 2020, "doi": None, "journal": "", "authors": []} for r in refs.get(pmid, [])]
    monkeypatch.setattr(T, "references", references)
    monkeypatch.setattr(T, "fetch_papers", lambda pmids: [by[x] for x in pmids if x in by])
    return calls


SUPPORT = {"verdict": "SUPPORTED", "quote": "BPC-157 tendon healing was studied in 30 patients.", "reason": "ok"}


def test_depth_limit_stops_the_walk(monkeypatch):
    papers = [_paper("1", True), _paper("2", True), _paper("3")]
    _graph(monkeypatch, papers, {"1": ["2"], "2": ["3"]})
    monkeypatch.setattr(T, "search", lambda compound, **kw: [papers[0]])
    llm = FakeLLM({"BPC-157 tendon healing 3": SUPPORT})
    assert T.trace("BPC-157 heals tendons in humans", llm, max_depth=1)["primary"] is None
    out = T.trace("BPC-157 heals tendons in humans", llm, max_depth=2)
    assert out["primary"]["pmid"] == "3" and out["chain"] == ["1", "2", "3"]  # a review citing a review


def test_citation_cycle_terminates(monkeypatch):
    papers = [_paper("1", True), _paper("2", True)]
    calls = _graph(monkeypatch, papers, {"1": ["2"], "2": ["1"]})
    monkeypatch.setattr(T, "search", lambda compound, **kw: papers)
    out = T.trace("BPC-157 heals tendons in humans", FakeLLM({}), max_depth=5)
    assert out["primary"] is None and out["is_review_only"] is True
    assert sorted(calls) == ["1", "2"]  # each review expanded once


def test_budget_exhaustion_stops_everything(monkeypatch):
    prim = [_paper(str(i)) for i in range(10, 16)]
    review = _paper("1", True)
    calls = _graph(monkeypatch, prim + [review], {"1": [p["pmid"] for p in prim]})
    monkeypatch.setattr(T, "search", lambda compound, **kw: [review] + prim)
    monkeypatch.setattr(T, "MAX_CHECKS", 2)
    llm = FakeLLM({})
    T.trace("BPC-157 heals tendons in humans", llm)
    assert len(llm.asked) == 2


@pytest.mark.parametrize("claim,expected", [
    ("does BPC 157 heal tendons", "BPC-157"), ("BPC157 works?", "BPC-157"), ("TB500 for healing", "TB-500"),
    ("TB 500 for healing", "TB-500"), ("tb-500 for healing", "TB-500"), ("they say PT 141 works", "PT-141"),
])
def test_compound_spacing_variants(claim, expected):
    assert T.find_compound(claim) == expected


def test_ranking_ignores_the_compound_name():
    papers = [{"pmid": "1", "title": "BPC-157 colitis", "abstract": "BPC-157 BPC-157 BPC-157."},
              {"pmid": "2", "title": "Tendon healing", "abstract": "Tendon healing improved."}]
    assert [p["pmid"] for p in T.rank_papers("BPC-157 heals tendon", papers)] == ["2"]


def test_muscle_quote_for_a_tendon_claim_is_never_supported(offline, monkeypatch):
    paper = {"pmid": "500", "title": "BPC-157 as therapy for crush injury in the rat", "year": 2008, "journal": "J", "pub_types": [],
             "abstract": "Rats had a muscle crush injury. BPC-157 improved muscle healing, macroscopically and functionally. Gait was normal."}
    monkeypatch.setattr(T, "search", lambda compound, **kw: [paper])
    llm = FakeLLM({"BPC-157 as therapy": {"verdict": "SUPPORTED", "quote": "BPC-157 improved muscle healing, macroscopically and functionally.", "reason": "healing"}})
    paper2 = dict(paper, abstract="Rats had a muscle crush injury. BPC-157 improved muscle healing, macroscopically and functionally. Gait was normal.")
    out = T.check("BPC-157 accelerates tendon healing in rats", paper2, llm, "local")
    assert out["verdict"] == "UNCLEAR" and out["reason"] == "the quoted result is about muscle, not tendon"
    assert T.trace("BPC-157 accelerates tendon healing in rats", llm)["primary"] is None


def test_tendon_quote_stays_supported_with_synonyms(offline, monkeypatch):
    paper = {"pmid": "501", "title": "BPC-157 and Achilles repair in rats", "year": 2010, "journal": "J", "pub_types": [],
             "abstract": "Wistar rats had Achilles tendon transection. BPC-157 accelerated Achilles healing in vivo."}
    llm = FakeLLM({"BPC-157 and Achilles": {"verdict": "SUPPORTED", "quote": "BPC-157 accelerated Achilles healing in vivo.", "reason": "ok"}})
    assert T.check("BPC-157 accelerates tendon healing in rats", paper, llm, "local")["verdict"] == "SUPPORTED"


def test_topic_terms_drop_compound_species_and_verbs():
    assert T.topic_terms("BPC-157 accelerates tendon healing in rats") == [{"tend", "achi", "teno"}]
    assert {"gut", "gast", "inte", "coli"} in T.topic_terms("BPC-157 heals the gut in mice")


def test_biopsies_from_patients_stay_capped():
    paper = {"title": "BPC-157 tendon", "abstract": "Tendon biopsies from 12 patients were taken. BPC-157 improved tendon healing in 12 patients."}
    assert T.system("Tendon biopsies from 12 patients were taken.") == "ex_vivo_tissue"


BPC_RAT = json.loads((Path(__file__).resolve().parents[1] / "fixtures" / "claims" / "pmid_14554208.json").read_text())
BPC_BACKGROUND = "Currently in clinical trials for inflammatory bowel disease (PLD-116, PL 14736, Pliva), it ameliorates internal and external wound healing."
BPC_RECOVERY = next(s for s in T._sentences(BPC_RAT["abstract"]) if s.startswith("In comparison, pentadecapeptide BPC 157 fully improves recovery"))


def test_clinical_trials_background_is_not_human_enrolment(offline, monkeypatch):
    assert T.classify(BPC_BACKGROUND)[0] != "human_in_vivo"
    monkeypatch.setattr(T, "search", lambda compound, **kw: [BPC_RAT])
    llm = FakeLLM({"Gastric pentadecapeptide": {"verdict": "SUPPORTED", "quote": BPC_BACKGROUND, "reason": "x"}})
    out = T.trace("BPC-157 heals tendons in humans", llm)
    assert out["verdict"] != "SUPPORTED"


@pytest.mark.parametrize("text", ["In a clinical trial of 40 runners, pain fell.", "This was a randomized clinical trial."])
def test_clinical_trial_with_enrolment_shape_is_human(text):
    assert T.classify(text)[0] == "human_in_vivo"


def test_fibroblasts_in_vivo_histology_is_not_in_vitro():
    assert T.classify("In rats, superior formation of fibroblasts and collagen.")[0] == "animal_in_vivo"


def test_unknown_quote_takes_earlier_sentence_system_not_next(offline, monkeypatch):
    assert T.quote_system(BPC_RECOVERY, BPC_RAT["abstract"]) == ("animal_in_vivo", {"rat"})
    abstract = "Controls healed. BPC-157 improved recovery. In cultured cells, growth rose."
    assert T.quote_system("BPC-157 improved recovery.", abstract)[0] == "unknown"
    monkeypatch.setattr(T, "search", lambda compound, **kw: [BPC_RAT])
    llm = FakeLLM({"Gastric pentadecapeptide": {"verdict": "SUPPORTED", "quote": BPC_RECOVERY, "reason": "x"}})
    out = T.trace("BPC-157 accelerates tendon healing in rats", llm)
    assert out["verdict"] == "SUPPORTED" and out["quote_system"] == "animal_in_vivo"


# --- papers with no abstract (G) ------------------------------------------------

UNCLEAR = {"verdict": "UNCLEAR", "quote": "", "reason": "too thin to tell"}


def test_no_abstract_papers_do_not_use_the_check_budget(monkeypatch):
    bare = [_paper(str(i), abstract="") for i in range(10, 14)]
    read = _paper("20")
    _graph(monkeypatch, bare + [read], {})
    monkeypatch.setattr(T, "search", lambda compound, **kw: bare + [read])
    monkeypatch.setattr(T, "MAX_CHECKS", 1)
    llm = FakeLLM({"BPC-157 tendon healing 20": SUPPORT})
    out = T.trace("BPC-157 heals tendons in humans", llm)
    assert out["primary"]["pmid"] == "20" and len(llm.asked) == 1


def test_a_paper_with_an_abstract_beats_one_without_as_closest(monkeypatch):
    # The bare paper's title matches the claim best, so it is ranked and reached first.
    bare = _paper("10", abstract="", title="BPC-157 heals tendons: tendon healing in humans")
    read = _paper("20")
    _graph(monkeypatch, [bare, read], {})
    monkeypatch.setattr(T, "search", lambda compound, **kw: [bare, read])
    out = T.trace("BPC-157 heals tendons in humans", FakeLLM({"BPC-157 tendon healing 20": UNCLEAR}))
    assert out["closest"]["paper"]["pmid"] == "20" and out["reason"] == "too thin to tell"


def test_no_abstract_paper_is_closest_only_when_nothing_else_was_read(monkeypatch):
    bare, read = _paper("10", abstract=""), _paper("20")
    _graph(monkeypatch, [bare, read], {})
    monkeypatch.setattr(T, "search", lambda compound, **kw: [bare, read])
    # The paper with an abstract was read and clearly fails: the unread one is not shown as closest.
    out = T.trace("BPC-157 heals tendons in humans", FakeLLM({}))
    assert out["closest"] is None and out["reason"] == "no primary study backs the claim"
    monkeypatch.setattr(T, "search", lambda compound, **kw: [bare])
    out = T.trace("BPC-157 heals tendons in humans", FakeLLM({}))
    assert out["closest"]["paper"]["pmid"] == "10" and out["closest"]["reason"] == "no abstract to read"


def test_a_trial_design_alone_does_not_make_an_animal_claim_human():   # ruling B
    assert T.claim_population("Does BPC-157 heal tendons in a clinical trial in rats?") == ("animal", {"rat"})
    assert T.claim_population("A randomized study of BPC-157 in mice") == ("animal", {"mouse"})
    assert T.claim_population("BPC-157 heals tendons in animals in a randomized trial") == ("animal", set())
    # With no animal named, a trial is still a trial in people; a person word still wins over an animal.
    assert T.claim_population("A clinical trial of BPC-157 for tendons")[0] == "human"
    assert T.claim_population("BPC-157 heals tendons in rats and in patients")[0] == "human"
