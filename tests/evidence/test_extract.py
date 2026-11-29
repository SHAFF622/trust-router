"""Two-family extraction: agreement rules, bad replies, reviews. Fake model only."""

from evidence_fakes import FakeLLM, FakeLocal

from evidence import extract as X
from evidence.llm import LLM

PAPER = {"pmid": "1", "title": "BPC 157 heals tendon in rats", "pub_types": ["Journal Article"],
         "abstract": "Forty male Wistar rats received BPC 157 10 µg/kg intraperitoneally once daily. "
                     "Tendon healing improved."}


def reading(**kw):
    base = {"population": "animal", "species": "rat", "study_type": "animal_study", "n": 40,
            "dose": 10, "dose_unit": "µg/kg", "route": "intraperitoneal",
            "outcome": "Tendon healing improved", "quotes": {"n": "Forty male Wistar rats"}}
    base.update(kw)
    return base


def test_identical_readings_agree_everywhere():
    out = X.extract(FakeLLM({"local": reading(), "claude": reading()}), PAPER, ["local", "claude"])
    assert all(out["agree"].values())
    assert out["fields"]["n"] == 40 and out["fields"]["population"] == "animal"
    assert set(out["by_family"]) == {"local", "claude"}


def test_n_within_ten_percent_agrees_beyond_does_not():
    near = X.extract(FakeLLM({"local": reading(n=40), "claude": reading(n=43)}), PAPER, ["local", "claude"])
    assert near["agree"]["n"] is True
    far = X.extract(FakeLLM({"local": reading(n=40), "claude": reading(n=50)}), PAPER, ["local", "claude"])
    assert far["agree"]["n"] is False
    assert far["fields"]["n"] == 40  # the first family's value is kept, flagged


def test_strings_compare_case_and_space_insensitive():
    out = X.extract(FakeLLM({"local": reading(species="Rat"), "claude": reading(species="  rat ")}),
                    PAPER, ["local", "claude"])
    assert out["agree"]["species"] is True
    out = X.extract(FakeLLM({"local": reading(species="rat"), "claude": reading(species="mouse")}),
                    PAPER, ["local", "claude"])
    assert out["agree"]["species"] is False


def test_dose_compares_after_unit_conversion():
    out = X.extract(FakeLLM({"local": reading(dose=10, dose_unit="µg/kg"),
                             "claude": reading(dose=0.01, dose_unit="mg/kg")}), PAPER, ["local", "claude"])
    assert out["agree"]["dose"] is True and out["agree"]["dose_unit"] is True
    out = X.extract(FakeLLM({"local": reading(dose=10, dose_unit="mcg/kg"),
                             "claude": reading(dose=10, dose_unit="ng/kg")}), PAPER, ["local", "claude"])
    assert out["agree"]["dose"] is False
    out = X.extract(FakeLLM({"local": reading(dose=10, dose_unit="ug/kg"),
                             "claude": reading(dose="10", dose_unit="µg/kg")}), PAPER, ["local", "claude"])
    assert out["agree"]["dose"] is True


def test_both_null_agrees():
    out = X.extract(FakeLLM({"local": reading(n=None), "claude": reading(n=None)}), PAPER, ["local", "claude"])
    assert out["agree"]["n"] is True and out["fields"]["n"] is None


def test_prose_reply_gives_none_and_disagreement_never_raises():
    # The real client with a fake transport: two prose replies, so ask_json gives None.
    llm = LLM(local_api=FakeLocal(["The rats seemed to heal well, I think.", '{"population": "ani']))
    out = X.extract(llm, PAPER, ["local"])
    assert all(v is None for v in out["fields"].values())
    assert out["by_family"]["local"]["_failed"] is True

    two = X.extract(FakeLLM({"local": None, "claude": reading()}), PAPER, ["local", "claude"])
    assert all(v is False for v in two["agree"].values())
    assert two["fields"]["n"] == 40  # falls back to the family that answered


def test_model_exception_is_recorded_not_raised():
    class Boom:
        def ask_json(self, *a, **k):
            raise TimeoutError("slow")
    out = X.extract(Boom(), PAPER, ["local", "claude"])
    assert all(v is None for v in out["fields"].values())
    assert all(v is False for v in out["agree"].values())
    assert out["by_family"]["local"]["_error"] == "TimeoutError"


def test_review_skips_the_model():
    llm = FakeLLM({"local": reading()})
    out = X.extract(llm, {**PAPER, "pub_types": ["Journal Article", "Review"]}, ["local", "claude"])
    assert llm.asked == []
    assert out["fields"]["population"] == "review"
    assert all(v is None for v in out["agree"].values())


def test_one_family_means_agreement_unavailable():
    out = X.extract(FakeLLM({"local": reading()}), PAPER, ["local"])
    assert all(v is None for v in out["agree"].values())
    assert out["fields"]["n"] == 40


def test_off_menu_values_are_cleaned_and_fake_quotes_dropped():
    r = reading(population="Rodents", route="IP injection", n="40 rats",
                quotes={"n": "Forty male Wistar rats", "dose": "a dose the model invented"})
    out = X.extract_one(FakeLLM({"local": r}), PAPER, "local")
    assert out["population"] is None
    assert out["route"] == "other"
    assert out["n"] == 40
    assert out["_quotes"] == {"n": "Forty male Wistar rats"}


def test_in_vitro_spelling_is_normalised():
    out = X.extract_one(FakeLLM({"local": reading(population="in vitro", study_type="in_vitro")}), PAPER, "local")
    assert out["population"] == "in_vitro"


def test_letters_and_missing_abstracts_skip_the_model():
    llm = FakeLLM({"local": reading()})
    letter = X.extract(llm, {**PAPER, "pub_types": ["Letter"]}, ["local", "claude"])
    assert letter["fields"]["population"] == "other"
    bare = X.extract(llm, {**PAPER, "abstract": ""}, ["local"])
    assert all(v is None for v in bare["fields"].values())
    assert llm.asked == []
    assert all(v is None for v in letter["agree"].values())


def test_self_contradicting_reading_loses_its_population():
    out = X.extract_one(FakeLLM({"local": reading(population="human", study_type="in_vitro")}), PAPER, "local")
    assert out["population"] is None and out["study_type"] == "in_vitro"
