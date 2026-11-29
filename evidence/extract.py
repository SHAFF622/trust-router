"""
Read each paper twice, by two different model families, and keep track of
where the two readings agree.

One model reading an abstract will state a sample size or a dose with the
same confidence whether it found it or made it up. A second reader from a
different family makes different mistakes, so a field both landed on is more
likely to be right, and a field they disagree on is flagged rather than
hidden. Plain code does the comparing; no model judges another.

Reviews, letters and comments are recognised from PubMed's publication
types and never sent to a model: they have no population of their own to
extract. Nor is a paper with no abstract, since a model handed only a title
fills in the rest from imagination.
"""

from __future__ import annotations

import re

FIELDS = ["population", "species", "study_type", "n", "dose", "dose_unit", "route", "outcome"]
POPULATIONS = {"human", "animal", "in_vitro", "review", "other"}
STUDY_TYPES = ["rct", "controlled_trial", "uncontrolled_trial", "observational", "case_report",
               "animal_study", "in_vitro", "review", "other"]
ROUTES = ["oral", "intragastric", "intraperitoneal", "subcutaneous", "intramuscular",
          "intravenous", "topical", "local_injection", "other"]
# The fields the compound-level agreement number is built from. Outcome and
# study type are free-ish text and disagree on wording more than on substance.
KEY_FIELDS = ["population", "species", "n", "dose", "route"]

# Dose units we can put on one scale, in µg/kg.
_PER_KG = {"g/kg": 1e6, "mg/kg": 1e3, "µg/kg": 1.0, "ng/kg": 1e-3, "pg/kg": 1e-6}

PROMPT = """Read this paper's title and abstract and report what the study actually did.
Use ONLY what the text states. If something is not stated, use null. Never guess a number.

Title: {title}
Publication types: {pub_types}
Abstract: {abstract}

Reply with one JSON object and nothing else, with exactly these keys:
  "population": one of
      "human"    people were the subjects: a trial, case report, cohort, or patients treated or followed
      "animal"   live animals were given the compound
      "in_vitro" cells, tissue samples (even human tissue), enzymes or materials tested in the lab
      "review"   a review, systematic review, meta-analysis or narrative overview of other studies
      "other"    anything else: commentary, letter, editorial, withdrawal notice, a lab assay method,
                 or an analysis of websites, search results, social media or AI chatbot answers
  "species": the main species studied, singular and lowercase (e.g. "rat", "mouse", "human"), or null
  "study_type": one of {study_types}
  "n": number of people or animals studied, as an integer; never a count of websites, questions,
       samples, papers or chatbot answers; null if not stated
  "dose": the main dose as a number (if several, the first one given), or null
  "dose_unit": its unit exactly as written (e.g. "µg/kg", "mg/kg", "ng/kg", "mg"), or null
  "route": one of {routes}, or null
  "outcome": the main finding in under 12 words, or null
  "quotes": an object mapping each non-null field above to the shortest exact phrase from the abstract that supports it
"""


def _skill_text() -> str:
    """A short excerpt of the critical-thinking skill, if the skills package is present."""
    try:
        import skills
        return skills.load("scientific-critical-thinking", max_chars=1500) or ""
    except Exception:  # noqa: BLE001 - the skill is optional context, never a reason to fail
        return ""


# Publication types that carry no study of their own.
NOT_RESEARCH = ("letter", "editorial", "comment", "news", "retraction of publication")
# The population each study type implies. A reading that says "human" and
# "in_vitro" at once contradicts itself, so its population is not trusted.
STUDY_POPULATION = {"rct": "human", "controlled_trial": "human", "uncontrolled_trial": "human",
                    "case_report": "human", "animal_study": "animal", "in_vitro": "in_vitro",
                    "review": "review"}


def is_review(paper: dict) -> bool:
    return any("review" in (t or "").lower() for t in paper.get("pub_types") or [])


def is_not_research(paper: dict) -> bool:
    return any((t or "").lower() in NOT_RESEARCH for t in paper.get("pub_types") or [])


def from_metadata(paper: dict) -> dict | None:
    """
    A reading made without a model, when the metadata already settles it: a
    review, a letter or comment, or a paper with no abstract (a model given
    only a title invents the rest). None when the paper needs reading.
    """
    if is_review(paper):
        return _empty(population="review", study_type="review")
    if is_not_research(paper):
        return _empty(population="other", study_type="other")
    if not (paper.get("abstract") or "").strip():
        return _empty()
    return None


def _norm_text(v) -> str:
    return re.sub(r"\s+", " ", str(v)).strip().lower()


def _norm_unit(u) -> str | None:
    if u is None:
        return None
    u = _norm_text(u).replace(" ", "").replace("μ", "µ")
    u = re.sub(r"^(ug|mcg|µg)", "µg", u)
    u = u.replace("/kgbw", "/kg").replace("/kgbodyweight", "/kg")
    return u or None


def _num(v) -> float | None:
    if isinstance(v, bool) or v is None:
        return None
    if isinstance(v, (int, float)):
        return float(v)
    m = re.search(r"-?\d+(?:[.,]\d+)?", str(v).replace(",", ""))
    return float(m.group()) if m else None


def _clean(raw: dict, abstract: str) -> dict:
    """Coerce one model reply into the field shapes, dropping anything off the menu."""
    out = {f: raw.get(f) for f in FIELDS}
    for f in ("population", "species", "study_type", "route", "dose_unit", "outcome"):
        v = out[f]
        out[f] = v.strip() if isinstance(v, str) and v.strip() and v.strip().lower() != "null" else None
    pop = _norm_text(out["population"]).replace(" ", "_").replace("-", "_") if out["population"] else None
    out["population"] = pop if pop in POPULATIONS else None
    st = _norm_text(out["study_type"]).replace(" ", "_") if out["study_type"] else None
    out["study_type"] = st if st in STUDY_TYPES else ("other" if st else None)
    rt = _norm_text(out["route"]).replace(" ", "_") if out["route"] else None
    out["route"] = rt if rt in ROUTES else ("other" if rt else None)
    implied = STUDY_POPULATION.get(out["study_type"])
    if out["population"] and implied and implied != out["population"]:
        out["population"] = None
    if out["species"]:
        out["species"] = _norm_text(out["species"])
    n = _num(out["n"])
    out["n"] = int(n) if n is not None and n > 0 else None
    out["dose"] = _num(out["dose"])
    # Keep a quote only if it really is in the abstract: a quote the model
    # wrote itself proves nothing.
    flat = _norm_text(abstract)
    quotes = raw.get("quotes") if isinstance(raw.get("quotes"), dict) else {}
    out["_quotes"] = {f: q for f, q in quotes.items()
                      if f in FIELDS and isinstance(q, str) and q.strip() and _norm_text(q) in flat}
    return out


def _empty(**known) -> dict:
    out = {f: None for f in FIELDS}
    out.update(known)
    out["_quotes"] = {}
    return out


def extract_one(llm, paper: dict, family: str) -> dict:
    """
    One family's reading of one paper: field -> value or None, plus "_quotes".
    Never raises; a failed or malformed reply gives all None and `"_failed": True`.
    """
    known = from_metadata(paper)
    if known is not None:
        return known
    prompt = PROMPT.format(title=paper.get("title") or "", abstract=(paper.get("abstract") or "(no abstract)")[:6000],
                           pub_types=", ".join(paper.get("pub_types") or []) or "unknown",
                           study_types=", ".join(f'"{s}"' for s in STUDY_TYPES),
                           routes=", ".join(f'"{r}"' for r in ROUTES))
    try:
        raw = llm.ask_json(family, prompt, schema_keys=FIELDS, max_tokens=700, system=_skill_text())
    except Exception as e:  # noqa: BLE001 - one paper's failure must not stop the graph
        return {**_empty(), "_failed": True, "_error": e.__class__.__name__}
    if raw is None:
        return {**_empty(), "_failed": True}
    return _clean(raw, paper.get("abstract") or "")


def _to_ug_per_kg(dose, unit) -> float | None:
    u = _norm_unit(unit)
    if dose is None or u not in _PER_KG:
        return None
    return dose * _PER_KG[u]


def _close(a: float, b: float, tol: float) -> bool:
    return abs(a - b) <= tol * max(abs(a), abs(b))


def agrees(field: str, a: dict, b: dict) -> bool:
    """Do two readings agree on one field? Both null counts as agreeing."""
    va, vb = a.get(field), b.get(field)
    if field == "n":
        if va is None or vb is None:
            return va is None and vb is None
        return _close(float(va), float(vb), 0.10)
    if field in ("dose", "dose_unit"):
        da, db = _to_ug_per_kg(a.get("dose"), a.get("dose_unit")), _to_ug_per_kg(b.get("dose"), b.get("dose_unit"))
        if da is not None and db is not None:
            return _close(da, db, 0.01)  # 10 µg/kg and 0.01 mg/kg are the same dose
        if field == "dose":
            if va is None or vb is None:
                return va is None and vb is None
            return _norm_unit(a.get("dose_unit")) == _norm_unit(b.get("dose_unit")) and _close(va, vb, 0.01)
        return _norm_unit(va) == _norm_unit(vb)
    if va is None or vb is None:
        return va is None and vb is None
    return _norm_text(va) == _norm_text(vb)


def extract(llm, paper: dict, families: list[str]) -> dict:
    """
    Every family's reading of one paper, the fields to show, and where they agree.

    `fields` takes the first family's value; when the first family failed, the
    next one's. `agree[f]` is True/False with two or more families, and None
    with one (or for a review, which no model read): a single reader cannot
    agree with anyone, and pretending otherwise would fake the independence
    this whole check rests on.
    """
    by_family = {fam: extract_one(llm, paper, fam) for fam in families}
    good = [fam for fam in families if not by_family[fam].get("_failed")]
    if good:
        first = by_family[good[0]]
    else:  # no reader answered (or none was available); the metadata may still say what it is
        first = from_metadata(paper) or _empty()
    fields = {f: first.get(f) for f in FIELDS}
    if len(families) < 2 or from_metadata(paper) is not None:
        agree = {f: None for f in FIELDS}  # one reader, or settled by the metadata and not by a model
    elif len(good) < len(families):
        agree = {f: False for f in FIELDS}  # a reader that gave no answer agrees with nothing
    else:
        a = by_family[families[0]]
        agree = {f: all(agrees(f, a, by_family[o]) for o in families[1:]) for f in FIELDS}
    return {"fields": fields, "by_family": by_family, "agree": agree}
