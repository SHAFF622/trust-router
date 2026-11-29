"""
A compound name in; every paper about it, who wrote each one, and one tier for
the whole body of work out.

The point is the count that marketing leaves out. "Hundreds of studies" can
mean hundreds of labs or one lab publishing for thirty years. Papers are read
(by two model families when both are available), grouped into independent
labs, and then a handful of plain referees vote. router.decide, the same code
that tiers BixBench answers, turns the votes into ACT_ON, CHECK or SET_ASIDE.
No referee reads a gold answer, and no model sets a tier.
"""

from __future__ import annotations

import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # router.py sits at the repo root

from evidence import extract as X  # noqa: E402
from evidence import groups as G  # noqa: E402
from evidence import sources  # noqa: E402
from evidence.llm import LLM, available_families  # noqa: E402
from router import decide  # noqa: E402

# Other names the same compound is published under. "PL-10" on its own also
# matches an unrelated helicase gene (158 extra PubMed hits), so it is only
# searched next to "pentadecapeptide".
SYNONYMS = {
    "BPC-157": ["BPC 157", "PL 14736", '"PL-10" AND pentadecapeptide', "bepecin",
                "body protection compound 157"],
}

PRIMARY = {"human", "animal", "in_vitro"}
TRIAL_TYPES = {"rct", "controlled_trial", "uncontrolled_trial"}
# Study types whose n counts people given or observed on the compound. A
# survey of websites tagged "human" by a careless reader must not add 300
# people to the total.
HUMAN_SUBJECT_TYPES = TRIAL_TYPES | {"observational", "case_report"}
TRIAL_PUB_TYPES = ("clinical trial", "randomized controlled trial", "controlled clinical trial")


def slug(compound: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", compound.lower()).strip("-")


def synonyms_for(compound: str) -> list[str]:
    """Every other name for the compound, whichever of its names was typed."""
    s = slug(compound)
    for name, syns in SYNONYMS.items():
        names = [name, *syns]
        if s in {slug(x) for x in names}:
            return [x for x in names if x != compound]
    return []


def _key_agreement(ex: dict) -> tuple[int, int]:
    """(fields agreed, fields compared) over the key fields; (0, 0) when agreement is unavailable."""
    vals = [ex["agree"].get(f) for f in X.KEY_FIELDS]
    vals = [v for v in vals if v is not None]
    return sum(vals), len(vals)


def _is_primary(p: dict) -> bool:
    """Original research (people, animals, cells), not a review or commentary."""
    pop = p["extract"]["fields"].get("population")
    if pop is None:
        return not X.is_review(p)  # unread, so only the publication type can rule it out
    return pop in PRIMARY


def _is_human_trial(p: dict) -> bool:
    f = p["extract"]["fields"]
    if f.get("population") != "human":
        return False
    return f.get("study_type") in TRIAL_TYPES or any(
        t.lower() in TRIAL_PUB_TYPES for t in p.get("pub_types") or [])


def _human_n(papers: list[dict]) -> int:
    """People studied, over human papers whose study type means the n is people (trials, cohorts, case reports)."""
    return sum(p["extract"]["fields"].get("n") or 0 for p in papers
               if p["extract"]["fields"].get("population") == "human"
               and p["extract"]["fields"].get("study_type") in HUMAN_SUBJECT_TYPES)


def paper_votes(p: dict) -> list[dict]:
    """A paper's own tier: did both readers agree, what was studied, and how many."""
    f = p["extract"]["fields"]
    votes = []
    agreed, compared = _key_agreement(p["extract"])
    if compared:
        share = agreed / compared
        if share >= 0.8:
            votes.append({"name": "Readers agree", "vote": 1,
                          "detail": f"Both model families read {agreed} of {compared} key fields the same way."})
        elif share < 0.5:
            votes.append({"name": "Readers disagree", "vote": -1,
                          "detail": f"The two model families agree on only {agreed} of {compared} key fields."})
        else:
            votes.append({"name": "Readers partly agree", "vote": 0,
                          "detail": f"{agreed} of {compared} key fields read the same way."})
    pop = f.get("population")
    if pop == "human":
        votes.append({"name": "Studied in people", "vote": 1, "detail": "The abstract reports human subjects."})
    elif pop in ("animal", "in_vitro"):
        votes.append({"name": "Animal or cell study", "vote": 0,
                      "detail": "Results in animals or cells often do not carry over to people."})
    else:
        votes.append({"name": "No original data", "vote": -1,
                      "detail": "A review, commentary, or a paper the readers could not place."})
    n = f.get("n")
    if pop == "human" and n and n >= 100:
        votes.append({"name": "Large sample", "vote": 1, "detail": f"{n} people."})
    elif n is None and pop in PRIMARY:
        votes.append({"name": "Sample size not stated", "vote": -1, "detail": "The abstract gives no number of subjects."})
    return votes


def compound_votes(papers: list[dict], groups: list[dict], families: list[str]) -> list[dict]:
    """The compound-level referees, exactly as the spec lists them."""
    if not papers:
        return [{"name": "No papers found", "vote": -2,
                 "detail": "Neither PubMed nor Europe PMC has a paper naming this compound or its synonyms."}]
    votes = []

    by_id = {G.paper_id(p): p for p in papers}
    primary_groups = [g for g in groups if any(_is_primary(by_id[i]) for i in g["pmids"])]
    k = len(primary_groups)
    biggest = primary_groups[0]["label"] if primary_groups else ""
    if k >= 3:
        votes.append({"name": "Three or more independent groups", "vote": 1,
                      "detail": f"{k} separate labs published original data."})
    elif k == 1:
        votes.append({"name": "One independent group", "vote": -1,
                      "detail": f"All the original data comes from one lab: {biggest}."})
    elif k == 2:
        votes.append({"name": "Two independent groups", "vote": 0,
                      "detail": "Two separate labs published original data."})
    else:
        votes.append({"name": "No original data", "vote": -1,
                      "detail": "Every paper found is a review or commentary."})

    trials = [p for p in papers if _is_human_trial(p)]
    if trials:
        votes.append({"name": "Human trial found", "vote": 1,
                      "detail": f"{len(trials)} paper(s) report a trial in people."})
    else:
        votes.append({"name": "No human trial", "vote": -1,
                      "detail": "No paper reports a clinical trial in people."})

    human_n = _human_n(papers)
    if human_n >= 100:
        votes.append({"name": "Over 100 people studied", "vote": 1, "detail": f"{human_n} people across all human studies."})
    else:
        votes.append({"name": "Few people studied", "vote": 0, "detail": f"{human_n} people across all human studies."})

    share = agreement(papers)
    if share is None:
        detail = ("Only one model family available" if len(families) == 1
                  else "No model family available to read the papers")
        votes.append({"name": "Reader agreement unavailable", "vote": 0, "detail": detail})
    elif share >= 0.8:
        votes.append({"name": "Readers agree", "vote": 1,
                      "detail": f"Two model families agree on {share:.0%} of key fields."})
    elif share < 0.5:
        votes.append({"name": "Readers disagree", "vote": -1,
                      "detail": f"Two model families agree on only {share:.0%} of key fields."})
    else:
        votes.append({"name": "Readers partly agree", "vote": 0,
                      "detail": f"Two model families agree on {share:.0%} of key fields."})
    return votes


def agreement(papers: list[dict]) -> float | None:
    """Share of key fields both families read the same way, over all papers; None with fewer than two families."""
    agreed = compared = 0
    for p in papers:
        a, c = _key_agreement(p["extract"])
        agreed, compared = agreed + a, compared + c
    return agreed / compared if compared else None


def build(compound: str, synonyms=(), families=None, limit=200, llm=None, on_step=None) -> dict:
    """
    {"compound", "papers", "groups", "votes", "tier", "trust", "stats"}.

    `on_step(key, label, state)` is told as each stage starts ("running") and
    ends ("done"), for the brain view. Keys: search, extract:<family>, group, tier.
    """
    step = on_step or (lambda key, label, state: None)
    synonyms = list(synonyms) or synonyms_for(compound)
    families = available_families() if families is None else list(families)
    families = sorted(families, key=lambda f: f != "claude")  # Claude's reading is shown first when present
    llm = llm or LLM()

    step("search", "Search PubMed and Europe PMC", "running")
    papers = sources.search(compound, synonyms, limit=limit)
    try:
        hits = sources.count(compound, synonyms) if papers else 0
    except Exception:  # noqa: BLE001 - the total is a nicety; the papers in hand are what count
        hits = len(papers)
    step("search", f"Found {len(papers)} papers", "done")

    for fam in families:
        step(f"extract:{fam}", f"Read the papers ({fam})", "running")
    extracts: dict[int, dict] = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(X.extract, llm, p, families): i for i, p in enumerate(papers)}
        for fut in as_completed(futures):
            extracts[futures[fut]] = fut.result()
    for i, p in enumerate(papers):
        p["extract"] = extracts[i]
    for fam in families:
        step(f"extract:{fam}", f"Read {len(papers)} papers ({fam})", "done")

    step("group", "Group papers by lab", "running")
    groups = G.group(papers)
    by_id = {G.paper_id(p): p for p in papers}
    for g in groups:
        members = [by_id[i] for i in g["pmids"]]
        pops = [m["extract"]["fields"].get("population") for m in members]
        g.update(papers=len(members), human=pops.count("human"), animal=pops.count("animal"),
                 primary=sum(_is_primary(m) for m in members))
    step("group", f"{len(groups)} groups", "done")

    step("tier", "Tier the evidence", "running")
    for p in papers:
        p["votes"] = paper_votes(p)
        p["tier"], p["trust"] = decide(p["votes"])
        p["trust"] = round(p["trust"], 3)
    votes = compound_votes(papers, groups, families)
    tier, trust = decide(votes)
    step("tier", tier, "done")

    share = agreement(papers)
    pops = [p["extract"]["fields"].get("population") for p in papers]
    primary = sum(g["primary"] for g in groups)
    groups.sort(key=lambda g: (-g["primary"], -g["papers"], g["id"]))  # the lab with the most original data first
    for gid, g in enumerate(groups, 1):
        g["id"] = gid
        for i in g["pmids"]:
            by_id[i]["group"] = gid
    return {
        "compound": compound,
        "synonyms": synonyms,
        "families": families,
        "papers": papers,
        "groups": groups,
        "votes": votes,
        "tier": tier,
        "trust": round(trust, 3),
        "stats": {
            "papers": len(papers),
            "groups": sum(1 for g in groups if g["primary"]),
            "human_papers": pops.count("human"),
            "animal_papers": pops.count("animal"),
            "human_n": _human_n(papers),
            "agreement": round(share, 3) if share is not None else None,
            # Beyond the spec's six: total PubMed hits (the search may be capped by `limit`),
            # every group including review-only ones, and the share of original-data
            # papers that come from the largest group.
            "pubmed_hits": hits,
            "all_groups": len(groups),
            "top_group_share": round(groups[0]["primary"] / primary, 3) if groups and primary else None,
        },
    }
