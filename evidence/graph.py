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
from collections import Counter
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
# Only a trial with a control group counts as a human trial. Uncontrolled
# pilots and case series are listed, but earn nothing.
CONTROLLED_TRIALS = {"rct", "controlled_trial"}
# Study types whose n counts people given the compound. Observational studies
# are left out: a survey of 188 websites tagged "human" by a careless reader
# must not add 188 people to the total.
HUMAN_SUBJECT_TYPES = TRIAL_TYPES | {"case_report"}
# Wording that means the "human" study was on tissue in a dish (artery rings
# from bypass patients), so nobody was dosed.
TISSUE = re.compile(r"\b(tissues?|ex vivo|segments?|rings?|biops(y|ies)|explants?|cells?|samples?)\b", re.I)
# Wording that means an n counts things, not people.
NOT_PEOPLE = re.compile(r"\b(websites?|locations?|sites?|samples?|cells?|segments?|rings?|questions?|items?)\b", re.I)
# A compound referee built from fields one model read can lower trust but
# never raise it, the same rule router.py follows.
ONE_FAMILY = "Only one model family read the papers, so this can lower trust but not raise it."
RETRACTED = "retracted publication"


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


def _is_original(p: dict) -> bool:
    """
    Original research by PubMed's publication types: not a review, letter,
    editorial or comment, and not retracted. No model reading is used, so the
    lab count that can raise trust never rests on one model's word.
    """
    return not (X.is_review(p) or X.is_not_research(p) or _is_retracted(p))


def _quotes(ex: dict) -> dict:
    """The supporting quotes of the reading whose fields are shown (the first family that answered)."""
    return next((r.get("_quotes") or {} for r in ex["by_family"].values() if not r.get("_failed")), {})


def _both_read(ex: dict, fields) -> bool:
    """Did two or more families read these fields the same way?"""
    return all(ex["agree"].get(f) is True for f in fields)


def _is_human_trial(p: dict) -> bool:
    """A controlled trial in people, not tissue taken from people and tested in the lab."""
    f = p["extract"]["fields"]
    if f.get("population") != "human" or f.get("study_type") not in CONTROLLED_TRIALS:
        return False
    q = _quotes(p["extract"])
    return not any(TISSUE.search(q.get(k) or "") for k in ("population", "n"))


def _counts_people(p: dict) -> bool:
    """Does this paper's n count people given the compound, backed by a quote that is not about things?"""
    f = p["extract"]["fields"]
    quote = _quotes(p["extract"]).get("n")
    return (f.get("population") == "human" and f.get("study_type") in HUMAN_SUBJECT_TYPES
            and bool(f.get("n")) and bool(quote) and not NOT_PEOPLE.search(quote))


def _human_n(papers: list[dict]) -> int:
    """People studied, over trials and case reports whose n has a quote naming people."""
    return sum(p["extract"]["fields"]["n"] for p in papers if _counts_people(p))


def _is_retracted(p: dict) -> bool:
    return any((t or "").lower() == RETRACTED for t in p.get("pub_types") or [])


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
    # The same rule as the compound referees: a field earns +1 only when two
    # families read it the same way. One reader's word can lower trust, never raise it.
    pop = f.get("population")
    if pop == "human":
        if _both_read(p["extract"], ("population",)):
            votes.append({"name": "Studied in people", "vote": 1,
                          "detail": "The abstract reports human subjects, read that way by both model families."})
        else:
            why = ONE_FAMILY if not compared else "The model families did not both read it that way."
            votes.append({"name": "Studied in people", "vote": 0,
                          "detail": f"The abstract reports human subjects. {why}"})
    elif pop in ("animal", "in_vitro"):
        votes.append({"name": "Animal or cell study", "vote": 0,
                      "detail": "Results in animals or cells often do not carry over to people."})
    else:
        votes.append({"name": "No original data", "vote": -1,
                      "detail": "A review, commentary, or a paper the readers could not place."})
    n = f.get("n")
    if _counts_people(p) and n >= 100:
        if _both_read(p["extract"], ("population", "n")):
            votes.append({"name": "Large sample", "vote": 1,
                          "detail": f"{n} people, a count both model families read."})
        else:
            why = ONE_FAMILY if not compared else "The model families did not both read it that way."
            votes.append({"name": "Large sample", "vote": 0, "detail": f"{n} people. {why}"})
    elif n is None and pop in PRIMARY:
        votes.append({"name": "Sample size not stated", "vote": -1, "detail": "The abstract gives no number of subjects."})
    return votes


def compound_votes(papers: list[dict], groups: list[dict], families: list[str]) -> list[dict]:
    """The compound-level referees, exactly as the spec lists them."""
    if not papers:
        return [{"name": "No papers found", "vote": -2,
                 "detail": "Neither PubMed nor Europe PMC has a paper naming this compound or its synonyms."}]
    votes = []

    two = len(families) >= 2
    by_id = {G.paper_id(p): p for p in papers}
    primary_groups = [g for g in groups if any(_is_original(by_id[i]) for i in g["pmids"])]
    k = len(primary_groups)
    biggest = primary_groups[0]["label"] if primary_groups else ""
    what = "original data (by PubMed's publication types: not a review, letter, editorial or comment)"
    if k >= 3:
        votes.append({"name": "Three or more independent groups", "vote": 1,
                      "detail": f"{k} separate labs published {what}."})
    elif k == 1:
        votes.append({"name": "One independent group", "vote": -1,
                      "detail": f"All the {what} comes from one lab: {biggest}."})
    elif k == 2:
        votes.append({"name": "Two independent groups", "vote": 0,
                      "detail": f"Two separate labs published {what}."})
    else:
        votes.append({"name": "No original data", "vote": -1,
                      "detail": "Every paper is typed as a review, letter, editorial or comment."})

    trials = [p for p in papers if _is_human_trial(p)]
    pilots = [p for p in papers if p["extract"]["fields"].get("population") == "human"
              and p["extract"]["fields"].get("study_type") == "uncontrolled_trial"]
    agreed_trials = [p for p in trials if _both_read(p["extract"], ("population", "study_type"))]
    if not trials:
        note = (f" {len(pilots)} uncontrolled study(ies) in people are listed but do not count." if pilots else "")
        votes.append({"name": "No human trial", "vote": -1,
                      "detail": "No paper reports a controlled trial in people." + note})
    elif not two:
        votes.append({"name": "Human trial found", "vote": 0,
                      "detail": f"{len(trials)} paper(s) report a controlled trial in people. {ONE_FAMILY}"})
    elif agreed_trials:
        votes.append({"name": "Human trial found", "vote": 1,
                      "detail": f"{len(agreed_trials)} paper(s) report a controlled trial in people, "
                                "read that way by both model families."})
    else:
        votes.append({"name": "Human trial unconfirmed", "vote": 0,
                      "detail": f"{len(trials)} paper(s) may report a controlled trial in people, "
                                "but the model families disagree on it."})

    human_n = _human_n(papers)
    agreed_n = sum(p["extract"]["fields"]["n"] for p in papers
                   if _counts_people(p) and _both_read(p["extract"], ("population", "n")))
    across = f"{human_n} people across trials and case reports"
    if two and agreed_n >= 100:
        votes.append({"name": "Over 100 people studied", "vote": 1,
                      "detail": f"{agreed_n} people across trials and case reports, "
                                "a count both model families read the same way."})
    elif human_n >= 100:
        why = ONE_FAMILY if not two else f"The model families agree on only {agreed_n} of them."
        votes.append({"name": "Over 100 people studied", "vote": 0, "detail": f"{across}. {why}"})
    else:
        votes.append({"name": "Few people studied", "vote": 0, "detail": f"{across}."})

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
    """
    Share of key fields both families read the same way, over all papers; None
    with fewer than two families. A paper a reader failed on (a timeout, the
    spending cap) is left out: a missing answer says nothing about whether the
    readers would have agreed.
    """
    agreed = compared = 0
    for p in papers:
        if any(r.get("_failed") for r in p["extract"]["by_family"].values()):
            continue
        a, c = _key_agreement(p["extract"])
        agreed, compared = agreed + a, compared + c
    return agreed / compared if compared else None


def _group_summary(groups: list[dict], total: int) -> dict:
    """How many groups, the five largest by paper count, and the largest one's share of the papers."""
    by_size = sorted(groups, key=lambda g: (-len(g["pmids"]), g["label"]))
    return {"groups": len(groups),
            "top": [{"label": g["label"], "papers": len(g["pmids"])} for g in by_size[:5]],
            "top_group_share": round(len(by_size[0]["pmids"]) / total, 3) if by_size and total else None}


def _sample(read: int, found: int) -> str:
    if read >= found:
        return f"All {found} papers found were grouped and read."
    return (f"All {found} papers found were grouped; the first {read} in PubMed's order (newest first, "
            f"then papers only Europe PMC has) were read by model.")


def build(compound: str, synonyms=(), families=None, limit=200, llm=None, on_step=None,
          search_limit=2000, fresh=False) -> dict:
    """
    {"compound", "papers", "groups", "votes", "tier", "trust", "stats"}.

    Every paper found (up to `search_limit`) is grouped, since grouping needs
    no model; only the first `limit` are read, and `papers`, `groups` and the
    tier cover those. Retracted papers are taken out and listed in
    stats.retracted.

    `fresh` searches PubMed and Europe PMC again rather than reading the
    search cache, so a rebuild finds papers published since.

    `on_step(key, label, state)` is told as each stage starts ("running") and
    ends ("done"), for the brain view. Keys: search, extract:<family>, group, tier.
    """
    step = on_step or (lambda key, label, state: None)
    synonyms = list(synonyms) or synonyms_for(compound)
    families = available_families() if families is None else list(families)
    families = sorted(families, key=lambda f: f != "claude")  # Claude's reading is shown first when present
    llm = llm or LLM()

    step("search", "Search PubMed and Europe PMC", "running")
    found = sources.search(compound, synonyms, limit=max(limit, search_limit), fresh=fresh)
    retracted = [p for p in found if _is_retracted(p)]
    every = [p for p in found if not _is_retracted(p)]
    papers = every[:limit]
    try:
        hits = sources.count(compound, synonyms, fresh=fresh) if found else 0
    except Exception:  # noqa: BLE001 - the total is a nicety; the papers in hand are what count
        hits = len(found)
    step("search", f"Found {len(every)} papers", "done")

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
    retracted = [{"id": G.paper_id(p), "title": p.get("title", "")} for p in retracted]
    return assemble(compound, synonyms, families, papers, every, retracted, hits, step)


def _name_by_every_paper(groups: list[dict], every_groups: list[dict]) -> None:
    """
    Give each group of read papers the label of the group its papers fall in
    over every paper found, so one lab has one name on the page. Joining more
    papers only ever merges groups, so a read group sits inside one of them.
    """
    label = {i: g["label"] for g in every_groups for i in g["pmids"]}
    for g in groups:
        names = Counter(label[i] for i in g["pmids"] if i in label)
        if names:
            g["label"] = names.most_common(1)[0][0]


def assemble(compound: str, synonyms: list[str], families: list[str], papers: list[dict],
             every: list[dict], retracted: list[dict], hits: int, on_step=None) -> dict:
    """
    Group, vote and tier papers that have already been read (each carries
    "extract"). `every` is every non-retracted paper found, of which `papers`
    are the first; `retracted` is [{"id", "title"}]. No model is called.
    """
    step = on_step or (lambda key, label, state: None)
    step("group", "Group papers by lab", "running")
    groups = G.group(papers)
    every_groups = G.group(every) if len(every) > len(papers) else groups
    _name_by_every_paper(groups, every_groups)
    read_groups = _group_summary(groups, len(papers))
    hit_groups = _group_summary(every_groups, len(every))
    by_id = {G.paper_id(p): p for p in papers}
    for g in groups:
        members = [by_id[i] for i in g["pmids"]]
        pops = [m["extract"]["fields"].get("population") for m in members]
        g.update(papers=len(members), human=pops.count("human"), animal=pops.count("animal"),
                 primary=sum(_is_original(m) for m in members))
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
            # How the read papers were chosen, and the lab groups over every paper
            # found as well as over the ones read.
            "found": len(every),
            "sample": _sample(len(papers), len(every)),
            "hit_groups": hit_groups,
            "read_groups": read_groups,
            "human_trials": sum(_is_human_trial(p) for p in papers),
            "retracted": retracted,
        },
    }


def retier(topic: dict, every: list[dict] | None = None) -> dict:
    """
    The saved topic with its groups, votes and tier worked out again from the
    papers and readings it already holds; no model is called. Use it after a
    referee changes. `every` is every non-retracted paper found (from the
    search cache); without it the counts over every paper found are kept as
    saved. Everything else in the topic (the safety record, "built") is kept.
    """
    derived = ("votes", "tier", "trust", "group")  # worked out again below
    papers = [{k: v for k, v in p.items() if k not in derived} for p in topic["papers"]]
    old = topic.get("stats") or {}
    if every is not None and [G.paper_id(p) for p in every[:len(papers)]] != [G.paper_id(p) for p in papers]:
        raise ValueError("The cached search does not start with the saved papers; rebuild instead.")
    fresh = assemble(topic["compound"], topic.get("synonyms") or [], topic.get("families") or [], papers,
                     every if every is not None else papers, old.get("retracted") or [],
                     old.get("pubmed_hits", len(papers)))
    if every is None:
        for k in ("found", "sample", "hit_groups"):
            if k in old:
                fresh["stats"][k] = old[k]
    return {**topic, **fresh}
