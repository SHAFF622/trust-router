"""
Score the evidence graph against the hand-read gold set. The only code that
opens a gold file; nothing in the graph ever sees it.

Two questions:
  1. How often is each extracted field right, for each model family?
  2. The router's claim: are fields both families agreed on more often right
     than fields they disagreed on? If not, agreement is not worth a vote.
And one about grouping: does each computed lab group hold papers from one
hand-labelled lab (purity), does each real lab land in one computed group
(inverse purity), the pairwise F1 that weighs both, and how many groups
versus real labs?

Papers the metadata settles (reviews, letters, no abstract) are never read by
a model and score near perfect, so the scores are also given for the
model-read papers alone.

    python -m evidence.gold.score_extract data/topics/bpc-157.json
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from evidence import extract as X
from evidence.groups import paper_id

HERE = Path(__file__).resolve().parent
GOLD = HERE / "bpc157_gold.json"
OUT = HERE.parent.parent / "results_evidence.json"
SCORED = ["population", "species", "n", "dose", "dose_unit", "route"]


def _accepted(v) -> list:
    return v if isinstance(v, list) else [v]


def correct(field: str, got: dict, gold_value, gold_row: dict) -> bool:
    """Is one extracted field right? `got` is a whole reading, since dose needs its unit."""
    for want in _accepted(gold_value):
        if field in ("dose", "dose_unit"):
            g = {"dose": gold_row.get("dose"), "dose_unit": gold_row.get("dose_unit"), field: want}
            if X.agrees(field, got, g):
                return True
        elif field == "n":
            if got.get("n") == want:
                return True
        elif X.agrees(field, got, {field: want}):
            return True
    return False


def _acc(hits: list[bool]) -> float | None:
    return round(sum(hits) / len(hits), 3) if hits else None


def _field_scores(found: list[tuple[dict, dict]]) -> dict:
    """Per-field and overall accuracy over (gold row, graph paper) pairs, with the all-null baseline."""
    per_field: dict[str, list[bool]] = {f: [] for f in SCORED}
    for g, p in found:
        for f in SCORED:
            per_field[f].append(correct(f, p["extract"]["fields"], g.get(f), g))
    # What a reader that answers null to everything would score. Many gold
    # fields are null (reviews have no dose), so accuracy must beat this.
    blank = {f: None for f in X.FIELDS}
    return {"papers": len(found),
            "per_field": {f: _acc(h) for f, h in per_field.items()},
            "overall_acc": _acc([ok for hits in per_field.values() for ok in hits]),
            "null_baseline_acc": _acc([correct(f, blank, g.get(f), g) for g, _ in found for f in SCORED])}


def _grouping(lab: dict[str, str], groups: list[dict]) -> dict:
    """Purity, inverse purity and pairwise F1 of the computed groups against the hand-labelled labs."""
    in_groups = [m for m in ([i for i in grp["pmids"] if i in lab] for grp in groups) if m]
    group_of = {i: k for k, m in enumerate(in_groups) for i in m}
    total = len(group_of)
    # Purity: of the gold papers in each computed group, how many share its most common gold lab.
    majority = sum(Counter(lab[i] for i in m).most_common(1)[0][1] for m in in_groups)
    # Inverse purity: of each gold lab's papers, how many sit in its most common computed group.
    by_lab: dict[str, list[str]] = {}
    for i in group_of:
        by_lab.setdefault(lab[i], []).append(i)
    whole = sum(Counter(group_of[i] for i in m).most_common(1)[0][1] for m in by_lab.values())
    # Pairwise: a pair is right when same lab and same group.
    ids = sorted(group_of)
    tp = fp = fn = 0
    for a in range(len(ids)):
        for b in range(a + 1, len(ids)):
            same_group, same_lab = group_of[ids[a]] == group_of[ids[b]], lab[ids[a]] == lab[ids[b]]
            tp += same_group and same_lab
            fp += same_group and not same_lab
            fn += same_lab and not same_group
    return {"group_purity": round(majority / total, 3) if total else None,
            "group_inverse_purity": round(whole / total, 3) if total else None,
            "group_pairwise_f1": round(2 * tp / (2 * tp + fp + fn), 3) if tp + fp + fn else None,
            "gold_labs": len(by_lab),
            "computed_groups": len(in_groups)}


def score(graph_json: dict, gold) -> dict:
    """
    {"per_field": {f: acc}, "agreed_acc", "disagreed_acc", "group_purity", ...}.
    Accuracies are None when there is nothing to score (for example agreed_acc
    when only one model family read the papers).
    """
    rows = gold["papers"] if isinstance(gold, dict) else gold
    papers = {paper_id(p): p for p in graph_json.get("papers", [])}
    found = [(g, papers[g["pmid"]]) for g in rows if g["pmid"] in papers]

    per_family: dict[str, dict[str, list[bool]]] = {}
    agreed, disagreed = [], []
    for g, p in found:
        ex = p["extract"]
        for f in SCORED:
            ok = correct(f, ex["fields"], g.get(f), g)
            a = ex["agree"].get(f)
            if a is True:
                agreed.append(ok)
            elif a is False:
                disagreed.append(ok)
            for fam, reading in ex.get("by_family", {}).items():
                per_family.setdefault(fam, {k: [] for k in SCORED})[f].append(correct(f, reading, g.get(f), g))

    every = _field_scores(found)
    grouping = _grouping({g["pmid"]: g["lab"] for g, _ in found}, graph_json.get("groups", []))
    return {
        "per_field": every["per_field"],
        "agreed_acc": _acc(agreed),
        "disagreed_acc": _acc(disagreed),
        "group_purity": grouping["group_purity"],
        # Beyond the four the spec names, for reading the result honestly.
        "overall_acc": every["overall_acc"],
        "null_baseline_acc": every["null_baseline_acc"],
        "model_read": _field_scores([(g, p) for g, p in found if X.from_metadata(p) is None]),
        "group_inverse_purity": grouping["group_inverse_purity"],
        "group_pairwise_f1": grouping["group_pairwise_f1"],
        "per_family": {fam: {f: _acc(h) for f, h in d.items()} for fam, d in per_family.items()},
        "n_agreed": len(agreed),
        "n_disagreed": len(disagreed),
        "gold_papers": len(rows),
        "gold_papers_in_graph": len(found),
        "gold_labs": grouping["gold_labs"],
        "computed_groups": grouping["computed_groups"],
    }


def main() -> int:
    ap = argparse.ArgumentParser(prog="python -m evidence.gold.score_extract")
    ap.add_argument("graph", help="a saved evidence graph, e.g. data/topics/bpc-157.json")
    ap.add_argument("--gold", default=str(GOLD))
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    graph_json = json.loads(Path(args.graph).read_text())
    gold = json.loads(Path(args.gold).read_text())
    result = score(graph_json, gold)
    result.update(graph=args.graph, gold=Path(args.gold).name, families=graph_json.get("families"),
                  gold_verified_by=gold.get("verified_by") if isinstance(gold, dict) else None)
    Path(args.out).write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
