"""
Score the evidence graph against the hand-read gold set. The only code that
opens a gold file; nothing in the graph ever sees it.

Two questions:
  1. How often is each extracted field right, for each model family?
  2. The router's claim: are fields both families agreed on more often right
     than fields they disagreed on? If not, agreement is not worth a vote.
And one about grouping: does each computed lab group hold papers from one
hand-labelled lab (purity), and how many groups versus real labs?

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


def score(graph_json: dict, gold) -> dict:
    """
    {"per_field": {f: acc}, "agreed_acc", "disagreed_acc", "group_purity", ...}.
    Accuracies are None when there is nothing to score (for example agreed_acc
    when only one model family read the papers).
    """
    rows = gold["papers"] if isinstance(gold, dict) else gold
    papers = {paper_id(p): p for p in graph_json.get("papers", [])}
    found = [(g, papers[g["pmid"]]) for g in rows if g["pmid"] in papers]

    per_field: dict[str, list[bool]] = {f: [] for f in SCORED}
    per_family: dict[str, dict[str, list[bool]]] = {}
    agreed, disagreed = [], []
    for g, p in found:
        ex = p["extract"]
        for f in SCORED:
            ok = correct(f, ex["fields"], g.get(f), g)
            per_field[f].append(ok)
            a = ex["agree"].get(f)
            if a is True:
                agreed.append(ok)
            elif a is False:
                disagreed.append(ok)
            for fam, reading in ex.get("by_family", {}).items():
                per_family.setdefault(fam, {k: [] for k in SCORED})[f].append(correct(f, reading, g.get(f), g))

    # Grouping: of the gold papers in each computed group, how many share its most common gold lab.
    lab = {g["pmid"]: g["lab"] for g, _ in found}
    in_groups = [[i for i in grp["pmids"] if i in lab] for grp in graph_json.get("groups", [])]
    in_groups = [m for m in in_groups if m]
    majority = sum(Counter(lab[i] for i in m).most_common(1)[0][1] for m in in_groups)

    every = [ok for hits in per_field.values() for ok in hits]
    # What a reader that answers null to everything would score. Many gold
    # fields are null (reviews have no dose), so accuracy must beat this.
    blank = {f: None for f in X.FIELDS}
    null_hits = [correct(f, blank, g.get(f), g) for g, _ in found for f in SCORED]
    return {
        "per_field": {f: _acc(h) for f, h in per_field.items()},
        "agreed_acc": _acc(agreed),
        "disagreed_acc": _acc(disagreed),
        "group_purity": round(majority / len(lab), 3) if lab else None,
        # Beyond the four the spec names, for reading the result honestly.
        "overall_acc": _acc(every),
        "null_baseline_acc": _acc(null_hits),
        "per_family": {fam: {f: _acc(h) for f, h in d.items()} for fam, d in per_family.items()},
        "n_agreed": len(agreed),
        "n_disagreed": len(disagreed),
        "gold_papers": len(rows),
        "gold_papers_in_graph": len(found),
        "gold_labs": len(set(lab.values())),
        "computed_groups": len(in_groups),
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
