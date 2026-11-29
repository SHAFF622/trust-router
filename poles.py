"""
Each check, both sides: how often is a check right when it says "trust this", and
how often when it says "doubt this"?

The idea comes from Goodfire's "Neurons as an Interpretable Basis": a neuron's
positive and negative sides often do unrelated jobs, so they are studied
separately. A referee is the same. A check can be a good warning sign and a weak
reason to trust, or the other way round. Averaging the two hides that.

It also counts which check decided each answer's tier (remove it, or flip it, and
the tier changes), using the router's own rule.

Free: it reads results_bixbench.json, the router's scored run on BixBench
(296 questions, the real answers revealed only for scoring).

Run:  python3 poles.py          prints the table, writes results_poles.json
"""

from __future__ import annotations

import json
from pathlib import Path

import explain
from router import decide

HERE = Path(__file__).resolve().parent

# Each signal shows up under a different name depending on how it voted; map them to one check.
CHECK_OF = {
    "Both stood behind an answer": "abstain", "One model backed out": "abstain", "Both backed out": "abstain",
    "The two models agree": "agree", "The two models disagree": "agree",
    "Others find this question easy": "difficulty", "Others find this question hard": "difficulty",
}
CHECK_WORDS = {"abstain": "Did not back out", "agree": "Two models agree", "difficulty": "Others find it easy",
               "llm": "AI referee"}


def analyse(rows: list[dict]) -> dict:
    base = sum(r["was_correct"] for r in rows) / len(rows)
    poles: dict[str, dict[int, list[bool]]] = {}
    decided: dict[str, list[bool]] = {}
    for r in rows:
        votes = [{**s, "check": CHECK_OF.get(s["name"], "llm")} for s in r["signals"]]
        for v in votes:
            poles.setdefault(v["check"], {}).setdefault(v["vote"], []).append(r["was_correct"])
        rule = lambda vs: decide(vs)[0]  # noqa: E731 - the router's own tier rule
        for v, cf in zip(votes, explain.counterfactuals(votes, rule, key="vote")):
            if cf["decisive"]:
                decided.setdefault(v["check"], []).append(r["was_correct"])

    def side(xs):
        return {"n": len(xs), "accuracy": round(sum(xs) / len(xs), 3) if xs else None,
                "vs_average": round(sum(xs) / len(xs) - base, 3) if xs else None}

    checks = {}
    for c, by in poles.items():
        checks[c] = {"name": CHECK_WORDS.get(c, c), "trust_side": side(by.get(1, [])),
                     "doubt_side": side(by.get(-1, [])), "no_opinion": side(by.get(0, [])),
                     "decided_tier": len(decided.get(c, []))}
    return {"benchmark": "BixBench, 296 questions", "average_accuracy": round(base, 3), "checks": checks,
            "how_to_read": "accuracy is the share of answers that were right when the check voted that way; "
                           "vs_average is that minus the overall accuracy. A useful trust side is well above "
                           "average; a useful doubt side is well below it."}


def main() -> int:
    data = json.loads((HERE / "results_bixbench.json").read_text())
    out = analyse(data["rows"])
    (HERE / "results_poles.json").write_text(json.dumps(out, indent=2))
    print(f"Average accuracy: {out['average_accuracy']:.1%} of {len(data['rows'])} answers\n")
    print(f"{'Check':22s} {'says TRUST':>18s} {'says DOUBT':>18s} {'decided the tier':>17s}")
    for c in out["checks"].values():
        t, d = c["trust_side"], c["doubt_side"]
        fmt = lambda s: f"{s['accuracy']:.0%} right (n={s['n']})" if s["n"] else "never"  # noqa: E731
        print(f"{c['name']:22s} {fmt(t):>18s} {fmt(d):>18s} {c['decided_tier']:>11d} times")
    print("\nWrote results_poles.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
