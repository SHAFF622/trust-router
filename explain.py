"""
Making the swarm explain itself.

Two ideas, borrowed from two papers:

1. Which check decided it (Goodfire, "Neurons as an Interpretable Basis": to learn
   what a unit does, remove it and see what changes). For every finding, the tier
   is worked out again with each check removed, and with each check saying the
   opposite. A check is "decisive" when either change moves the tier. So instead of
   "3 checks voted, verdict: Check first", the page can say "the critic decided
   this; without it, Act on it".

2. Swarm telemetry (s³, "Simple Scaling of Swarms via Cooperative Multi-agent RL":
   judge a team by how it works together, not only by its answers). Per run: model
   calls by role, paper searches made and skipped, findings that repeat a sibling's,
   and the cost of each finding kept.

Nothing here calls a model. It is plain code over what the run already recorded.
"""

from __future__ import annotations

import re
import threading
from typing import Callable

TIER_WORDS = {"ACT_ON": "Act on it", "CHECK": "Check first", "SET_ASIDE": "Set aside"}


def swarm_tier(votes: list[dict], key: str = "v") -> str:
    """The rule the live app and the agent loop both use. Kept here so it exists once."""
    score = sum(v[key] for v in votes)
    doubts = sum(1 for v in votes if v[key] < 0)
    return "ACT_ON" if doubts == 0 and score >= 2 else "SET_ASIDE" if doubts >= 2 else "CHECK"


def counterfactuals(votes: list[dict], rule: Callable[[list[dict]], str] = swarm_tier,
                    key: str = "v") -> list[dict]:
    """
    For each check: the tier without it, and the tier if it had voted the opposite way.
    A check with no opinion (vote 0) cannot be flipped, so only its removal is tested.
    """
    base = rule(votes)
    out = []
    for i, v in enumerate(votes):
        without = rule(votes[:i] + votes[i + 1:])
        opposite = rule(votes[:i] + [{**v, key: -v[key]}] + votes[i + 1:]) if v[key] else base
        # Decisive means removing the check moves the tier (the ablation test). Flipping it is a
        # weaker question: with three checks almost any flip moves the tier, so it would name every check.
        out.append({"without": without, "if_opposite": opposite, "decisive": without != base,
                    "sensitive": opposite != base})
    return out


def decided_by(votes: list[dict], rule: Callable[[list[dict]], str] = swarm_tier,
               key: str = "v", name: str = "n") -> str:
    """One plain sentence: which checks decided the tier, and what would have happened otherwise."""
    base = rule(votes)
    cfs = counterfactuals(votes, rule, key)
    said = lambda v: "\u201c" + v[name][:1].lower() + v[name][1:] + "\u201d"  # noqa: E731 - "the critic rejects it"
    decided = [f"{said(v)} (without it: {TIER_WORDS[cf['without']]})" for v, cf in zip(votes, cfs) if cf["decisive"]]
    flips = [f"{said(v)} had gone the other way ({TIER_WORDS[cf['if_opposite']]})"
             for v, cf in zip(votes, cfs) if cf["sensitive"] and not cf["decisive"]]
    text = ("Decided by " + " and ".join(decided) + "." if decided else
            f"No single check decided this: removing any one of them leaves it at {TIER_WORDS[base]}.")
    if flips:
        text += " It would also change if " + " or if ".join(flips) + "."
    return text


# ---------------------------------------------------------------------------
# Telemetry
# ---------------------------------------------------------------------------

_WORD = re.compile(r"[a-z0-9]{3,}")
_COMMON = set("the and for with that this from are was were has have than more less higher lower into its "
              "their which when also between among predicts predict associated".split())


def _words(text: str) -> set[str]:
    return {w for w in _WORD.findall(text.lower()) if w not in _COMMON}


def similar(a: str, b: str, at: float = 0.6) -> bool:
    """Two sentences share most of their content words (Jaccard overlap)."""
    x, y = _words(a), _words(b)
    return bool(x and y) and len(x & y) / len(x | y) >= at


def repeats(texts: list[str], at: float = 0.6) -> list[tuple[int, int]]:
    """Pairs of items that say nearly the same thing: repeated work."""
    return [(i, j) for i in range(len(texts)) for j in range(i + 1, len(texts)) if similar(texts[i], texts[j], at)]


class Telemetry:
    """Counts what the swarm does while it runs. Safe to share between threads."""

    def __init__(self):
        self.lock = threading.Lock()
        self.calls: dict[str, int] = {}
        self.searches: list[str] = []
        self.skipped_searches = 0

    def wrap(self, ask, role: str):
        """The same ask() function, counted under `role`."""
        def counted(model, prompt, max_tokens=700):
            with self.lock:
                self.calls[role] = self.calls.get(role, 0) + 1
            return ask(model, prompt, max_tokens)
        return counted

    def searched(self, query: str) -> None:
        with self.lock:
            self.searches.append(query)

    def skipped(self) -> None:
        with self.lock:
            self.skipped_searches += 1

    def report(self, findings: list[str], kept: int, spend: float, tiers: list[str],
               decisive: list[list[str]]) -> dict:
        """
        The numbers for one run. `decisive` holds, for each finding, the names of the checks
        that decided its tier, so the run shows which checks are doing the deciding.
        """
        dup = repeats(findings)
        decided: dict[str, int] = {}
        for names in decisive:
            for n in names:
                decided[n] = decided.get(n, 0) + 1
        return {
            "calls_by_role": dict(sorted(self.calls.items())),
            "searches_made": len(self.searches),
            "searches_skipped": self.skipped_searches,
            "repeated_searches": len(repeats(self.searches, 0.7)),
            "findings": len(findings),
            "repeated_findings": len(dup),
            "repeated_pairs": [[findings[i][:90], findings[j][:90]] for i, j in dup[:5]],
            "kept": kept,
            "spend": round(spend, 4),
            "cost_per_kept_finding": round(spend / kept, 4) if kept else None,
            "tiers": {t: tiers.count(t) for t in TIER_WORDS},
            "decided_by": dict(sorted(decided.items(), key=lambda kv: -kv[1])),
        }
