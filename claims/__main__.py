"""
Trace one claim to its source paper.

    python -m claims "BPC-157 heals tendons in humans"
    python -m claims "BPC-157 accelerates tendon healing in rats" --depth 2
"""

from __future__ import annotations

import argparse
import json
import sys

from claims.trace import trace
from evidence.llm import LLM, available_families


def main() -> int:
    ap = argparse.ArgumentParser(prog="python -m claims")
    ap.add_argument("claim")
    ap.add_argument("--depth", type=int, default=2, help="how many reviews deep to follow")
    ap.add_argument("--json", action="store_true", help="print the full result as JSON")
    args = ap.parse_args()

    families = available_families()
    if not families:
        print("No model family available: start the local model or set ANTHROPIC_API_KEY.", file=sys.stderr)
        return 1
    family = "claude" if "claude" in families else "local"
    out = trace(args.claim, LLM(), max_depth=args.depth, family=family)

    if args.json:
        print(json.dumps(out, indent=2, ensure_ascii=False))
        return 0
    p = out["primary"]
    print(f"Claim:   {out['claim']}")
    print(f"Verdict: {out['verdict']}  (population match: {out['population_match']}; "
          f"quote: {out['quote_system']}; abstract: {out['abstract_system']})")
    if p:
        print(f"Primary: PMID {p['pmid']}  {p['title']} ({p['journal']}, {p['year']})")
        print(f"Quote:   {out['quote'] or '(none)'}")
        print(f"Chain:   {' -> '.join(out['chain'])}")
    elif out["closest"]:
        c, cp = out["closest"], out["closest"]["paper"]
        print(f"Closest paper (does NOT support the claim): PMID {cp['pmid']}  {cp['title']} ({cp['journal']}, {cp['year']})")
        print(f"Quote:   {c['quote'] or '(none)'}")
        print(f"Chain:   {' -> '.join(out['chain'])}")
    else:
        print("Primary: none found" + ("  (only reviews were found)" if out["is_review_only"] else ""))
    print(f"Why:     {out['reason']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
