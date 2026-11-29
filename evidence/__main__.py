"""
Build a compound's evidence graph and save it.

    python -m evidence "BPC-157" --limit 60 --out data/topics/bpc-157.json
    python -m evidence "BPC-157" --families local     # skip Claude even if a key is set
    python -m evidence --retier data/topics/bpc-157.json   # re-tier the saved readings, no model calls
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from evidence import cache, graph, sources
from evidence.llm import LLM, LOCAL_MODEL, LOCAL_URL, available_families


def main() -> int:
    ap = argparse.ArgumentParser(prog="python -m evidence")
    ap.add_argument("compound", nargs="?")
    ap.add_argument("--limit", type=int, default=200,
                    help="read at most this many papers (every paper found is still grouped)")
    ap.add_argument("--out", help="where to save the JSON (default data/topics/<slug>.json)")
    ap.add_argument("--families", help="comma-separated: claude,openai,local, or none to search and group "
                         "without reading (default: whatever is available)")
    ap.add_argument("--cap", type=float, default=2.0,
                    help="spending cap in dollars for the paid families (Claude, OpenAI)")
    ap.add_argument("--retier", metavar="PATH", help="work out the groups, votes and tier of a saved graph "
                    "again from its saved readings, without calling a model, and save it in place")
    args = ap.parse_args()
    if args.retier:
        return retier(Path(args.retier))
    if not args.compound:
        ap.error("name a compound, or pass --retier PATH")

    if args.families is None:
        families = available_families()
    else:
        families = [f for f in args.families.split(",") if f and f != "none"]
    if not families:
        print("No model family available: start the local model or set ANTHROPIC_API_KEY or OPENAI_API_KEY. "
              "Papers will be searched and grouped but not read.", file=sys.stderr)
    out = Path(args.out or f"data/topics/{graph.slug(args.compound)}.json")
    llm = LLM(cap=args.cap)
    t0 = time.time()

    def on_step(key, label, state):
        print(f"  [{time.time() - t0:6.0f}s] {key:16s} {state:8s} {label}", flush=True)

    g = graph.build(args.compound, families=families, limit=args.limit, llm=llm, on_step=on_step)
    g["built"] = {"seconds": round(time.time() - t0, 1), "model_calls": llm.calls,
                  "models": {f: (f"{LOCAL_MODEL} at {LOCAL_URL}" if f == "local" else llm.model(f))
                             for f in families},
                  "spend": round(llm.spend, 4), "at": time.strftime("%Y-%m-%d %H:%M")}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(g, indent=1, ensure_ascii=False))

    report(g)
    print(f"Wrote {out}")
    return 0


def _offline(url, params):
    raise RuntimeError("not in the cache")


def every_paper_from_cache(g: dict) -> list[dict] | None:
    """Every non-retracted paper the saved build found, read back from the search cache; None if not cached."""
    real = cache.TRANSPORT
    cache.TRANSPORT = _offline  # the cache or nothing: a re-tier never goes out to the network
    try:
        found = sources.search(g["compound"], g.get("synonyms") or [], limit=2000)
    except Exception:  # noqa: BLE001 - any miss means the counts over every paper are kept as saved
        return None
    finally:
        cache.TRANSPORT = real
    return [p for p in found if not graph._is_retracted(p)]


def retier(path: Path) -> int:
    old = json.loads(path.read_text(encoding="utf-8"))
    every = every_paper_from_cache(old)
    if every is None:
        print("The search is not in the cache; the counts over every paper found are kept as saved.",
              file=sys.stderr)
    g = graph.retier(old, every)
    g.setdefault("built", {})["retiered"] = time.strftime("%Y-%m-%d %H:%M")
    path.write_text(json.dumps(g, indent=1, ensure_ascii=False))
    print(f"Was: {old['tier']} (trust {old['trust']}), "
          + ", ".join(f"{v['vote']:+d} {v['name']}" for v in old["votes"]))
    report(g)
    print(f"Wrote {path}")
    return 0


def report(g: dict) -> None:
    s = g["stats"]
    print(f"\n{g['compound']}: {s['papers']} papers read of {s['found']} found ({s['pubmed_hits']} in PubMed alone)")
    print(f"  {s['sample']}")
    for name, key in (("all papers found", "hit_groups"), ("papers read", "read_groups")):
        sg = s[key]
        top = "; ".join(f"{t['label']} ({t['papers']})" for t in sg["top"][:3])
        print(f"  groups over {name}: {sg['groups']}, largest holds {sg['top_group_share']}: {top}")
    if s["retracted"]:
        print(f"  left out as retracted: {', '.join(r['id'] for r in s['retracted'])}")
    print(f"  {s['papers']} papers read: "
          f"{s['groups']} independent group(s) with original data, "
          f"largest group holds {s['top_group_share']} of the original-data papers")
    print(f"  human papers {s['human_papers']}, animal papers {s['animal_papers']}, "
          f"controlled human trials {s['human_trials']}, people studied {s['human_n']}, "
          f"reader agreement {s['agreement']}")
    for grp in g["groups"][:8]:
        print(f"  group {grp['id']:3d}  {grp['papers']:3d} papers  ({grp['human']} human, "
              f"{grp['animal']} animal)  {grp['label']}")
    print(f"Tier: {g['tier']} (trust {g['trust']})")
    for v in g["votes"]:
        print(f"  {v['vote']:+d}  {v['name']}: {v['detail']}")


if __name__ == "__main__":
    raise SystemExit(main())
