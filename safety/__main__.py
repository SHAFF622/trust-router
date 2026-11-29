"""
Print the safety record for a compound. Live calls (cached on disk).

  python -m safety BPC-157
  python -m safety "BPC-157" --synonym "BPC 157" --synonym bepecin
  python -m safety --refresh-lists      # re-download FDA's bulk drug substance tables
"""

from __future__ import annotations

import argparse
import json

from . import lists
from .report import record

BPC157_SYNONYMS = ["BPC 157", "PL 14736", "bepecin", "body protection compound 157"]


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m safety", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("compound", nargs="?", default="BPC-157")
    ap.add_argument("--synonym", action="append", default=None,
                    help="another name for it (repeat). BPC-157 gets its usual names by default")
    ap.add_argument("--refresh-lists", action="store_true", help="re-download FDA's bulk drug substance tables")
    ap.add_argument("--json", action="store_true", help="print the whole record as JSON")
    args = ap.parse_args()

    if args.refresh_lists:
        rows = lists.refresh()
        print(f"saved {len(rows)} rows to {lists.CSV_PATH}")
        return

    synonyms = args.synonym
    if synonyms is None:
        synonyms = BPC157_SYNONYMS if args.compound.lower() == "bpc-157" else []
    result = record(args.compound, synonyms)
    if args.json:
        print(json.dumps(result, indent=2))
        return
    print(f"Safety record for {args.compound}")
    for line in result["summary"]["reported"]:
        print(f"  found      {line}")
    for line in result["summary"]["flagged"]:
        print(f"  flagged    {line}")
    for line in result["summary"]["not_found"]:
        print(f"  not found  {line}")
    for p in result["case_reports"]:
        print(f'  case report  PMID {p["pmid"]} ({p["year"]}) {p["title"]}')


if __name__ == "__main__":
    main()
