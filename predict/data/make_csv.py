"""
Turn the downloaded HemoPI-2 FASTA files into one CSV (sequence, hemolytic).
Only parses text. Duplicate sequences are dropped, and a sequence labelled both
ways is dropped entirely.

Run:  python predict/data/make_csv.py predict/data/hemopi2set predict/data/hemopi2.csv
"""

import csv
import sys
from pathlib import Path


def read_fa(path: Path) -> list[str]:
    return [l.strip().upper() for l in path.read_text().splitlines()
            if l.strip() and not l.startswith(">")]


def main(src: str, out: str) -> None:
    labels: dict[str, set] = {}
    for part in ("main", "validation"):
        for name, y in (("pos", 1), ("neg", 0)):
            for s in read_fa(Path(src) / f"{part}_{name}.fa"):
                labels.setdefault(s, set()).add(y)
    rows = [(s, next(iter(v))) for s, v in sorted(labels.items()) if len(v) == 1]
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sequence", "hemolytic"])
        w.writerows(rows)
    print(f"{len(rows)} sequences ({len(labels) - len(rows)} dropped as conflicting)")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
