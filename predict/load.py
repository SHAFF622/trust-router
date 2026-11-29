"""Read a sequence column and a measurement column from a CSV."""

from __future__ import annotations

import csv


def load_csv(path: str, seq_col: str, y_col: str) -> tuple[list[str], list[float]]:
    """Rows with a blank or non-numeric measurement are skipped. The file is only
    parsed, never executed."""
    seqs: list[str] = []
    ys: list[float] = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            try:
                y = float(row[y_col])
            except (TypeError, ValueError):
                continue
            seqs.append(row[seq_col].strip().upper())
            ys.append(y)
    return seqs, ys
