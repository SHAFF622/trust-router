"""
Grade a model on peptide sequences it has never seen.

Without --pred, the baseline itself plays the model, which checks the whole
pipeline (it should not beat itself). With --pred, a CSV of the model's
predictions is graded instead.

Run:  python -m predict --data predict/data/hemopi2.csv --seq-col sequence --y-col hemolytic
      python -m predict --data ... --seq-col ... --y-col ... --pred preds.csv
The pred file needs the same sequence column and a column named pred (and
optionally trust). Only sequences in the held-out test side are graded.
"""

from __future__ import annotations

import argparse
import csv
import json

from . import baseline, split
from .grade import grade
from .load import load_csv


def main() -> int:
    ap = argparse.ArgumentParser(prog="python -m predict", description=__doc__.strip().split("\n")[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--seq-col", required=True)
    ap.add_argument("--y-col", required=True)
    ap.add_argument("--task", choices=["binary", "regression", "auto"], default="auto")
    ap.add_argument("--pred", help="CSV with the sequence column, pred, and optionally trust")
    ap.add_argument("--threshold", type=float, default=0.4)
    args = ap.parse_args()

    seqs, y = load_csv(args.data, args.seq_col, args.y_col)
    task = args.task
    if task == "auto":
        task = "binary" if set(y) <= {0.0, 1.0} else "regression"

    train, test = split.by_identity(seqs, threshold=args.threshold)
    te_seqs = [seqs[i] for i in test]
    y_te = [y[i] for i in test]
    base = baseline.fit_predict([seqs[i] for i in train], [y[i] for i in train], te_seqs)

    pred, trust = base, None
    if args.pred:
        with open(args.pred, newline="") as f:
            table = {r[args.seq_col].strip().upper(): r for r in csv.DictReader(f)}
        keep = [i for i, s in enumerate(te_seqs) if s in table]
        if not keep:
            raise SystemExit("No test sequences found in the pred file.")
        te_seqs = [te_seqs[i] for i in keep]
        y_te = [y_te[i] for i in keep]
        base = [base[i] for i in keep]
        pred = [float(table[s]["pred"]) for s in te_seqs]
        if all(table[s].get("trust") not in (None, "") for s in te_seqs):
            trust = [float(table[s]["trust"]) for s in te_seqs]

    try:
        out = grade(y_te, pred, trust=trust, task=task, baseline_pred=base)
    except ValueError as e:
        if "AUROC" not in str(e):
            raise
        print("Cannot grade: the test side has only one class, so AUROC is undefined. "
              "Use more data or a different --threshold.")
        return 1
    out.update({"task": task, "n_train": len(train), "n_test": len(te_seqs)})
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
