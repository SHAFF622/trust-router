"""
The simple model to beat: amino-acid composition plus length, fed to ridge
regression (closed form, numpy only).

For a yes/no property it is fit on 0/1 labels and the output is read as a
score, higher meaning more likely yes. That is enough for ranking and for the
0.5 cut the grader uses.
"""

from __future__ import annotations

import numpy as np

AMINO = "ACDEFGHIKLMNPQRSTVWY"
RIDGE = 1.0


def features(seqs: list[str]) -> np.ndarray:
    """One row per sequence: 20 composition fractions, then length."""
    X = np.zeros((len(seqs), len(AMINO) + 1))
    for r, s in enumerate(seqs):
        s = s.strip().upper()
        n = max(len(s), 1)
        for ch in s:
            i = AMINO.find(ch)
            if i >= 0:
                X[r, i] += 1.0 / n
        X[r, -1] = len(s)
    return X


def fit_predict(train_seqs: list[str], train_y: list[float],
                test_seqs: list[str]) -> list[float]:
    Xtr, Xte = features(train_seqs), features(test_seqs)
    y = np.asarray(train_y, dtype=float)

    mu = Xtr.mean(axis=0)
    sd = Xtr.std(axis=0)
    sd[sd == 0] = 1.0                       # a column that never varies adds nothing
    Z = (Xtr - mu) / sd
    ybar = y.mean()

    # Ridge, closed form: w = (Z'Z + aI)^-1 Z'(y - ybar). Intercept left alone.
    w = np.linalg.solve(Z.T @ Z + RIDGE * np.eye(Z.shape[1]), Z.T @ (y - ybar))
    return list(((Xte - mu) / sd) @ w + ybar)
