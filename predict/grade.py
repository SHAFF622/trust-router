"""
Grade a model's predictions on sequences it has never seen.

Questions answered:
  - How well does it rank them (AUROC for yes/no, Spearman for numbers)?
  - Is that better than the simple baseline?
  - If the model gave a trust score per item, is the most-trusted fifth really
    better than the rest, or could a random fifth have done as well?

Lift on the top tier:
  yes/no      accuracy of the top tier (prediction at or above `threshold`, default 0.5, means yes),
              divided by accuracy on everything
  numbers     mean absolute error on everything, divided by mean absolute
              error on the top tier (flipped so that above 1 is still good)
shuffle_p is (hits + 1) / (2,000 + 1), where hits counts random same-size groups
that lift at least that much, so it is never exactly 0. Seed 0.
"""

from __future__ import annotations

import math

import numpy as np

TOP_FRAC = 0.2
SHUFFLES = 2000
SEED = 0
CHANCE = {"binary": 0.5, "regression": 0.0}


def _ranks(x: np.ndarray) -> np.ndarray:
    """1-based ranks, ties get the average rank."""
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x))
    sx = x[order]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and sx[j + 1] == sx[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def auroc(y_true, y_pred) -> float:
    y = np.asarray(y_true, dtype=float) > 0.5
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("AUROC needs both classes in y_true")
    r = _ranks(np.asarray(y_pred, dtype=float))
    return float((r[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def spearman(y_true, y_pred) -> float:
    a, b = _ranks(np.asarray(y_true, dtype=float)), _ranks(np.asarray(y_pred, dtype=float))
    if a.std() == 0 or b.std() == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def _metric(y_true, y_pred, task: str) -> float:
    return auroc(y_true, y_pred) if task == "binary" else spearman(y_true, y_pred)


def _lift(y_true, y_pred, trust, task: str, threshold: float = 0.5):
    """(top_tier_lift, shuffle_p), or (None, None) when it is not defined."""
    y, p, t = (np.asarray(v, dtype=float) for v in (y_true, y_pred, trust))
    n = len(y)
    k = max(1, math.ceil(TOP_FRAC * n))
    top = np.argsort(-t, kind="mergesort")[:k]

    if task == "binary":
        right = ((p >= threshold) == (y > 0.5)).astype(float)

        def lift(idx):
            return right[idx].mean() / right.mean() if right.mean() else None
    else:
        err = np.abs(y - p)

        def lift(idx):
            return err.mean() / err[idx].mean() if err[idx].mean() else None

    observed = lift(top)
    if observed is None:
        return None, None
    rng = np.random.default_rng(SEED)
    draws = [lift(rng.choice(n, size=k, replace=False)) for _ in range(SHUFFLES)]
    hits = sum(1 for d in draws if d is not None and d >= observed - 1e-12)
    return float(observed), (hits + 1) / (SHUFFLES + 1)


def grade(y_true, y_pred, trust=None, task: str = "binary", baseline_pred=None,
          threshold: float = 0.5) -> dict:
    """Score predictions against measurements.

    baseline_pred are the baseline model's predictions on the same items. Without
    them the baseline is plain chance (AUROC 0.5, Spearman 0), the weakest bar;
    baseline_metric shows which one was used, and baseline says which ("model" or
    "chance"). threshold is the cut-off at or above which a binary prediction counts
    as yes in the top-tier lift (default 0.5)."""
    if task not in CHANCE:
        raise ValueError("task must be 'binary' or 'regression'")
    if not (len(y_true) == len(y_pred) and len(y_true) > 0):
        raise ValueError("y_true and y_pred must be the same non-zero length")

    metric = _metric(y_true, y_pred, task)
    base = CHANCE[task] if baseline_pred is None else _metric(y_true, baseline_pred, task)

    lift = p = None
    if trust is not None:
        if len(trust) != len(y_true):
            raise ValueError("trust must be the same length as y_true")
        lift, p = _lift(y_true, y_pred, trust, task, threshold)

    return {
        "metric": metric,
        "baseline_metric": base,
        "baseline": "chance" if baseline_pred is None else "model",
        "beats_baseline": bool(metric > base),
        "top_tier_lift": lift,
        "shuffle_p": p,
    }
