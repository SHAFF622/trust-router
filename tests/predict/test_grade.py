"""
The prediction-check grader, offline, on made-up sequences.

What must hold:
  - No test sequence shares a family with a training sequence.
  - Perfect predictions score AUROC 1.0 and beat the baseline.
  - A random trust score earns no credit (shuffle_p well above 0.05).
  - A trust score that really picks the right answers does earn it.

Run:  .venv/bin/python -m pytest -q tests/predict
"""

import random

import numpy as np

from predict import baseline, split
from predict.grade import auroc, grade, spearman

AMINO = "ACDEFGHIKLMNPQRSTVWY"


def make_families(n_fam=40, per=5, length=14, seed=1):
    """Families of near-copies: each member is the founder with one letter changed."""
    rng = random.Random(seed)
    seqs = []
    for _ in range(n_fam):
        founder = [rng.choice(AMINO) for _ in range(length)]
        for _ in range(per):
            s = founder[:]
            s[rng.randrange(length)] = rng.choice(AMINO)
            seqs.append("".join(s))
    return seqs


def test_no_test_sequence_shares_a_family_with_train():
    seqs = make_families()
    train, test = split.by_identity(seqs)
    assert train and test and not set(train) & set(test)
    family_of = {i: n for n, g in enumerate(split.clusters(seqs)) for i in g}
    assert {family_of[i] for i in test}.isdisjoint({family_of[i] for i in train})


def test_split_is_repeatable():
    seqs = make_families()
    assert split.by_identity(seqs, seed=3) == split.by_identity(seqs, seed=3)


def test_perfect_predictions_win():
    y = [0, 1] * 50
    out = grade(y, y)
    assert out["metric"] == 1.0 and out["beats_baseline"]
    assert out["top_tier_lift"] is None and out["shuffle_p"] is None


def test_regression_perfect_is_spearman_one():
    y = list(np.linspace(0, 10, 60))
    assert grade(y, y, task="regression")["metric"] == 1.0


def test_metrics_against_known_values():
    assert auroc([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]) == 0.75
    assert abs(spearman([1, 2, 3, 4], [1, 3, 2, 4]) - 0.8) < 1e-12


def test_random_trust_earns_nothing():
    rng = np.random.default_rng(5)
    y = rng.integers(0, 2, 300)
    pred = np.clip(y * 0.6 + rng.normal(0.2, 0.3, 300), 0, 1)   # a decent model
    out = grade(y, pred, trust=rng.random(300))
    assert out["shuffle_p"] > 0.05


def test_good_trust_earns_credit():
    rng = np.random.default_rng(6)
    y = rng.integers(0, 2, 300)
    pred = np.where(rng.random(300) < 0.7, y, 1 - y).astype(float)  # right 70% of the time
    trust = (pred == y) + rng.random(300) * 0.1                      # trusts the right ones
    out = grade(y, pred, trust=trust)
    assert out["top_tier_lift"] > 1.2 and out["shuffle_p"] < 0.05


def test_regression_lift_flips_error():
    rng = np.random.default_rng(7)
    y = rng.random(200)
    err = rng.random(200)
    out = grade(y, y + err, trust=-err, task="regression")      # trusts the small errors
    assert out["top_tier_lift"] > 1 and out["shuffle_p"] < 0.05


def test_baseline_learns_composition():
    rng = random.Random(2)
    def seq(rich):
        return "".join(rng.choice("KKKR" if rich else AMINO) for _ in range(12))
    tr = [seq(i % 2 == 0) for i in range(200)]
    te = [seq(i % 2 == 0) for i in range(60)]
    pred = baseline.fit_predict(tr, [1 - i % 2 for i in range(200)], te)
    assert grade([1 - i % 2 for i in range(60)], pred)["metric"] > 0.9


def test_better_baseline_is_not_beaten():
    y = [0, 1] * 50
    pred = [0.2, 0.8] * 49 + [0.8, 0.2]          # mostly right, two swapped
    out = grade(y, pred, baseline_pred=y)
    assert out["baseline"] == "model" and not out["beats_baseline"]
    assert grade(y, pred)["baseline"] == "chance"


def test_shuffle_p_is_never_zero():
    rng = np.random.default_rng(6)
    y = rng.integers(0, 2, 300)
    pred = np.where(rng.random(300) < 0.7, y, 1 - y).astype(float)
    trust = (pred == y) + rng.random(300) * 0.1
    assert grade(y, pred, trust=trust)["shuffle_p"] >= 1 / 2001
