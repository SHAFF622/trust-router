"""
Split sequences so the test set holds families the training set never saw.

Two sequences count as relatives when their 3-letter pieces (3-mers) overlap a
lot (Jaccard at or above the threshold). Relatives are chained into families,
and a whole family goes to one side. So no test sequence has a close relative
in training. A model that only memorised near-copies gets no credit.
"""

from __future__ import annotations

import random

K = 3


def _kmers(seq: str) -> frozenset:
    seq = seq.strip().upper()
    if len(seq) < K:
        return frozenset([seq])
    return frozenset(seq[i:i + K] for i in range(len(seq) - K + 1))


def _jaccard(a: frozenset, b: frozenset) -> float:
    union = len(a | b)
    return len(a & b) / union if union else 1.0


def clusters(seqs: list[str], threshold: float = 0.4) -> list[list[int]]:
    """Group indices into families. Two sequences at or above the threshold are
    in the same family, directly or through a chain of relatives."""
    sets = [_kmers(s) for s in seqs]
    parent = list(range(len(seqs)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(seqs)):
        for j in range(i + 1, len(seqs)):
            if _jaccard(sets[i], sets[j]) >= threshold:
                parent[find(j)] = find(i)

    groups: dict[int, list[int]] = {}
    for i in range(len(seqs)):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


def by_identity(seqs: list[str], threshold: float = 0.4, test_frac: float = 0.2,
                seed: int = 0) -> tuple[list[int], list[int]]:
    """Return (train_idx, test_idx). Whole families go to one side.

    Families are dealt to the test side in a seeded random order until it holds
    about test_frac of the sequences. It can overshoot by one family, and a
    single huge family can make the test side larger than asked for."""
    groups = clusters(seqs, threshold)
    random.Random(seed).shuffle(groups)

    want = test_frac * len(seqs)
    test: list[int] = []
    train: list[int] = []
    for g in groups:
        (test if len(test) < want else train).extend(g)
    return sorted(train), sorted(test)
