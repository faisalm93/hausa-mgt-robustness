"""Pairwise generation diversity based on normalised token edit distance."""
from __future__ import annotations
from itertools import combinations
from .text_features import tokenise


def token_edit_distance(a: str, b: str) -> int:
    x, y = tokenise(a), tokenise(b)
    if len(x) < len(y):
        x, y = y, x
    previous = list(range(len(y) + 1))
    for i, tx in enumerate(x, start=1):
        current = [i]
        for j, ty in enumerate(y, start=1):
            current.append(min(
                current[-1] + 1,
                previous[j] + 1,
                previous[j - 1] + (tx != ty),
            ))
        previous = current
    return previous[-1]


def normalised_token_edit_distance(a: str, b: str) -> float:
    x, y = tokenise(a), tokenise(b)
    denom = max(len(x), len(y))
    if denom == 0:
        return 0.0
    return token_edit_distance(a, b) / denom


def diversity_summary(samples: list[str], near_duplicate_threshold: float = 0.05) -> dict[str, float | int]:
    if len(samples) < 2:
        raise ValueError("at least two samples are required")
    distances = [
        normalised_token_edit_distance(a, b)
        for a, b in combinations(samples, 2)
    ]
    return {
        "num_pairs": len(distances),
        "peaked_fraction": sum(d <= near_duplicate_threshold for d in distances) / len(distances),
        "mean_pairwise_edit_distance": sum(distances) / len(distances),
    }
