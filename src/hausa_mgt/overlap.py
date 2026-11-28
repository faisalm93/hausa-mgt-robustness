"""Source-overlap diagnostics used in contamination analysis."""
from __future__ import annotations
from .text_features import tokenise


def ngram_set(text: str, n: int = 13) -> set[tuple[str, ...]]:
    if n < 1:
        raise ValueError("n must be >= 1")
    tokens = tokenise(text)
    return {tuple(tokens[i:i+n]) for i in range(max(0, len(tokens) - n + 1))}


def ngram_jaccard(a: str, b: str, n: int = 13) -> float:
    left, right = ngram_set(a, n), ngram_set(b, n)
    if not left and not right:
        return 1.0
    union = left | right
    return len(left & right) / len(union) if union else 0.0


def longest_common_token_substring(a: str, b: str) -> int:
    """Length, in tokens, of the longest common contiguous token sequence."""
    x, y = tokenise(a), tokenise(b)
    if not x or not y:
        return 0
    # Dynamic programming; O(len(x) * len(y)) time and O(len(y)) memory.
    previous = [0] * (len(y) + 1)
    best = 0
    for token in x:
        current = [0] * (len(y) + 1)
        for j, other in enumerate(y, start=1):
            if token == other:
                current[j] = previous[j - 1] + 1
                best = max(best, current[j])
        previous = current
    return best
