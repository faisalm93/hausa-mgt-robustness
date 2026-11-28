"""Text normalisation and simple orthographic feature extraction."""
from __future__ import annotations
import re
import unicodedata
from typing import Iterable

# The paper discusses hooked Hausa consonants. This set follows its printed
# examples; verify the exact character inventory against the source dataset.
HOOKED_CHARS = set("ɓɗƙƴƁƊƘƳ")


def normalise_unicode(text: str) -> str:
    """Apply Unicode NFC normalisation without changing the text's meaning."""
    return unicodedata.normalize("NFC", str(text))


def tokenise(text: str) -> list[str]:
    """Simple whitespace tokenisation used only for overlap diagnostics."""
    return normalise_unicode(text).lower().split()


def hooked_consonant_count(text: str) -> int:
    text = normalise_unicode(text)
    return sum(ch in HOOKED_CHARS for ch in text)


def digit_count(text: str) -> int:
    return sum(ch.isdigit() for ch in normalise_unicode(text))


def density_per_1000_chars(count: int, text: str) -> float:
    n = len(normalise_unicode(text))
    return (1000.0 * count / n) if n else 0.0


def article_features(text: str) -> dict[str, float | int]:
    """Return counts and per-1,000-character densities."""
    text = normalise_unicode(text)
    n = len(text)
    hooks = hooked_consonant_count(text)
    digits = digit_count(text)
    return {
        "char_count": n,
        "digit_count": digits,
        "digit_fraction": (digits / n) if n else 0.0,
        "hooked_count": hooks,
        "hooked_per_1000_chars": density_per_1000_chars(hooks, text),
    }
