"""Classification metrics and Wilson confidence intervals."""
from __future__ import annotations
import math
from sklearn.metrics import accuracy_score, precision_recall_fscore_support


def classification_metrics(y_true, y_pred) -> dict[str, float]:
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


def wilson_interval(successes: int, trials: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if trials <= 0:
        raise ValueError("trials must be positive")
    if not 0 <= successes <= trials:
        raise ValueError("successes must be between 0 and trials")
    p = successes / trials
    denom = 1 + z * z / trials
    centre = (p + z * z / (2 * trials)) / denom
    margin = (z * math.sqrt((p * (1 - p) / trials) + z * z / (4 * trials**2))) / denom
    return max(0.0, centre - margin), min(1.0, centre + margin)


def detection_summary(probabilities, threshold: float = 0.5) -> dict[str, float | int]:
    """Summarise P(machine) for a generator's outputs."""
    values = [float(x) for x in probabilities]
    if not values:
        raise ValueError("probabilities cannot be empty")
    if any(x < 0 or x > 1 for x in values):
        raise ValueError("probabilities must lie in [0, 1]")
    n = len(values)
    detected = sum(x >= threshold for x in values)
    lo, hi = wilson_interval(detected, n)
    ordered = sorted(values)
    mid = n // 2
    median = ordered[mid] if n % 2 else (ordered[mid - 1] + ordered[mid]) / 2
    return {
        "n": n,
        "detected_ai": detected,
        "detection_rate": detected / n,
        "wilson_95_low": lo,
        "wilson_95_high": hi,
        "mean_p_machine": sum(values) / n,
        "median_p_machine": median,
    }
