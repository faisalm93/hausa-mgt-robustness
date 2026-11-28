
"""Integrated evaluation utilities for Hausa MGT experiments."""
from __future__ import annotations

from .metrics import classification_metrics, detection_summary
from .text_features import article_features
from .overlap import ngram_jaccard, longest_common_token_substring


def evaluate_predictions(
    y_true,
    y_pred,
    probabilities,
    positive_label=1,
    threshold=0.5,
):
    """Evaluate predictions and summarize model probabilities."""
    if not (
        len(y_true) == len(y_pred) == len(probabilities)
    ):
        raise ValueError(
            "y_true, y_pred, and probabilities must have equal lengths."
        )

    return {
        "classification": classification_metrics(
            y_true,
            y_pred,
            positive_label=positive_label,
        ),
        "probability_summary": detection_summary(
            probabilities,
            threshold=threshold,
        ),
    }


def evaluate_article(text):
    """Extract orthographic and numerical features from an article."""
    return article_features(text)


def compare_source_and_generation(
    source_text,
    generated_text,
    ngram_size=13,
):
    """Compare source and generated text using overlap diagnostics."""
    return {
        "ngram_jaccard": ngram_jaccard(
            source_text,
            generated_text,
            n=ngram_size,
        ),
        "longest_common_token_substring": (
            longest_common_token_substring(
                source_text,
                generated_text,
            )
        ),
    }
