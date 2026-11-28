from hausa_mgt.metrics import wilson_interval, detection_summary
from hausa_mgt.overlap import ngram_jaccard, longest_common_token_substring
from hausa_mgt.diversity import normalised_token_edit_distance, diversity_summary
from hausa_mgt.text_features import article_features


def test_wilson_interval_bounds():
    lo, hi = wilson_interval(10, 20)
    assert 0 <= lo < 0.5 < hi <= 1


def test_detection_summary():
    result = detection_summary([0.1, 0.8, 0.9])
    assert result["detected_ai"] == 2
    assert result["n"] == 3


def test_overlap():
    assert ngram_jaccard("a b c d", "a b c e", n=2) > 0
    assert longest_common_token_substring("a b c d", "x b c y") == 2


def test_edit_distance_and_diversity():
    assert normalised_token_edit_distance("a b", "a b") == 0
    summary = diversity_summary(["a b", "a b", "x y"])
    assert summary["num_pairs"] == 3
    assert 0 <= summary["peaked_fraction"] <= 1


def test_article_features():
    result = article_features("Hausa 2026")
    assert result["digit_count"] == 4
    assert result["char_count"] == len("Hausa 2026")
