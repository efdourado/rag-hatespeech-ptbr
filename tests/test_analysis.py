import numpy as np
import pandas as pd
import pytest

from rag_hatespeech_ptbr.analysis import analyze, compare_pair
from rag_hatespeech_ptbr.metrics import evaluate_predictions


def data(n=200, seed=1):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    reference = np.where(rng.random(n) < 0.7, y, 1 - y)
    return y, reference, rng.integers(0, 20, n)


def test_f1_matches_sklearn_and_identical_systems_have_zero_difference():
    y, reference, groups = data()
    result = compare_pair(y, reference, reference, groups, resamples=200)
    assert result["f1_reference"] == pytest.approx(evaluate_predictions(y, reference).positive_f1)
    assert result["f1_difference_ci95"] == [0.0, 0.0]
    assert result["mcnemar_exact_p"] == 1.0


def test_better_candidate_is_detected_and_result_is_reproducible():
    y, reference, groups = data()
    first = compare_pair(y, reference, y, groups, resamples=500)
    assert first["f1_difference_ci95"][0] > 0
    assert first["correct_only_reference"] == 0
    assert first == compare_pair(y, reference, y, groups, resamples=500)


def test_resampling_unit_is_the_post_not_the_comment():
    # Uma única publicação: não há variação entre reamostras de publicações.
    y, reference, _ = data()
    result = compare_pair(y, reference, y, np.zeros(len(y)), resamples=100)
    low, high = result["f1_difference_ci95"]
    assert low == pytest.approx(high)
    with pytest.raises(ValueError, match="link_post"):
        compare_pair(y, reference, y, np.array([None] * len(y)), resamples=10)


def test_analyze_removes_largest_post_and_reports_strata():
    y, reference, groups = data()
    groups[:80] = 99
    table = pd.DataFrame(
        {"y_true": y, "a": reference, "b": y, "link_post": groups, "sarcasm": [0, 1] * 100}
    )
    result = analyze(table, [("a", "b")], resamples=50)
    assert result["sensitivity_without_largest_link_post"]["removed_rows"] == 80
    assert result["sensitivity_without_largest_link_post"]["systems"]["a"]["n_samples"] == 120
    assert result["sarcasm_strata_exploratory"]["1"]["n_samples"] == 100
