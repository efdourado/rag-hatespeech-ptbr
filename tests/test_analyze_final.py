import pandas as pd
import pytest

from scripts.analyze_final import analyze_new_words, difference, person_decides, rates


def test_rates_separate_found_from_mistakes():
    result = rates(pd.Series([1, 1, 0, 0]), pd.Series([1, 0, 1, 0]))
    assert result["found"] == result["mistakes"] == result["f1"] == 0.5


def test_person_fixes_only_the_disagreements():
    table = pd.DataFrame({"y_true": [1, 1, 0, 0], "rag": [0, 0, 1, 0], "tfidf": [1, 0, 0, 0]})
    result = person_decides(table)
    assert result["found"] == 0.5 and result["mistakes"] == 0 and result["read"] == 0.5
    assert result["found_reading_at_random"] == 0.5
    assert result["mistakes_reading_at_random"] == 0.25


def test_difference_resamples_comments_not_swaps():
    table = pd.DataFrame({"id": [1, 1, 2], "a": [0, 0, 1], "b": [1, 1, 1]})
    result = difference(table, "a", "b")
    assert result["difference"] == pytest.approx(2 / 3)
    assert result["ci95"] == [0, 1]


def test_new_words_groups_and_missing_labels():
    words = [
        {"insult": "ladrão", "crime_accusation": True, "in_pilot": True},
        {"insult": "idiota", "crime_accusation": False, "in_pilot": False},
    ]
    rows = [
        ("offense", "ladrão:1", "alone", "ladrão", 1, None),
        ("offense", "ladrão:1", "explanation", "ladrão", 1, 1),
        ("offense", "idiota:2", "alone", "idiota", 2, 1),
        ("offense", "idiota:2", "explanation", "idiota", 2, 1),
        ("harmless", "idiota:1", "alone", "idiota", 1, 0),
        ("harmless", "idiota:1", "explanation", "idiota", 1, 1),
    ]
    columns = ["part", "key", "mode", "insult", "id", "offensive_label"]
    result = analyze_new_words(pd.DataFrame(rows, columns=columns), words)
    assert result["all"]["found"] == {"alone": 0.5, "explanation": 1.0}
    assert result["crime_accusation"]["swaps"] == result["new_in_test"]["swaps"] == 1
    assert result["harmless_marked"]["explanation"] == {"marked": 1, "total": 1}
    assert result["answers_without_label"] == 1
