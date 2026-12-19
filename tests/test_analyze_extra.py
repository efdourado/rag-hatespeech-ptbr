import pandas as pd
import pytest

from scripts.analyze_extra import borrowed, doubt, right_when_marked


def test_borrowed_needs_the_word_in_the_examples_and_not_in_the_comment():
    assert borrowed(["Pirralha"], "Parabéns, ministra", "cala a boca, pirralha")
    assert not borrowed(["parabens"], "Parabéns, ministra", "parabéns")
    assert not borrowed(["inventada"], "Parabéns, ministra", "cala a boca")


def test_doubt_and_share_marked_right():
    table = pd.DataFrame({"y_true": [1, 1, 0, 0], "examples": [1, 1, 1, 0], "tfidf": [1, 0, 0, 0]})
    assert doubt(table) == {
        "offensive": {"marked": 0.5, "doubt": 0.5},
        "not_offensive": {"doubt": 0.5, "passed": 0.5},
    }
    assert right_when_marked(table, "examples", 0.5) == pytest.approx(2 / 3)
    assert right_when_marked(table, "examples", 0.1) == pytest.approx(0.1 / 0.55)
