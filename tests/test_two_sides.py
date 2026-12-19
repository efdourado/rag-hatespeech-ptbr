import json

import pandas as pd
import pytest

from scripts.analyze_two_sides import analyze
from scripts.run_new_words import WORDS
from scripts.run_two_sides import TWO_SIDES, build_tasks, two_sided

WORD_LIST = json.loads(WORDS.read_text(encoding="utf-8"))["words"]
MATERIAL = json.loads(TWO_SIDES.read_text(encoding="utf-8"))


def test_only_the_ending_of_each_explanation_changes():
    changed = two_sided(WORD_LIST, MATERIAL["explanation_ending"])
    for old, new in zip(WORD_LIST, changed, strict=True):
        assert new["explanation"].startswith(old["explanation"].removesuffix("."))
        assert new["explanation"].endswith("não está ofendendo.")
    with pytest.raises(ValueError):
        two_sided([{"new_word": "x", "explanation": "outra"}], MATERIAL["explanation_ending"])


def test_phrases_are_new_and_each_mode_gets_its_card():
    old_phrases = json.loads(WORDS.read_text(encoding="utf-8"))["harmless_phrases"]
    phrases = MATERIAL["harmless_phrases"]
    assert len(phrases) == 10 and not set(phrases) & set(old_phrases)
    changed = two_sided(WORD_LIST, MATERIAL["explanation_ending"])
    case = {"insult": "idiota", "id": 1, "text": "seu bralopa"}
    tasks = build_tasks([case], WORD_LIST, changed, phrases)
    assert len(tasks) == 1 + 13 * 10 * 4
    for task in tasks:
        cards = [card.rationales[0] for card in task["context"]]
        assert len(cards) == (task["mode"] in {"explanation", "two_sides"})
        assert all(("ataca alguém" in card) == (task["mode"] == "two_sides") for card in cards)


def test_rule_needs_half_the_mistakes_and_the_same_offenses():
    offense = [{"part": "offense", "key": f"a:{i}", "offensive_label": 1} for i in range(10)]
    previous = pd.DataFrame([{**row, "mode": "explanation"} for row in offense])
    marks = {"alone": 0, "explanation": 2, "two_sides": 1, "known_insult": 0}
    harmless = [
        {"part": "harmless", "key": f"a:{i}", "insult": "a", "id": i, "mode": mode}
        | {"offensive_label": int(i < count)}
        for mode, count in marks.items()
        for i in range(4)
    ]
    new = pd.DataFrame([*({**row, "mode": "two_sides"} for row in offense), *harmless])
    assert analyze(new, previous)["rule"]["works"] is True
    new.loc[0, "offensive_label"] = 0
    assert analyze(new, previous)["rule"] == {
        "mistakes_halved": True,
        "offenses_kept": False,
        "works": False,
    }
