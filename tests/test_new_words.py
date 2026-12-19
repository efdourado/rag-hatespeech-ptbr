import json

import pandas as pd

from rag_hatespeech_ptbr.retrieval import RetrievedExample
from scripts.run_new_words import WORDS, build_tasks, find_cards, swap, swapped_comments

MATERIAL = json.loads(WORDS.read_text(encoding="utf-8"))
ITEMS = {word["insult"]: word for word in MATERIAL["words"]}


def test_swap_keeps_gender_number_and_case():
    swaps = ITEMS["ladrão"]["swaps"]
    assert swap("LADRÃO! Ladra, ladroes", swaps) == "PIRVANO! Pirvana, pirvanos"
    assert swap("ladrar não é xingar", swaps) == "ladrar não é xingar"


def test_every_new_form_is_found_in_the_glossary_and_belongs_to_one_word():
    forms = [form for word in ITEMS.values() for form in set(word["swaps"].values())]
    assert len(ITEMS) == 13 and len(forms) == len(set(forms))
    for word in ITEMS.values():
        for form in word["swaps"].values():
            assert [c.comment for c in find_cards(f"Que {form.upper()}!", MATERIAL["words"])] == [
                word["new_word"]
            ]


def test_only_offensive_comments_are_swapped():
    part = pd.DataFrame(
        {
            "id": [1, 2, 3],
            "comment": ["seu idiota", "idiota é xingamento?", "bom dia"],
            "offensive_label": [1, 0, 1],
        }
    )
    cases = swapped_comments(part, MATERIAL["words"])
    assert cases == [{"insult": "idiota", "id": 1, "text": "seu bralopa"}]


def test_tasks_give_each_mode_its_context():
    examples = [RetrievedExample(i, "c", 0, [], 1.0) for i in range(5)]
    case = {"insult": "idiota", "id": 1, "text": "seu bralopa"}
    tasks = build_tasks([case], [examples], MATERIAL["words"], MATERIAL["harmless_phrases"])
    sizes = {t["mode"]: len(t["context"]) for t in tasks if t["part"] == "offense"}
    assert sizes == {"alone": 0, "examples": 5, "explanation": 1, "explanation_examples": 5}
    harmless = [t for t in tasks if t["part"] == "harmless"]
    assert len(harmless) == 13 * 10 * 3
    assert all(len(t["context"]) == (t["mode"] == "explanation") for t in harmless)
    assert len({(t["part"], t["key"], t["mode"]) for t in tasks}) == len(tasks)
