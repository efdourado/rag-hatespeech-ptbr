import pytest

from scripts.consolidate_sarcasm_labels import consolidate
from scripts.prepare_sarcasm_review import select_review


def test_review_covers_candidates_previous_positives_and_controls():
    labels = {i: int(i in (1, 2)) for i in range(40)}
    key = select_review(labels, {"forte": [1, 5], "possivel": [6]}, controls=10)
    groups = key.set_index("id").grupo
    assert len(key) == 14 and key.id.is_unique
    assert groups[1] == "forte" and groups[2] == "sarcastico_anterior"
    assert key.equals(select_review(labels, {"forte": [1, 5], "possivel": [6]}, controls=10))
    with pytest.raises(ValueError):
        select_review(labels, {"forte": [999]}, controls=1)


def test_later_human_stages_override_only_items_they_judged():
    assert consolidate([{1: 0, 2: 1, 3: 2}, {2: 0, 3: 1}, {3: 2}]) == {1: 0, 2: 0, 3: 2}
    with pytest.raises(ValueError):
        consolidate([{1: 0}, {9: 1}])
