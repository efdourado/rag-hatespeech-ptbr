import pandas as pd
import pytest

from scripts.run_random_examples import TOP_K, draw_examples


def synthetic_train() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id": range(1, 41),
            "split": "train",
            "comment": [f"comentário {i}" for i in range(40)],
            "offensive_label": [i % 2 for i in range(40)],
            "rationales_annotator1": ["motivo", None] * 20,
            "rationales_annotator2": ["motivo", None] * 20,
        }
    )


def test_draw_is_reproducible_and_changes_with_the_comment():
    train = synthetic_train()
    first = draw_examples(train, 7)
    assert first == draw_examples(train, 7) and first != draw_examples(train, 8)
    assert len({example.id for example in first}) == TOP_K
    assert all(example.rationales in (["motivo"], []) for example in first)


def test_draw_refuses_items_outside_train():
    train = synthetic_train()
    train.loc[0, "split"] = "test"
    with pytest.raises(ValueError):
        draw_examples(train, 7)
