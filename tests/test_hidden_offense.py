import pandas as pd
import pytest
from openpyxl import load_workbook

from rag_hatespeech_ptbr.hidden_offense import (
    HEADERS,
    draw_batch,
    load_reading,
    write_reading_sheet,
)


def synthetic_frame() -> pd.DataFrame:
    rows = [
        (split, post, f"{split} {post} {label}", label)
        for split, posts in (("train", 10), ("validation", 8), ("test", 8))
        for post in range(posts)
        for label in (0, 1)
    ]
    frame = pd.DataFrame(rows, columns=["split", "link_post", "comment", "offensive_label"])
    frame["id"] = range(1, len(frame) + 1)
    return frame


def test_batch_has_only_offensive_comments_of_the_split_and_is_reproducible():
    frame = synthetic_frame()
    batch = draw_batch(frame, "validation", 5)
    chosen = frame.set_index("id").loc[batch.id]
    assert chosen.offensive_label.eq(1).all() and chosen.split.eq("validation").all()
    assert list(batch.columns) == ["id", "comment"]
    assert draw_batch(frame.sample(frac=1, random_state=0), "validation", 5).equals(batch)


def reading(tmp_path, value):
    batch = draw_batch(synthetic_frame(), "validation", 2).assign(post_de=["A", "B"])
    path = tmp_path / "lote.xlsx"
    write_reading_sheet(batch, path)
    workbook = load_workbook(path)
    workbook["leitura"]["D2"] = value
    workbook.save(path)
    return path


def test_sheet_is_blind_and_is_not_overwritten(tmp_path):
    path = reading(tmp_path, 2)
    table = load_reading(path)
    assert list(table.columns) == list(HEADERS)
    assert table.ofensa.tolist()[0] == 2 and table.ofensa.isna().sum() == 1
    with pytest.raises(FileExistsError):
        write_reading_sheet(table, path)


@pytest.mark.parametrize("value", [4, "aberta", 1.5])
def test_invalid_codes_are_refused(tmp_path, value):
    with pytest.raises(ValueError):
        load_reading(reading(tmp_path, value))
