import numpy as np
import pandas as pd
import pytest

from rag_hatespeech_ptbr import multipico
from rag_hatespeech_ptbr.multipico import create_split, load_items


def synthetic(n=60):
    return pd.DataFrame(
        {
            "reply_id": range(n),
            "post_id": [i // 2 for i in range(n)],
            "reply": [f"resposta {i}" for i in range(n)],
            "variety": ["br", "br", "pt"] * (n // 3),
            "irony_label": [0.0, 1.0, 1.0, np.nan, 0.0] * (n // 5),
        }
    )


def test_split_has_no_post_or_reply_leakage(monkeypatch):
    monkeypatch.setattr(multipico, "TARGET_SIZES", {"test": 10, "validation": 5})
    items = synthetic()
    result = create_split(items)
    leaked = result.index[result.split.eq("test")][0]
    items.loc[items.index.max(), "reply"] = result.loc[leaked, "reply"].upper()
    result = create_split(items)
    train, test, val = (result[result.split.eq(s)] for s in ("train", "test", "validation"))
    evaluated = pd.concat([test, val])
    assert not set(train.post_id) & set(evaluated.post_id)
    assert not set(test.post_id) & set(val.post_id)
    assert not set(train.reply.str.lower()) & set(evaluated.reply.str.lower())
    assert evaluated.variety.eq("br").all() and evaluated.irony_label.notna().all()
    assert train.irony_label.notna().all()
    assert len(test) >= 10 and len(val) >= 5
    assert result.equals(create_split(items))


def test_majority_label_leaves_ties_unlabeled(tmp_path):
    rows = [(1, 1), (1, 1), (1, 0), (2, 1), (2, 0), (3, 0)]
    path = tmp_path / "m.csv"
    pd.DataFrame(
        [
            {"reply_id": r, "post_id": r, "post": "p", "reply": "r", "source": "reddit",
             "language": "pt", "language_variety": "br", "label": label}
            for r, label in rows
        ]
    ).to_csv(path, index=False)
    labels = load_items(path, verify_hash=False).irony_label
    assert labels[0] == 1 and np.isnan(labels[1]) and labels[2] == 0
    with pytest.raises(ValueError, match="Hash"):
        load_items(path)
