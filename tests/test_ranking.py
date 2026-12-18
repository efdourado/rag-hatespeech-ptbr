import numpy as np
import pandas as pd
import pytest

from rag_hatespeech_ptbr.ranking import BM25, Retriever, reciprocal_rank_fusion
from rag_hatespeech_ptbr.retrieval import DryRunEmbedder, build_index


@pytest.fixture
def frame():
    return pd.DataFrame(
        {
            "id": [1, 2, 3, 4],
            "comment": ["bom dia amigo", "bando de canalhas", "boa tarde", "canalhas canalhas"],
            "offensive_label": [0, 1, 0, 1],
            "split": ["train", "train", "train", "test"],
        }
    )


def test_bm25_matches_hand_computed_value():
    scores = BM25(["a b", "a a c d"]).scores("b")
    idf = np.log(1 + (2 - 1 + 0.5) / (1 + 0.5))
    expected = idf * 2.5 / (1 + 1.5 * (0.25 + 0.75 * 2 / 3))
    assert scores == pytest.approx([expected, 0])
    assert BM25(["a b", "c d"]).scores("inexistente").tolist() == [0, 0]


def test_fusion_ignores_zero_scores_and_prefers_agreement():
    ids = np.array([1, 2, 3])
    fused = reciprocal_rank_fusion(ids, np.array([0.9, 0.8, 0.1]), np.array([0.0, 5.0, 0.0]))
    assert fused.argmax() == 1
    assert fused[0] == pytest.approx(1 / 61)


@pytest.mark.parametrize("kind", ["dense", "bm25", "hybrid"])
def test_every_retriever_returns_only_training_items(frame, kind):
    embedder = DryRunEmbedder()
    retriever = Retriever(kind, build_index(frame, embedder, {}), frame, embedder)
    examples = retriever.search("canalhas canalhas", 3)
    assert examples[0].id == 2
    assert {e.id for e in examples} == {1, 2, 3}
    with pytest.raises(ValueError):
        retriever.search("x", 4)
    with pytest.raises(ValueError):
        Retriever("outro", retriever.index, frame, embedder)
