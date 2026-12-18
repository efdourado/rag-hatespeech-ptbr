"""Busca por palavras (BM25) e fusão com a busca semântica, só sobre o treino."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

from rag_hatespeech_ptbr.retrieval import LocalIndex, RetrievedExample

RETRIEVERS = ("dense", "bm25", "hybrid")
K1, B, RRF_CONSTANT = 1.5, 0.75, 60


class BM25:
    def __init__(self, documents: list[str]) -> None:
        self.vectorizer = CountVectorizer(lowercase=True, token_pattern=r"(?u)\b\w+\b")
        counts = self.vectorizer.fit_transform(documents).astype(np.float64).tocsr()
        length = np.asarray(counts.sum(axis=1)).ravel()
        frequency = np.asarray((counts > 0).sum(axis=0)).ravel()
        idf = np.log(1 + (len(documents) - frequency + 0.5) / (frequency + 0.5))
        rows = np.repeat(np.arange(counts.shape[0]), np.diff(counts.indptr))
        penalty = K1 * (1 - B + B * length[rows] / length.mean())
        counts.data = idf[counts.indices] * counts.data * (K1 + 1) / (counts.data + penalty)
        self.weights = counts

    def scores(self, query: str) -> np.ndarray:
        terms = (self.vectorizer.transform([query]) > 0).astype(np.float64)
        return np.asarray((self.weights @ terms.T).todense()).ravel()


def reciprocal_rank_fusion(ids: np.ndarray, *score_lists: np.ndarray) -> np.ndarray:
    """Soma 1/(60 + posto). Item com pontuação BM25 zero não recebe posto."""
    fused = np.zeros(len(ids))
    for scores in score_lists:
        order = np.lexsort((ids, -scores))
        contribution = np.empty(len(ids))
        contribution[order] = 1 / (RRF_CONSTANT + np.arange(1, len(ids) + 1))
        fused += np.where(scores == 0, 0, contribution)
    return fused


@dataclass
class Retriever:
    kind: str
    index: LocalIndex
    frame: pd.DataFrame
    embedder: Any
    _bm25: BM25 | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.kind not in RETRIEVERS:
            raise ValueError("Recuperador desconhecido.")
        if self.kind != "dense":
            train = self.frame.loc[self.frame.split.eq("train")].set_index("id")
            self._bm25 = BM25(train.comment.loc[self.index.ids].tolist())

    @property
    def configuration(self) -> dict[str, Any]:
        result: dict[str, Any] = {"kind": self.kind}
        if self.kind != "dense":
            result["bm25"] = {"k1": K1, "b": B, "tokens": "lowercase \\w+"}
        if self.kind == "hybrid":
            result["rrf_constant"] = RRF_CONSTANT
        return result

    def search(self, comment: str, top_k: int) -> list[RetrievedExample]:
        if self.kind == "dense":
            return self.index.search(self.embedder.embed([comment]), self.frame, top_k)
        assert self._bm25 is not None
        scores = self._bm25.scores(comment)
        if self.kind == "hybrid":
            dense = self.index.scores(self.embedder.embed([comment]))
            scores = reciprocal_rank_fusion(self.index.ids, dense, scores)
        return self.index.top(scores, self.frame, top_k)
