"""MultiPICo em português: agregação dos rótulos e divisão agrupada por postagem.

Fonte: Casola et al. (ACL 2024), CC BY 4.0. Cada linha original é o julgamento de uma
pessoa; aqui cada item é um par postagem-resposta com a fração que o viu como irônico.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from rag_hatespeech_ptbr.splits import calculate_sha256

SOURCE_REVISION = "14d7fa07f36862b21d5c2536436bed4d0ade633b"
SOURCE_SHA256 = "d92595e88688a452cb396557a3b41cffec8dbbda0eff24ef20461049995134c8"
SPLIT_SEED = 42
TARGET_SIZES = {"test": 500, "validation": 200}


def load_items(path: Path, *, verify_hash: bool = True) -> pd.DataFrame:
    if verify_hash and calculate_sha256(path) != SOURCE_SHA256:
        raise ValueError("Hash do MultiPICo difere da revisão registrada.")
    raw = pd.read_csv(path)
    raw = raw.loc[raw.language.eq("pt")]
    if not raw.label.isin([0, 1]).all():
        raise ValueError("Rótulo inesperado no MultiPICo.")
    items = (
        raw.groupby("reply_id")
        .agg(
            post_id=("post_id", "first"),
            post=("post", "first"),
            reply=("reply", "first"),
            source=("source", "first"),
            variety=("language_variety", "first"),
            n_annotators=("label", "size"),
            irony_share=("label", "mean"),
        )
        .reset_index()
        .sort_values("reply_id", ignore_index=True)
    )
    # Empate não recebe rótulo: não há maioria a defender.
    items["irony_label"] = np.select(
        [items.irony_share > 0.5, items.irony_share < 0.5], [1.0, 0.0], default=np.nan
    )
    return items


def _normalized(text: pd.Series) -> pd.Series:
    return text.str.lower().str.replace(r"\s+", " ", regex=True).str.strip()


def create_split(items: pd.DataFrame, *, seed: int = SPLIT_SEED) -> pd.DataFrame:
    """Teste e validação só com itens brasileiros com maioria; o resto vira base do RAG.

    Uma postagem inteira fica em uma única partição. Itens cuja postagem, ou cuja
    resposta idêntica, esteja em avaliação são excluídos da base de recuperação.
    """
    items = items.copy()
    items["split"] = "train"
    eligible = items.variety.eq("br") & items.irony_label.notna()
    posts = np.array(sorted(items.loc[eligible, "post_id"].unique()))
    np.random.default_rng(seed).shuffle(posts)
    sizes = items.loc[eligible].groupby("post_id").size()
    position = 0
    for split, target in TARGET_SIZES.items():
        total = 0
        while total < target:
            if position >= len(posts):
                raise ValueError("Itens insuficientes para a divisão pedida.")
            post = posts[position]
            items.loc[eligible & items.post_id.eq(post), "split"] = split
            total += int(sizes[post])
            position += 1
    evaluated = items.split.ne("train")
    replies = _normalized(items.reply)
    leaks = items.post_id.isin(items.loc[evaluated, "post_id"]) | replies.isin(replies[evaluated])
    items.loc[~evaluated & (leaks | items.irony_label.isna()), "split"] = "excluded"
    return items
