"""Comparação pareada entre condições, com reamostragem por `link_post`."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from rag_hatespeech_ptbr.metrics import evaluate_predictions

SEED = 42
RESAMPLES = 10_000


def describe(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    result = evaluate_predictions(y_true.tolist(), y_pred.tolist()).to_dict()
    result["accuracy"] = float((y_true == y_pred).mean())
    return result


def _cluster_counts(y_true: np.ndarray, y_pred: np.ndarray, codes: np.ndarray) -> np.ndarray:
    """TP, FP e FN por publicação: suficientes para o F1 de qualquer reamostra."""
    size = codes.max() + 1
    return np.stack(
        [
            np.bincount(codes, weights=mask, minlength=size)
            for mask in (
                (y_true == 1) & (y_pred == 1),
                (y_true == 0) & (y_pred == 1),
                (y_true == 1) & (y_pred == 0),
            )
        ],
        axis=1,
    )


def _f1(counts: np.ndarray) -> np.ndarray:
    tp, fp, fn = counts[..., 0], counts[..., 1], counts[..., 2]
    denominator = 2 * tp + fp + fn
    return np.divide(2 * tp, denominator, out=np.zeros_like(tp), where=denominator > 0)


def compare_pair(
    y_true: np.ndarray,
    reference: np.ndarray,
    candidate: np.ndarray,
    groups: np.ndarray,
    *,
    resamples: int = RESAMPLES,
    seed: int = SEED,
) -> dict[str, Any]:
    """Diferença de F1 ofensivo (candidate − reference), IC 95% percentil por grupos.

    Há poucas publicações por partição (6 na validação, 12 no teste): com tão poucos
    grupos o intervalo percentil tende a ser estreito demais. Por isso o resultado
    traz também a diferença em cada publicação. O intervalo por item e o McNemar
    exato supõem itens independentes e são apenas complementares.
    """
    if not len(y_true) == len(reference) == len(candidate) == len(groups) or not len(y_true):
        raise ValueError("Vetores pareados devem ser não vazios e do mesmo tamanho.")
    codes, uniques = pd.factorize(groups)
    if (codes < 0).any():
        raise ValueError("link_post ausente: não é possível reamostrar por publicação.")
    ref_counts = _cluster_counts(y_true, reference, codes)
    cand_counts = _cluster_counts(y_true, candidate, codes)
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(
        len(uniques), np.full(len(uniques), 1 / len(uniques)), size=resamples
    ).astype(float)
    ref_f1, cand_f1 = _f1(weights @ ref_counts), _f1(weights @ cand_counts)
    differences = cand_f1 - ref_f1
    items = np.arange(len(y_true))
    item_ref = _cluster_counts(y_true, reference, items)
    item_cand = _cluster_counts(y_true, candidate, items)
    item_differences = np.empty(resamples)
    for i in range(resamples):
        draw = rng.integers(0, len(items), len(items))
        item_differences[i] = _f1(item_cand[draw].sum(axis=0)) - _f1(item_ref[draw].sum(axis=0))
    only_ref = int(((reference == y_true) & (candidate != y_true)).sum())
    only_cand = int(((candidate == y_true) & (reference != y_true)).sum())
    discordant = only_ref + only_cand

    def interval(values: np.ndarray) -> list[float]:
        return [float(v) for v in np.quantile(values, [0.025, 0.975])]

    return {
        "n_samples": len(y_true),
        "n_link_posts": len(uniques),
        "f1_reference": float(_f1(ref_counts.sum(axis=0))),
        "f1_reference_ci95": interval(ref_f1),
        "f1_candidate": float(_f1(cand_counts.sum(axis=0))),
        "f1_candidate_ci95": interval(cand_f1),
        "f1_difference": float(_f1(cand_counts.sum(axis=0)) - _f1(ref_counts.sum(axis=0))),
        "f1_difference_ci95": interval(differences),
        "f1_difference_item_level_ci95": interval(item_differences),
        "per_link_post": [
            {
                "n_samples": int((codes == code).sum()),
                "f1_difference": float(_f1(cand_counts[code]) - _f1(ref_counts[code])),
            }
            for code in np.argsort(-np.bincount(codes), kind="stable")
        ],
        "resamples": resamples,
        "seed": seed,
        "correct_only_reference": only_ref,
        "correct_only_candidate": only_cand,
        "mcnemar_exact_p": float(binomtest(only_ref, discordant, 0.5).pvalue)
        if discordant
        else 1.0,
    }


def analyze(
    table: pd.DataFrame,
    pairs: list[tuple[str, str]],
    *,
    resamples: int = RESAMPLES,
) -> dict[str, Any]:
    """`table`: uma linha por item, com y_true, link_post, sarcasm e uma coluna por sistema."""
    systems = sorted({name for pair in pairs for name in pair})
    largest = table.link_post.value_counts().idxmax()
    without_largest = table.loc[table.link_post != largest]

    def compare(frame: pd.DataFrame) -> dict[str, Any]:
        return {
            f"{candidate} - {reference}": compare_pair(
                frame.y_true.to_numpy(),
                frame[reference].to_numpy(),
                frame[candidate].to_numpy(),
                frame.link_post.to_numpy(),
                resamples=resamples,
            )
            for reference, candidate in pairs
        }

    result: dict[str, Any] = {
        "n_samples": len(table),
        "systems": {s: describe(table.y_true.to_numpy(), table[s].to_numpy()) for s in systems},
        "comparisons": compare(table),
        "sensitivity_without_largest_link_post": {
            "removed_rows": int((table.link_post == largest).sum()),
            "systems": {
                s: describe(without_largest.y_true.to_numpy(), without_largest[s].to_numpy())
                for s in systems
            },
            "comparisons": compare(without_largest),
        },
    }
    if table.sarcasm.notna().any():
        result["sarcasm_strata_exploratory"] = {
            str(int(label)): {
                "n_samples": len(part),
                "n_offensive": int(part.y_true.sum()),
                "systems": {
                    s: describe(part.y_true.to_numpy(), part[s].to_numpy()) for s in systems
                },
            }
            for label, part in table.loc[table.sarcasm.notna()].groupby("sarcasm")
        }
    return result
