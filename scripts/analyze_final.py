"""Análise final: exemplos, busca, rationales, concordância, pessoa na dúvida e palavra nova.

Segue `docs/15_plano_experimentos_finais.md`. A saída contém só agregados, sem textos nem IDs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from rag_hatespeech_ptbr.analysis import compare_pair, describe
from rag_hatespeech_ptbr.baseline import train_baseline
from rag_hatespeech_ptbr.data import get_split, load_labeled_frame
from rag_hatespeech_ptbr.experiments import write_json
from rag_hatespeech_ptbr.splits import calculate_sha256

SEED, RESAMPLES = 42, 10_000


def rates(y_true: pd.Series, predicted: pd.Series) -> dict[str, float]:
    """Ofensas achadas, enganos e F1 ofensivo."""
    metrics = describe(y_true.to_numpy(), predicted.to_numpy())
    return {
        "found": float(predicted[y_true.eq(1)].mean()),
        "mistakes": float(predicted[y_true.eq(0)].mean()),
        "precision": metrics["positive_precision"],
        "f1": metrics["positive_f1"],
    }


def person_decides(table: pd.DataFrame) -> dict[str, float]:
    """RAG e TF-IDF discordam: uma pessoa que sempre acerta decide. Compara com ler ao acaso."""
    doubt = table.rag.ne(table.tfidf)
    share, alone = float(doubt.mean()), rates(table.y_true, table.rag)
    return {
        **rates(table.y_true, table.rag.where(~doubt, table.y_true)),
        "read": share,
        "found_reading_at_random": alone["found"] + share * (1 - alone["found"]),
        "mistakes_reading_at_random": alone["mistakes"] * (1 - share),
    }


def difference(table: pd.DataFrame, reference: str, candidate: str) -> dict[str, Any]:
    """Diferença de ofensas achadas, com IC 95% por reamostragem de comentários."""
    totals = (table[candidate] - table[reference]).groupby(table.id).agg(["sum", "size"])
    draws = np.random.default_rng(SEED).integers(0, len(totals), (RESAMPLES, len(totals)))
    values = totals.to_numpy()[draws].sum(axis=1)
    return {
        "difference": float(totals["sum"].sum() / totals["size"].sum()),
        "ci95": np.quantile(values[:, 0] / values[:, 1], [0.025, 0.975]).tolist(),
    }


def analyze_new_words(records: pd.DataFrame, words: list[dict[str, Any]]) -> dict[str, Any]:
    """Uma linha por troca e uma coluna por modo; resposta sem rótulo conta como não marcada."""
    records = records.assign(label=records.offensive_label.fillna(0).astype(int))
    offense = records[records.part.eq("offense")]
    index = ["key", "insult", "id"]
    table = offense.pivot(index=index, columns="mode", values="label").reset_index()
    info = pd.DataFrame(words).set_index("insult")
    crime, pilot = (table.insult.map(info[name]) for name in ("crime_accusation", "in_pilot"))
    modes = [name for name in table.columns if name not in index]
    pairs = [
        ("alone", "explanation"),
        ("examples", "explanation"),
        ("alone", "examples"),
        ("explanation", "explanation_examples"),
        ("tfidf", "explanation"),
    ]
    groups = {
        "all": table,
        "crime_accusation": table[crime],
        "other_insults": table[~crime],
        "pilot_words": table[pilot],
        "new_in_test": table[~pilot],
    }
    result: dict[str, Any] = {
        name: {
            "swaps": len(part),
            "comments": int(part.id.nunique()),
            "found": {mode: float(part[mode].mean()) for mode in modes},
            "differences": {
                f"{b} - {a}": difference(part, a, b) for a, b in pairs if {a, b} <= set(modes)
            },
        }
        for name, part in groups.items()
        if len(part)
    }
    harmless = records[records.part.eq("harmless")]
    result["harmless_marked"] = {
        mode: {"marked": int(part.label.sum()), "total": len(part)}
        for mode, part in harmless.groupby("mode")
    }
    result["answers_without_label"] = int(records.offensive_label.isna().sum())
    return result


def load_modes(run_dir: Path) -> pd.DataFrame:
    records = pd.read_json(run_dir / "predictions.jsonl", lines=True)
    return records.pivot(index="id", columns="mode", values="offensive_label")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--votes", type=Path, default=Path("data/raw/HateBR.csv"))
    parser.add_argument("--manifest", type=Path, default=Path("data/processed/split_manifest.csv"))
    parser.add_argument("--split", choices=["validation", "test"], default="test")
    parser.add_argument("--run-dirs", nargs="+", type=Path, required=True, help="Experimento 1")
    parser.add_argument("--new-words-run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    frame = load_labeled_frame(args.dataset, args.manifest)
    items = get_split(frame, args.split).set_index("id").sort_index()
    table = pd.concat([load_modes(path) for path in args.run_dirs], axis=1).reindex(items.index)
    if table.isna().any().any():
        parser.error("Faltam respostas: rode o experimento até o fim.")
    table = table.astype(int)
    trained = train_baseline(get_split(frame, "train"))
    table["tfidf"] = trained.predict(items.comment)
    systems = list(table.columns)
    table["y_true"], table["link_post"] = items.offensive_label, items.link_post
    table["majority"] = table[["baseline", "rag", "tfidf"]].sum(axis=1).ge(2).astype(int)
    votes = pd.read_csv(args.votes).set_index("id")[["anotator1", "anotator2", "anotator3"]]
    table["votes"] = votes.sum(axis=1).reindex(table.index)

    offensive = table[table.y_true.eq(1)]
    pairs = [
        ("baseline", "rag"),
        ("baseline", "random_examples"),
        ("random_examples", "rag"),
        ("rag_no_rationales", "rag"),
        ("tfidf", "rag"),
    ]
    material = json.loads(Path("prompts/new_words_v1.json").read_text(encoding="utf-8"))
    new_words = pd.read_json(args.new_words_run_dir / "predictions.jsonl", lines=True)
    without_context = new_words[new_words["mode"].eq("alone")]
    tfidf = without_context.assign(
        mode="tfidf", offensive_label=trained.predict(without_context.text)
    )
    new_words = pd.concat([new_words, tfidf], ignore_index=True)
    result = {
        "split": args.split,
        "comments": len(table),
        "offensive": len(offensive),
        "link_posts": int(table.link_post.nunique()),
        "predictions_sha256": {
            path.name: calculate_sha256(path / "predictions.jsonl")
            for path in [*args.run_dirs, args.new_words_run_dir]
        },
        "systems": {name: rates(table.y_true, table[name]) for name in [*systems, "majority"]},
        "comparisons": {
            f"{b} - {a}": compare_pair(
                *(table[column].to_numpy() for column in ("y_true", a, b, "link_post"))
            )
            for a, b in pairs
            if {a, b} <= set(systems)
        },
        "found_by_votes": {
            str(int(number)): {"comments": len(part), **part[systems].mean().to_dict()}
            for number, part in offensive.groupby("votes")
        },
        "person_decides": person_decides(table),
        "new_words": analyze_new_words(new_words, material["words"]),
    }
    write_json(args.output, result)
    print(f"Resultado gravado em {args.output}")


if __name__ == "__main__":
    main()
