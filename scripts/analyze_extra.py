"""Contas descritivas feitas depois de abrir o teste: onde e por que os exemplos mudam a resposta.

Não testa hipótese nem escolhe método. A saída contém só agregados, sem textos nem IDs.
"""

from __future__ import annotations

import argparse
import re
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from rag_hatespeech_ptbr.baseline import train_baseline
from rag_hatespeech_ptbr.data import get_split, load_labeled_frame
from rag_hatespeech_ptbr.experiments import write_json
from rag_hatespeech_ptbr.splits import calculate_sha256

SEED, RESAMPLES = 42, 10_000
RUNS = Path("outputs/experiments")
TEST, RANDOM = RUNS / "llama31_test_final_v1", RUNS / "llama31_test_random_v1"
VALIDATION = [RUNS / "llama31_validation_full_k5_v1", RUNS / "llama31_validation_k5_e5_dense_v1"]
IRONY = {
    "alone": RUNS / "irony_validation_baselines_v1",
    "examples": RUNS / "irony_validation_rag_post_k5_v1",
}
QUOTED = re.compile(r"[\"'“‘]([^\"'”’]{4,80})[\"'”’]")


def plain(text: object) -> str:
    """Minúsculas, sem acento nem pontuação, para comparar textos."""
    ascii_text = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode()
    return " ".join(re.sub(r"\W+", " ", ascii_text.lower()).split())


def answers(path: Path, mode: str) -> pd.DataFrame:
    records = pd.read_json(path / "predictions.jsonl", lines=True)
    return records[records["mode"].eq(mode)].set_index("id")


def borrowed(quotes: list[str], comment: str, examples: str) -> bool:
    """A IA citou algo que está nos exemplos e não está no comentário?"""
    comment, examples = plain(comment), plain(examples)
    terms = [term for term in map(plain, quotes) if len(term) >= 4]
    return any(
        term in examples and not all(word in comment for word in term.split()) for term in terms
    )


def borrowed_mistakes(records: pd.DataFrame, source: pd.DataFrame) -> dict[str, int]:
    """Nos enganos, quantas justificativas citam palavras que só existem nos exemplos."""
    columns = ["comment", "rationales_annotator1", "rationales_annotator2"]
    text = source[columns].fillna("").agg(" ".join, axis=1)
    mistakes = records[records.y_true.eq(0) & records.offensive_label.eq(1)]
    count = sum(
        borrowed(
            [*row.evidence, *QUOTED.findall(row.justification)],
            source.comment[row.Index],
            " ".join(text[item["id"]] for item in row.retrieved),
        )
        for row in mistakes.itertuples()
    )
    return {"mistakes": len(mistakes), "quoting_the_examples": count}


def by_group(table: pd.DataFrame, column: str) -> dict[str, Any]:
    return {
        str(name): {
            "comments": len(part),
            "alone": float(part.alone.mean()),
            "examples": float(part.examples.mean()),
        }
        for name, part in table.groupby(column)
    }


def severity(table: pd.DataFrame, source: pd.DataFrame, hate: pd.DataFrame) -> dict[str, Any]:
    """Junta, pelo texto, o nível da ofensa e o discurso de ódio do HateBR."""
    hate = hate.assign(
        key=hate.instagram_comments.map(plain),
        hate=~hate.hate_speech.astype(str).isin(["-1", "0"]),
    )
    labels = (
        hate[hate.offensive_language.eq(1) & hate.key.ne("")]
        .groupby("key")
        .agg(hate=("hate", "mean"), level=("offensiveness_levels", "median"))
    )
    offensive = table[table.y_true.eq(1)]
    offensive = offensive.join(source.comment.map(plain).rename("key")).join(labels, on="key")
    matched = offensive.dropna(subset=["hate"])
    return {
        "offenses": len(offensive),
        "matched_by_text": len(matched),
        "by_level": by_group(
            matched[matched.level.isin([1, 2, 3])].astype({"level": int}), "level"
        ),
        "by_hate_speech": by_group(
            matched[matched.hate.isin([0, 1])].astype({"hate": int}), "hate"
        ),
    }


def margins(table: pd.DataFrame, sizes: tuple[int, ...]) -> dict[str, list[float]]:
    """IC 95% do ganho em ofensas achadas se o teste tivesse outro tamanho, metade ofensiva."""
    offensive = table[table.y_true.eq(1)]
    gain = (offensive.examples - offensive.alone).to_numpy()
    generator, result = np.random.default_rng(SEED), {}
    for size in sizes:
        means = [gain[generator.integers(0, len(gain), size // 2)].mean() for _ in range(RESAMPLES)]
        result[str(size)] = np.quantile(means, [0.025, 0.975]).tolist()
    return result


def right_when_marked(table: pd.DataFrame, column: str, share: float) -> float:
    """De tudo que o sistema marca, que parte é ofensa, se `share` dos comentários forem ofensas."""
    found = table[column][table.y_true.eq(1)].mean()
    mistakes = table[column][table.y_true.eq(0)].mean()
    return float(share * found / (share * found + (1 - share) * mistakes))


def doubt(table: pd.DataFrame) -> dict[str, dict[str, float]]:
    """O que acontece com cada comentário quando discordar do TF-IDF vira dúvida."""
    unsure = table.examples.ne(table.tfidf)
    outcome = table.examples.map({1: "marked", 0: "passed"}).where(~unsure, "doubt")
    return {
        name: outcome[table.y_true.eq(value)].value_counts(normalize=True).to_dict()
        for name, value in (("offensive", 1), ("not_offensive", 0))
    }


def irony() -> dict[str, dict[str, float]]:
    result = {}
    for name, condition in (("alone", "baseline_post"), ("examples", "rag_post")):
        records = pd.read_json(IRONY[name] / "predictions.jsonl", lines=True)
        records = records[records.condition.eq(condition)]
        label = records.irony_label.fillna(0)
        result[name] = {
            "replies": len(records),
            "found": float(label[records.y_true.eq(1)].mean()),
            "mistakes": float(label[records.y_true.eq(0)].mean()),
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--hate", type=Path, default=Path("data/raw/HateBR_hate_speech.csv"))
    parser.add_argument("--manifest", type=Path, default=Path("data/processed/split_manifest.csv"))
    parser.add_argument("--output", type=Path, default=Path("outputs/tables/test_extra.json"))
    args = parser.parse_args()

    frame = load_labeled_frame(args.dataset, args.manifest)
    source, hate = pd.read_csv(args.dataset).set_index("id"), pd.read_csv(args.hate)
    trained = train_baseline(get_split(frame, "train"))
    tables = {}
    for split, alone, examples in (("test", TEST, TEST), ("validation", *VALIDATION)):
        items = get_split(frame, split).set_index("id")
        table = pd.DataFrame(
            {
                "y_true": items.offensive_label,
                "alone": answers(alone, "baseline").offensive_label,
                "examples": answers(examples, "rag").offensive_label,
                "tfidf": pd.Series(trained.predict(items.comment), index=items.index),
            }
        )
        if table.isna().any().any():
            parser.error(f"Faltam respostas em {split}.")
        tables[split] = table.astype(int)
    test = tables["test"]
    changes = test.groupby(["y_true", "alone", "examples"]).size()
    result = {
        "hate_file_sha256": calculate_sha256(args.hate),
        "changes_with_examples": {
            "offenses_gained": int(changes.get((1, 0, 1), 0)),
            "offenses_lost": int(changes.get((1, 1, 0), 0)),
            "new_mistakes": int(changes.get((0, 0, 1), 0)),
            "mistakes_fixed": int(changes.get((0, 1, 0), 0)),
        },
        "words_from_the_examples": {
            "similar": borrowed_mistakes(answers(TEST, "rag"), source),
            "random": borrowed_mistakes(answers(RANDOM, "random_examples"), source),
        },
        "severity": {name: severity(table, source, hate) for name, table in tables.items()},
        "gain_by_test_size_ci95": margins(test, (200, 686, 20_000)),
        "right_when_marked": {
            str(share): {
                name: right_when_marked(test, name, share) for name in ("alone", "examples")
            }
            for share in (0.5, 0.1)
        },
        "doubt": doubt(test),
        "irony_validation": irony(),
    }
    write_json(args.output, result)
    print(f"Resultado gravado em {args.output}")


if __name__ == "__main__":
    main()
