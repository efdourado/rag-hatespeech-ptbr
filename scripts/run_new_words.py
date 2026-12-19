"""Experimento 3: a IA entende uma palavra nova com uma linha de explicação?

Troca um xingamento por uma palavra inventada e compara o que a IA recebe como contexto.
Grava só as respostas, sem calcular métricas. Retomável: continua de onde parou.
"""

from __future__ import annotations

import argparse
import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from rag_hatespeech_ptbr.data import get_split, load_labeled_frame
from rag_hatespeech_ptbr.experiments import dependency_versions, git_state, write_json
from rag_hatespeech_ptbr.llm import LLMClassifier, prediction_record
from rag_hatespeech_ptbr.local_llm import LocalTransformersClient
from rag_hatespeech_ptbr.retrieval import (
    E5_MODEL,
    LocalIndex,
    LocalSemanticEmbedder,
    RetrievedExample,
)
from rag_hatespeech_ptbr.splits import calculate_sha256

TOP_K = 5
CARD_ID = 2_000_000  # fora da faixa de ids da base
WORDS = Path("prompts/new_words_v1.json")


def _pattern(forms: list[str]) -> re.Pattern[str]:
    options = "|".join(sorted(map(re.escape, forms), key=len, reverse=True))
    return re.compile(rf"(?<!\w)(?:{options})(?!\w)", re.IGNORECASE)


def swap(text: str, swaps: dict[str, str]) -> str:
    """Troca o xingamento pela palavra inventada, mantendo gênero, número e maiúsculas."""

    def replace(match: re.Match[str]) -> str:
        old, new = match[0], swaps[match[0].lower()]
        if old.isupper() and len(old) > 1:
            return new.upper()
        return new.capitalize() if old[0].isupper() else new

    return _pattern(list(swaps)).sub(replace, text)


def swapped_comments(part: pd.DataFrame, words: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Todas as ofensas com um dos xingamentos, sem escolha à mão."""
    offensive = part[part.offensive_label.eq(1)].sort_values("id")
    cases = []
    for word in words:
        for row in offensive.itertuples():
            text = swap(str(row.comment), word["swaps"])
            if text != str(row.comment):
                cases.append({"insult": word["insult"], "id": int(row.id), "text": text})
    return cases


def find_cards(text: str, words: list[dict[str, Any]]) -> list[RetrievedExample]:
    """Consulta o glossário: traz a ficha de cada palavra nova que aparece no texto."""
    return [
        RetrievedExample(CARD_ID + position, word["new_word"], 1, [word["explanation"]], 1.0)
        for position, word in enumerate(words)
        if _pattern(list(set(word["swaps"].values()))).search(text)
    ]


def build_tasks(
    cases: list[dict[str, Any]],
    similar: list[list[RetrievedExample]],
    words: list[dict[str, Any]],
    phrases: list[str],
) -> list[dict[str, Any]]:
    tasks = []
    for case, examples in zip(cases, similar, strict=True):
        cards = find_cards(case["text"], words)
        for mode, context in (
            ("alone", []),
            ("examples", examples[:TOP_K]),
            ("explanation", cards),
            ("explanation_examples", [*cards, *examples[: TOP_K - len(cards)]]),
        ):
            key = f"{case['insult']}:{case['id']}"
            tasks.append({"part": "offense", "key": key, "mode": mode, **case, "context": context})
    for word in words:
        for number, phrase in enumerate(phrases, 1):
            new, known = phrase.format(word["new_word"]), phrase.format(word["insult"])
            for mode, text, context in (
                ("alone", new, []),
                ("explanation", new, find_cards(new, words)),
                ("known_insult", known, []),
            ):
                key = f"{word['insult']}:{number}"
                task = {"part": "harmless", "key": key, "mode": mode, "insult": word["insult"]}
                tasks.append({**task, "id": number, "text": text, "context": context})
    return tasks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--manifest", type=Path, default=Path("data/processed/split_manifest.csv"))
    parser.add_argument("--index", type=Path, default=Path("data/interim/train_index_e5_base.npz"))
    parser.add_argument("--local-model-dir", type=Path, required=True)
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--confirm-final-test-run", action="store_true")
    parser.add_argument("--limit", type=int, help="só as primeiras tarefas, para conferir")
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.split == "test" and (not args.confirm_final_test_run or args.limit):
        parser.error("Teste exige --confirm-final-test-run e roda inteiro.")
    frame = load_labeled_frame(args.dataset, args.manifest)
    material = json.loads(WORDS.read_text(encoding="utf-8"))
    words, phrases = material["words"], material["harmless_phrases"]
    cases = swapped_comments(get_split(frame, args.split), words)

    embedder, index = LocalSemanticEmbedder(E5_MODEL), LocalIndex.load(args.index)
    hashes = {
        "dataset_source_sha256": calculate_sha256(args.dataset),
        "manifest_sha256": calculate_sha256(args.manifest),
    }
    queries = embedder.embed([case["text"] for case in cases])
    index.validate(frame, embedder, hashes)
    similar = [index.search(queries[i : i + 1], frame, TOP_K) for i in range(len(cases))]
    # Só para comparar com a busca pela palavra: a ficha certa vem primeiro pelo significado?
    cards = embedder.embed([f"{word['new_word']}: {word['explanation']}" for word in words])
    nearest = (queries @ cards.T).argmax(axis=1)
    search = [
        {
            "insult": case["insult"],
            "id": case["id"],
            "by_word": [card.comment for card in find_cards(case["text"], words)],
            "by_meaning": words[position]["new_word"],
        }
        for case, position in zip(cases, nearest.tolist(), strict=True)
    ]
    tasks = build_tasks(cases, similar, words, phrases)[: args.limit]

    classifier = LLMClassifier(
        "meta-llama/Llama-3.1-8B-Instruct",
        client=LocalTransformersClient(args.local_model_dir, max_requests=len(tasks)),
        tolerate_format_issues=True,
    )
    config = {
        **hashes,
        "words_sha256": calculate_sha256(WORDS),
        "index_sha256": calculate_sha256(args.index),
        "classifier": classifier.configuration(),
        "top_k": TOP_K,
        "split_evaluated": args.split,
        "swaps": len(cases),
        "tasks": len(tasks),
        "source_sha256": calculate_sha256(Path(__file__)),
        "dependency_versions": dependency_versions(),
    }
    config_path = args.run_dir / "config.json"
    results = args.run_dir / "predictions.jsonl"
    if config_path.exists():
        if json.loads(config_path.read_text()) != config:
            parser.error("Configuração mudou; use outro --run-dir.")
    else:
        started = {"started_at_utc": datetime.now(UTC).isoformat()}
        write_json(config_path, config)
        write_json(args.run_dir / "environment.json", {**started, "git": git_state()})
        write_json(args.run_dir / "glossary_search.json", search)
        if args.split == "test":
            ledger = Path("outputs/experiments/test_evaluations_ledger.jsonl")
            entry = {**started, "run_dir": str(args.run_dir), "config": config}
            with ledger.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(entry) + "\n")
    lines = results.read_text().splitlines() if results.exists() else []
    done = {(r["part"], r["key"], r["mode"]) for r in map(json.loads, lines)}
    for task in tasks:
        if (task["part"], task["key"], task["mode"]) in done:
            continue
        context = task["context"]
        try:
            answer = prediction_record(classifier.predict(task["text"], context))
        except ValueError as error:  # resposta sem rótulo: conta como não marcada
            answer = {"offensive_label": None, "error": str(error)}
        record = {**task, "context": [example.id for example in context], **answer}
        with results.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        done.add((task["part"], task["key"], task["mode"]))
    print(json.dumps({"completed": len(done), "expected": len(tasks)}))


if __name__ == "__main__":
    main()
