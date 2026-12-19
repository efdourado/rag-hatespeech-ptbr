"""Experimento 3b: dizer também quando a palavra nova não ofende reduz os enganos?

Usa as palavras e as trocas do Experimento 3, com frases inofensivas novas. Retomável.
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rag_hatespeech_ptbr.data import get_split, load_labeled_frame
from rag_hatespeech_ptbr.experiments import git_state, write_json
from rag_hatespeech_ptbr.llm import LLMClassifier, prediction_record
from rag_hatespeech_ptbr.local_llm import LocalTransformersClient
from rag_hatespeech_ptbr.splits import calculate_sha256
from scripts.run_new_words import WORDS, find_cards, swapped_comments

TWO_SIDES = Path("prompts/new_words_two_sides_v1.json")


def two_sided(words: list[dict[str, Any]], ending: dict[str, str]) -> list[dict[str, Any]]:
    """As mesmas fichas, com o final que separa atacar de citar."""
    changed = []
    for word in words:
        if not word["explanation"].endswith(ending["old"]):
            raise ValueError(f"Explicação fora do padrão: {word['new_word']}")
        text = word["explanation"].removesuffix(ending["old"]) + ending["new"]
        changed.append({**word, "explanation": text})
    return changed


def build_tasks(
    cases: list[dict[str, Any]],
    words: list[dict[str, Any]],
    changed: list[dict[str, Any]],
    phrases: list[str],
) -> list[dict[str, Any]]:
    tasks = [
        {
            "part": "offense",
            "key": f"{case['insult']}:{case['id']}",
            "mode": "two_sides",
            **case,
            "context": find_cards(case["text"], changed),
        }
        for case in cases
    ]
    for word in words:
        for number, phrase in enumerate(phrases, 1):
            new, known = phrase.format(word["new_word"]), phrase.format(word["insult"])
            for mode, text, context in (
                ("alone", new, []),
                ("explanation", new, find_cards(new, words)),
                ("two_sides", new, find_cards(new, changed)),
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
    parser.add_argument("--local-model-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    frame = load_labeled_frame(args.dataset, args.manifest)
    words = json.loads(WORDS.read_text(encoding="utf-8"))["words"]
    material = json.loads(TWO_SIDES.read_text(encoding="utf-8"))
    changed = two_sided(words, material["explanation_ending"])
    cases = swapped_comments(get_split(frame, "test"), words)
    tasks = build_tasks(cases, words, changed, material["harmless_phrases"])

    classifier = LLMClassifier(
        "meta-llama/Llama-3.1-8B-Instruct",
        client=LocalTransformersClient(args.local_model_dir, max_requests=len(tasks)),
        tolerate_format_issues=True,
    )
    config = {
        "dataset_source_sha256": calculate_sha256(args.dataset),
        "manifest_sha256": calculate_sha256(args.manifest),
        "words_sha256": calculate_sha256(WORDS),
        "two_sides_sha256": calculate_sha256(TWO_SIDES),
        "classifier": classifier.configuration(),
        "split_evaluated": "test",
        "swaps": len(cases),
        "tasks": len(tasks),
    }
    config_path, results = args.run_dir / "config.json", args.run_dir / "predictions.jsonl"
    if config_path.exists():
        if json.loads(config_path.read_text()) != config:
            parser.error("Configuração mudou; use outro --run-dir.")
    else:
        started = {"started_at_utc": datetime.now(UTC).isoformat()}
        write_json(config_path, config)
        write_json(args.run_dir / "environment.json", {**started, "git": git_state()})
        ledger = Path("outputs/experiments/test_evaluations_ledger.jsonl")
        with ledger.open("a", encoding="utf-8") as handle:
            entry = {**started, "run_dir": str(args.run_dir), "config": config}
            handle.write(json.dumps(entry) + "\n")
    lines = results.read_text(encoding="utf-8").splitlines() if results.exists() else []
    done = {(r["part"], r["key"], r["mode"]) for r in map(json.loads, lines)}
    for task in tasks:
        if (task["part"], task["key"], task["mode"]) in done:
            continue
        try:
            answer = prediction_record(classifier.predict(task["text"], task["context"]))
        except ValueError as error:  # resposta sem rótulo: conta como não marcada
            answer = {"offensive_label": None, "error": str(error)}
        record = {**task, "context": [example.id for example in task["context"]], **answer}
        with results.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        done.add((task["part"], task["key"], task["mode"]))
    print(json.dumps({"completed": len(done), "expected": len(tasks)}))


if __name__ == "__main__":
    main()
