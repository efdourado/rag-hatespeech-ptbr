"""Controle do RAG: o mesmo LLM com exemplos sorteados do treino no lugar dos parecidos.

Grava só as respostas, sem calcular métricas. Retomável: continua de onde parou.
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from rag_hatespeech_ptbr.data import get_split, load_labeled_frame
from rag_hatespeech_ptbr.experiments import dependency_versions, git_state, write_json
from rag_hatespeech_ptbr.llm import LLMClassifier, prediction_record
from rag_hatespeech_ptbr.local_llm import LocalTransformersClient
from rag_hatespeech_ptbr.retrieval import RetrievedExample
from rag_hatespeech_ptbr.splits import calculate_sha256

SEED, TOP_K, MODE = 46, 5, "random_examples"


def draw_examples(train: pd.DataFrame, identifier: int) -> list[RetrievedExample]:
    """Cinco itens do treino, com rationales; o sorteio depende só do id avaliado."""
    if not train.split.eq("train").all():
        raise ValueError("Exemplos devem vir somente do treino.")
    examples = []
    for row in train.sample(n=TOP_K, random_state=identifier + SEED).itertuples():
        columns = (row.rationales_annotator1, row.rationales_annotator2)
        rationales = [str(text) for text in columns if isinstance(text, str) and text.strip()]
        examples.append(
            RetrievedExample(
                int(row.id),
                str(row.comment),
                int(row.offensive_label),
                list(dict.fromkeys(rationales)),
                0.0,
            )
        )
    return examples


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--manifest", type=Path, default=Path("data/processed/split_manifest.csv"))
    parser.add_argument("--local-model-dir", type=Path, required=True)
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--confirm-final-test-run", action="store_true")
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.split == "test" and not args.confirm_final_test_run:
        parser.error("Teste exige --confirm-final-test-run.")
    frame = load_labeled_frame(args.dataset, args.manifest)
    train = get_split(frame, "train")
    evaluation = get_split(frame, args.split).sort_values("id")
    classifier = LLMClassifier(
        "meta-llama/Llama-3.1-8B-Instruct",
        client=LocalTransformersClient(args.local_model_dir, max_requests=len(evaluation)),
        tolerate_format_issues=True,
    )
    config = {
        "dataset_source_sha256": calculate_sha256(args.dataset),
        "manifest_sha256": calculate_sha256(args.manifest),
        "classifier": classifier.configuration(),
        "modes": [MODE],
        "top_k": TOP_K,
        "seed": SEED,
        "split_evaluated": args.split,
        "eval_ids": evaluation.id.astype(int).tolist(),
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
        if args.split == "test":
            ledger = Path("outputs/experiments/test_evaluations_ledger.jsonl")
            entry = {**started, "run_dir": str(args.run_dir), "config": config}
            with ledger.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(entry) + "\n")
    lines = results.read_text().splitlines() if results.exists() else []
    done = {json.loads(line)["id"] for line in lines}
    for row in evaluation.itertuples():
        identifier = int(row.id)
        if identifier in done:
            continue
        examples = draw_examples(train, identifier)
        record = {
            "id": identifier,
            "mode": MODE,
            "y_true": int(row.offensive_label),
            **prediction_record(classifier.predict(str(row.comment), examples)),
            "retrieved": [{"id": example.id, "score": None} for example in examples],
        }
        with results.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        done.add(identifier)
    print(json.dumps({"completed": len(done), "expected": len(evaluation)}))


if __name__ == "__main__":
    main()
