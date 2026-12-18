"""Experimento 2: ironia no MultiPICo, com e sem postagem original e com e sem RAG.

Módulo separado para não alterar o código congelado do Experimento 1. Os IDs do
MultiPICo são inteiros de 64 bits sem sinal e são tratados sempre como texto.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from rag_hatespeech_ptbr.experiments import dependency_versions, git_state, write_json
from rag_hatespeech_ptbr.multipico import load_items
from rag_hatespeech_ptbr.splits import calculate_sha256

PROMPT_PATH = Path(__file__).resolve().parents[2] / "prompts/irony_system_v1.txt"
LEDGER = Path("outputs/experiments/test_evaluations_ledger.jsonl")
# condição: (usa RAG, usa postagem)
CONDITIONS = {
    "baseline_post": (False, True),
    "rag_post": (True, True),
    "baseline_nopost": (False, False),
    "rag_nopost": (True, False),
}
MAX_TOKENS = 256
# Só os exemplos são cortados: sem isso, 10 exemplos longos não cabem em 6 GB de VRAM.
EXAMPLE_MAX_CHARS = 300
OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "irony_label": {"type": "integer", "enum": [0, 1]},
        "justification": {"type": "string"},
    },
    "required": ["irony_label", "justification"],
    "additionalProperties": False,
}


def load_split_items(dataset: Path, manifest: Path, *, verify_hash: bool = True) -> pd.DataFrame:
    items = load_items(dataset, verify_hash=verify_hash)
    splits = pd.read_csv(manifest).set_index("reply_id").split
    if set(splits.index) != set(items.reply_id) or splits.index.duplicated().any():
        raise ValueError("Manifesto e MultiPICo têm itens diferentes.")
    items["split"] = items.reply_id.map(splits)
    items["id"] = items.reply_id.astype(str)
    items = items.loc[items.split.ne("excluded")].reset_index(drop=True)
    items["irony_label"] = items.irony_label.astype(int)  # falha se algum empate restou
    train, evaluated = (items.loc[m] for m in (items.split.eq("train"), items.split.ne("train")))
    if set(train.post_id) & set(evaluated.post_id):
        raise ValueError("Postagem presente na base de recuperação e na avaliação.")
    return items


def search_text(reply: str, post: str | None) -> str:
    """A resposta vem primeiro: se houver truncamento, perde-se o fim da postagem."""
    return reply if post is None else f"{reply}\nPostagem: {post}"


def nearest(train_vectors: np.ndarray, query_vectors: np.ndarray, top_k: int) -> np.ndarray:
    """Posições dos vizinhos por cosseno (vetores já normalizados); empate pela posição."""
    if not 1 <= top_k <= len(train_vectors):
        raise ValueError("top_k fora do tamanho da base.")
    return np.argsort(-(query_vectors @ train_vectors.T), axis=1, kind="stable")[:, :top_k]


def build_messages(
    system: str, reply: str, post: str | None, examples: list[dict[str, Any]]
) -> list[dict[str, str]]:
    content: dict[str, Any] = {} if post is None else {"post": post}
    content.update(reply=reply, training_examples=examples)
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(content, ensure_ascii=False)},
    ]


def parse_label(content: str) -> tuple[int, str, list[str]]:
    """Rótulo, justificativa e problemas de formato; sem rótulo legível, erro."""
    try:
        obj = json.loads(content)
    except (TypeError, ValueError):
        match = re.match(r'\s*\{\s*"irony_label"\s*:\s*([01])\s*,', content or "")
        if match is None:
            raise ValueError("Resposta sem rótulo legível.") from None
        return int(match[1]), "", ["truncated_or_invalid_json"]
    if not isinstance(obj, dict) or type(obj.get("irony_label")) is not int:
        raise ValueError("Resposta sem rótulo legível.")
    if obj["irony_label"] not in (0, 1):
        raise ValueError("irony_label deve ser 0 ou 1.")
    justification = obj.get("justification")
    if not isinstance(justification, str) or not justification.strip():
        return obj["irony_label"], "", ["empty_justification"]
    return obj["irony_label"], justification, []


def run_irony(
    items: pd.DataFrame,
    client: Any,
    model: str,
    *,
    split: str,
    conditions: list[str],
    run_dir: Path,
    provenance: dict[str, str],
    top_k: int | None = None,
    embedder: Any = None,
    limit: int = 0,
) -> dict[str, Any]:
    """Executa ou retoma; cada predição é gravada assim que fica pronta."""
    if not conditions or len(set(conditions)) != len(conditions) or set(conditions) - {*CONDITIONS}:
        raise ValueError("Condições inválidas ou repetidas.")
    if split not in ("validation", "test") or (split == "test" and limit):
        raise ValueError("Use a validação, ou o teste completo.")
    use_rag = any(CONDITIONS[c][0] for c in conditions)
    if use_rag and (embedder is None or not top_k):
        raise ValueError("RAG exige embedder e top_k.")
    system = PROMPT_PATH.read_text(encoding="utf-8")
    evaluation = items.loc[items.split.eq(split)].sort_values("id").sample(frac=1, random_state=42)
    if limit:
        evaluation = evaluation.head(limit)
    train = items.loc[items.split.eq("train")].sort_values("id")
    here = Path(__file__)
    config = {
        **provenance,
        "task": "irony_multipico",
        "model": model,
        "provider": client.identity,
        "max_tokens": MAX_TOKENS,
        "example_max_chars": EXAMPLE_MAX_CHARS,
        "prompt_sha256": hashlib.sha256(system.encode()).hexdigest(),
        "output_schema": OUTPUT_SCHEMA,
        "conditions": conditions,
        "top_k": top_k if use_rag else None,
        "embedding": embedder.identity if use_rag else None,
        "split_evaluated": split,
        "eval_ids": evaluation.id.tolist(),
        "source_hashes": {
            name: calculate_sha256(here.with_name(name))
            for name in ("irony.py", "multipico.py", "local_llm.py", "retrieval.py")
        },
        "dependency_versions": dependency_versions(),
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    config_path, results_path = run_dir / "config.json", run_dir / "predictions.jsonl"
    if config_path.exists():
        if json.loads(config_path.read_text()) != config:
            raise ValueError("Configuração mudou; use um novo --run-dir para outra execução.")
    elif any(run_dir.iterdir()):
        raise ValueError("Diretório de execução não vazio e sem configuração.")
    else:
        write_json(config_path, config)
        write_json(
            run_dir / "environment.json",
            {"started_at_utc": datetime.now(UTC).isoformat(), "git": git_state()},
        )
    done: set[tuple[str, str]] = set()
    if results_path.exists():
        for line in results_path.read_text().splitlines():
            record = json.loads(line)
            key = (record["id"], record["condition"])
            if key in done or key[0] not in config["eval_ids"] or key[1] not in conditions:
                raise ValueError("Predições repetidas ou inesperadas no arquivo.")
            done.add(key)
    if split == "test" and not done:
        LEDGER.parent.mkdir(parents=True, exist_ok=True)
        with LEDGER.open("a", encoding="utf-8") as handle:
            entry = {
                "started_at_utc": datetime.now(UTC).isoformat(),
                "run_dir": str(run_dir),
                "config": config,
            }
            handle.write(json.dumps(entry) + "\n")

    neighbors: dict[bool, np.ndarray] = {}
    for with_post in {CONDITIONS[c][1] for c in conditions if CONDITIONS[c][0]}:
        vectors = [
            embedder.embed(
                [
                    search_text(r.reply, r.post if with_post else None)
                    for r in part.itertuples(index=False)
                ]
            )
            for part in (train, evaluation)
        ]
        assert top_k is not None
        neighbors[with_post] = nearest(vectors[0], vectors[1], top_k)

    for number, row in enumerate(evaluation.itertuples(index=False)):
        for condition in conditions:
            if (row.id, condition) in done:
                continue
            rag, with_post = CONDITIONS[condition]
            hits = train.iloc[neighbors[with_post][number]] if rag else train.iloc[:0]
            examples = [
                {
                    **({"post": h.post[:EXAMPLE_MAX_CHARS]} if with_post else {}),
                    "reply": h.reply[:EXAMPLE_MAX_CHARS],
                    "irony_label": int(h.irony_label),
                }
                for h in hits.itertuples(index=False)
            ]
            payload = client.post(
                "chat/completions",
                {
                    "model": model,
                    "messages": build_messages(
                        system, row.reply, row.post if with_post else None, examples
                    ),
                    "temperature": 0,
                    "max_tokens": MAX_TOKENS,
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {"name": "irony", "strict": True, "schema": OUTPUT_SCHEMA},
                    },
                },
            ).payload
            label, justification, issues = parse_label(payload["choices"][0]["message"]["content"])
            record = {
                "id": row.id,
                "condition": condition,
                "y_true": int(row.irony_label),
                "irony_label": label,
                "justification": justification,
                "format_issues": issues,
                "retrieved_ids": hits.id.tolist(),
                "latency_seconds": client.calls[-1]["latency_seconds"],
                "prompt_tokens": payload["usage"]["prompt_tokens"],
            }
            with results_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            done.add((row.id, condition))
    summary = {
        "status": "complete",
        "split": split,
        "limited": bool(limit),
        "predictions": len(done),
        "finished_at_utc": datetime.now(UTC).isoformat(),
    }
    write_json(run_dir / "summary.json", summary)
    return summary
