"""Experimento 2 (ironia, MultiPICo) com o LLM local; validação por padrão."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from rag_hatespeech_ptbr.irony import CONDITIONS, load_split_items, run_irony
from rag_hatespeech_ptbr.local_llm import LocalTransformersClient
from rag_hatespeech_ptbr.retrieval import E5_MODEL, LocalSemanticEmbedder
from rag_hatespeech_ptbr.splits import calculate_sha256


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument(
        "--manifest", type=Path, default=Path("data/processed/multipico_split_manifest.csv")
    )
    parser.add_argument("--local-model-dir", type=Path, required=True)
    parser.add_argument("--model", required=True, help="nome do modelo a registrar")
    parser.add_argument("--conditions", nargs="+", choices=CONDITIONS, required=True)
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--confirm-final-test-run", action="store_true")
    parser.add_argument("--limit", type=int, default=0, help="0 = conjunto completo")
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    # Reduz fragmentação da VRAM; precisa valer antes de o torch iniciar a GPU.
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    if args.split == "test" and not args.confirm_final_test_run:
        parser.error("Teste exige --confirm-final-test-run; calibre somente na validação.")
    use_rag = any(CONDITIONS[c][0] for c in args.conditions)
    if use_rag and not args.top_k:
        parser.error("Condições com RAG exigem --top-k.")
    summary = run_irony(
        load_split_items(args.dataset, args.manifest),
        LocalTransformersClient(args.local_model_dir, max_requests=10_000),
        args.model,
        split=args.split,
        conditions=args.conditions,
        run_dir=args.run_dir,
        provenance={
            "dataset_source_sha256": calculate_sha256(args.dataset),
            "manifest_sha256": calculate_sha256(args.manifest),
        },
        top_k=args.top_k,
        embedder=LocalSemanticEmbedder(E5_MODEL) if use_rag else None,
        limit=args.limit,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
