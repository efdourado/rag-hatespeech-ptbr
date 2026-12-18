"""Analisa uma execução real completa: métricas, ICs por link_post e sensibilidade.

Inclui duas referências sem LLM: TF-IDF + regressão logística e voto majoritário
dos vizinhos recuperados (mostra quanto do ganho do RAG vem só do kNN).
A saída contém apenas agregados, sem textos nem IDs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from rag_hatespeech_ptbr.analysis import RESAMPLES, analyze
from rag_hatespeech_ptbr.baseline import train_baseline
from rag_hatespeech_ptbr.data import get_split, load_labeled_frame
from rag_hatespeech_ptbr.experiments import load_sarcasm_labels, write_json
from rag_hatespeech_ptbr.splits import calculate_sha256


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument(
        "--baseline-run-dir",
        type=Path,
        help="Execução com o modo baseline, se --run-dir não o contiver (mesmo LLM e prompt).",
    )
    parser.add_argument("--manifest", type=Path, default=Path("data/processed/split_manifest.csv"))
    parser.add_argument("--annotations", nargs="+", type=Path, default=[])
    parser.add_argument("--resamples", type=int, default=RESAMPLES)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    summary = json.loads((args.run_dir / "summary.json").read_text())
    if not summary["scientific_result"]:
        parser.error("Execução parcial ou simulada: não há resultado a analisar.")
    config = json.loads((args.run_dir / "config.json").read_text())
    frame = load_labeled_frame(args.dataset, args.manifest)
    records = pd.read_json(args.run_dir / "predictions.jsonl", lines=True)
    modes = config["modes"]
    table = records.pivot(index="id", columns="mode", values="offensive_label")
    if args.baseline_run_dir:
        if "baseline" in modes:
            parser.error("--run-dir já contém o modo baseline.")
        other = json.loads((args.baseline_run_dir / "config.json").read_text())
        for key in ("classifier", "split_evaluated", "dataset_source_sha256", "manifest_sha256"):
            if config[key] != other[key]:
                parser.error(f"As execuções diferem em {key}: comparação inválida.")
        # llm.py contém o prompt e o esquema de saída.
        if config["source_hashes"]["llm.py"] != other["source_hashes"]["llm.py"]:
            parser.error("As execuções usam prompts diferentes: comparação inválida.")
        extra = pd.read_json(args.baseline_run_dir / "predictions.jsonl", lines=True)
        extra = extra.loc[extra["mode"].eq("baseline")].set_index("id").offensive_label
        if set(extra.index) != set(table.index):
            parser.error("As execuções não avaliaram os mesmos itens.")
        table["baseline"] = extra
    items = get_split(frame, config["split_evaluated"]).set_index("id").loc[table.index]
    table["y_true"], table["link_post"] = items.offensive_label, items.link_post

    table["tfidf_logreg"] = train_baseline(get_split(frame, "train")).predict(items.comment)
    pairs = [("tfidf_logreg", mode) for mode in modes]
    if "baseline" in table:
        pairs = [("baseline", m) for m in modes if m != "baseline"] + pairs
    if {"rag", "rag_no_rationales"} <= set(modes):
        pairs.append(("rag_no_rationales", "rag"))
    if "rag" in modes:
        labels = frame.set_index("id").offensive_label
        rag = records.loc[records["mode"].eq("rag")].set_index("id").retrieved
        share = rag.map(lambda hits: sum(labels[h["id"]] for h in hits) / len(hits))
        table["knn_vote"] = (share > 0.5).astype(int).loc[table.index]
        pairs.append(("knn_vote", "rag"))
    sarcasm, hashes = load_sarcasm_labels(args.annotations)
    table["sarcasm"] = table.index.map(sarcasm)

    result = {
        "split": config["split_evaluated"],
        "model": config["classifier"]["model"],
        "top_k": config["top_k"],
        "run_dir": args.run_dir.as_posix(),
        "baseline_run_dir": args.baseline_run_dir and args.baseline_run_dir.as_posix(),
        "predictions_sha256": calculate_sha256(args.run_dir / "predictions.jsonl"),
        "annotation_hashes": {Path(k).name: v for k, v in hashes.items()},
        "format_issues": {m: summary["metrics"][m]["format_issues"] for m in modes},
        **analyze(table, pairs, resamples=args.resamples),
    }
    write_json(args.output, result)
    for name, metric in result["systems"].items():
        print(
            f"{name:20} F1={metric['positive_f1']:.4f} P={metric['positive_precision']:.4f} "
            f"R={metric['positive_recall']:.4f} macroF1={metric['macro_f1']:.4f} "
            f"acc={metric['accuracy']:.4f} {metric['confusion_matrix']}"
        )
    for name, c in result["comparisons"].items():
        low, high = c["f1_difference_ci95"]
        print(
            f"{name:36} dF1={c['f1_difference']:+.4f} IC95[{low:+.4f}, {high:+.4f}] "
            f"McNemar p={c['mcnemar_exact_p']:.3g}"
        )


if __name__ == "__main__":
    main()
