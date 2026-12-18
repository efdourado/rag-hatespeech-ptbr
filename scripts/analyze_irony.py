"""Analisa execuções completas de ironia: métricas, diferenças pareadas e sensibilidade.

Cada `--run nome=diretório` fornece as condições daquela execução; o nome distingue,
por exemplo, o RAG com k = 3 do RAG com k = 5. A saída não contém textos nem IDs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from rag_hatespeech_ptbr.analysis import compare_pair, describe
from rag_hatespeech_ptbr.experiments import write_json
from rag_hatespeech_ptbr.irony import load_split_items
from rag_hatespeech_ptbr.splits import calculate_sha256

HIGH_AGREEMENT = 0.75
# Só estes campos podem mudar entre execuções comparadas.
MAY_DIFFER = {"conditions", "top_k", "embedding"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument(
        "--manifest", type=Path, default=Path("data/processed/multipico_split_manifest.csv")
    )
    parser.add_argument("--run", action="append", required=True, metavar="NOME=DIR")
    parser.add_argument(
        "--pair", action="append", default=[], metavar="REFERÊNCIA:CANDIDATO", help="colunas"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    columns, runs, issues, shared = {}, {}, {}, None
    for item in args.run:
        name, directory = item.split("=", 1)
        run = Path(directory)
        config = json.loads((run / "config.json").read_text())
        fixed = {k: v for k, v in config.items() if k not in MAY_DIFFER}
        if shared is not None and fixed != shared:
            parser.error(f"{run} usa outro modelo, prompt, código ou conjunto de itens.")
        shared = fixed
        records = [json.loads(x) for x in (run / "predictions.jsonl").read_text().splitlines()]
        for condition in config["conditions"]:
            part = {r["id"]: r for r in records if r["condition"] == condition}
            if set(part) != set(config["eval_ids"]):
                parser.error(f"{run}: condição {condition} incompleta.")
            column = f"{name}.{condition}"
            columns[column] = pd.Series({i: r["irony_label"] for i, r in part.items()})
            issues[column] = sum(bool(r["format_issues"]) for r in part.values())
        runs[name] = {
            "top_k": config["top_k"],
            "predictions_sha256": calculate_sha256(run / "predictions.jsonl"),
        }
    assert shared is not None
    items = load_split_items(args.dataset, args.manifest).set_index("id").loc[shared["eval_ids"]]
    if not items.split.eq(shared["split_evaluated"]).all():
        parser.error("Itens avaliados fora da partição registrada.")
    table = pd.DataFrame(columns).loc[items.index]
    agreement = items.irony_share.where(items.irony_share > 0.5, 1 - items.irony_share)

    def analyze(mask: pd.Series) -> dict:
        truth, posts = items.irony_label[mask].to_numpy(), items.post_id[mask].to_numpy()
        pairs = {}
        for pair in args.pair:
            reference, candidate = pair.split(":")
            result = compare_pair(
                truth,
                table.loc[mask, reference].to_numpy(),
                table.loc[mask, candidate].to_numpy(),
                posts,
            )
            result.pop("per_link_post")  # centenas de postagens com um ou dois itens
            pairs[f"{candidate} - {reference}"] = result
        return {
            "n_samples": int(mask.sum()),
            "n_ironic": int(truth.sum()),
            "always_ironic": describe(truth, truth * 0 + 1),
            "systems": {c: describe(truth, table.loc[mask, c].to_numpy()) for c in table},
            "comparisons": pairs,
        }

    result = {
        "split": shared["split_evaluated"],
        "model": shared["model"],
        "runs": runs,
        "format_issues": issues,
        "all": analyze(agreement > 0),
        "agreement_at_least_75": analyze(agreement >= HIGH_AGREEMENT),
    }
    write_json(args.output, result)
    for scope in ("all", "agreement_at_least_75"):
        part = result[scope]
        print(scope, part["n_samples"], "irônicos", part["n_ironic"])
        for name, m in {"sempre irônico": part["always_ironic"], **part["systems"]}.items():
            print(
                f"  {name:28} F1={m['positive_f1']:.4f} P={m['positive_precision']:.3f} "
                f"R={m['positive_recall']:.3f} macroF1={m['macro_f1']:.3f} {m['confusion_matrix']}"
            )
        for name, c in part["comparisons"].items():
            low, high = c["f1_difference_ci95"]
            print(f"  {name}: {c['f1_difference']:+.4f} [{low:+.4f}, {high:+.4f}]")


if __name__ == "__main__":
    main()
