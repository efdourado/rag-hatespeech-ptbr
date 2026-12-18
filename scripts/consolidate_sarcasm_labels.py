"""Consolida os rótulos humanos de sarcasmo: originais < revisão < desempate.

Cada etapa posterior substitui a anterior só nos itens que julgou. Grava uma nova
planilha local; as originais nunca são alteradas. O relatório não contém textos.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from rag_hatespeech_ptbr.experiments import load_sarcasm_labels, write_json
from rag_hatespeech_ptbr.sarcasm_pilot import load_annotation_workbook, write_annotation_workbook


def consolidate(stages: list[dict[int, int]]) -> dict[int, int]:
    final = dict(stages[0])
    for stage in stages[1:]:
        if not set(stage) <= set(final):
            raise ValueError("Revisão contém itens fora da anotação original.")
        final.update(stage)
    return final


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", nargs="+", type=Path, required=True)
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--adjudication", type=Path, required=True)
    parser.add_argument(
        "--output", type=Path, default=Path("data/annotations/sarcasm_validation_final.xlsx")
    )
    args = parser.parse_args()
    loaded = [
        load_sarcasm_labels(paths)
        for paths in (args.original, [args.review], [args.adjudication])
    ]
    final = consolidate([labels for labels, _ in loaded])
    table = pd.concat([load_annotation_workbook(p) for p in args.original], ignore_index=True)
    table["human_sarcasm_label"] = table.id.astype(int).map(final)
    table["review_status"] = "reviewed"
    write_annotation_workbook(table, args.output)
    counts = pd.Series(final).value_counts()
    report = {
        "split": "validation",
        "labels": {str(label): int(counts.get(label, 0)) for label in (0, 1, 2)},
        "reviewed_rows": len(loaded[1][0]),
        "adjudicated_rows": len(loaded[2][0]),
        "source_hashes": {Path(k).name: v for _, h in loaded for k, v in h.items()},
    }
    write_json(Path("outputs/tables/sarcasm_validation_final.json"), report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
