"""Gera planilha cega de revisão de sarcasmo da validação, sem alterar as originais.

Reúne candidatos sugeridos por IA, todos os itens já rotulados como sarcásticos e
controles sorteados entre os demais. A planilha não mostra rótulo anterior, sugestão
nem grupo; essas informações ficam em um arquivo-chave local, para uso só depois.
O rótulo final é sempre humano.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from rag_hatespeech_ptbr.data import get_split, load_labeled_frame
from rag_hatespeech_ptbr.experiments import load_sarcasm_labels, write_json
from rag_hatespeech_ptbr.sarcasm_pilot import ANNOTATION_COLUMNS, write_annotation_workbook

SEED = 45


def select_review(
    labels: dict[int, int], candidates: dict[str, list[int]], *, controls: int, seed: int = SEED
) -> pd.DataFrame:
    """Uma linha por item, embaralhada: id, grupo e rótulo anterior."""
    groups = {i: tier for tier, ids in candidates.items() for i in ids}
    if len(groups) != sum(map(len, candidates.values())) or not set(groups) <= set(labels):
        raise ValueError("Candidatos repetidos ou fora dos itens anotados.")
    for identifier, label in labels.items():
        if label == 1:
            groups.setdefault(identifier, "sarcastico_anterior")
    rest = pd.Series(sorted(set(labels) - set(groups)))
    groups.update(dict.fromkeys(rest.sample(controls, random_state=seed), "controle"))
    key = pd.DataFrame({"id": list(groups), "grupo": list(groups.values())}).sort_values("id")
    key["rotulo_anterior"] = key.id.map(labels)
    return key.sample(frac=1, random_state=seed).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--manifest", type=Path, default=Path("data/processed/split_manifest.csv"))
    parser.add_argument("--annotations", nargs="+", type=Path, required=True)
    parser.add_argument(
        "--candidates",
        type=Path,
        default=Path("outputs/tables/sarcasm_ai_candidates_validation.json"),
    )
    parser.add_argument("--controls", type=int, default=30)
    parser.add_argument(
        "--output", type=Path, default=Path("data/annotations/sarcasm_review.xlsx")
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error("A planilha de revisão já existe; não será sobrescrita.")
    validation = get_split(load_labeled_frame(args.dataset, args.manifest), "validation")
    labels, hashes = load_sarcasm_labels(args.annotations)
    if set(labels) != set(validation.id):
        parser.error("As anotações devem cobrir exatamente a validação.")
    key = select_review(
        labels, json.loads(args.candidates.read_text()), controls=args.controls
    )
    sheet = key[["id"]].merge(validation[["id", "comment"]], on="id", how="left")
    for column in ANNOTATION_COLUMNS:
        if column not in sheet:
            sheet[column] = "pending" if column == "review_status" else None
    write_annotation_workbook(sheet[ANNOTATION_COLUMNS], args.output)
    key.to_csv(args.output.with_name(args.output.stem + "_key.csv"), index=False)
    audit = {
        "split": "validation",
        "rows": len(key),
        "groups": key.grupo.value_counts().sort_index().to_dict(),
        "seed": SEED,
        "source_annotation_hashes": {Path(k).name: v for k, v in hashes.items()},
    }
    write_json(Path("outputs/tables/sarcasm_review_audit.json"), audit)
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
