"""Prepara a planilha que separa ofensa aberta de ofensa escondida.

O padrão é o ensaio: 50 ofensas sorteadas da validação, para ajustar o guia.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from rag_hatespeech_ptbr.data import load_labeled_frame
from rag_hatespeech_ptbr.experiments import write_json
from rag_hatespeech_ptbr.hidden_offense import SEED, draw_batch, write_reading_sheet
from rag_hatespeech_ptbr.splits import calculate_sha256


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="HateBRXplain.csv bruto")
    parser.add_argument("hatebr", type=Path, help="HateBR.csv, para o nome do dono da publicação")
    parser.add_argument("--manifest", type=Path, default=Path("data/processed/split_manifest.csv"))
    parser.add_argument("--size", type=int, default=50)
    parser.add_argument(
        "--output", type=Path, default=Path("data/annotations/leitura_ofensas_ensaio.xlsx")
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error("A planilha já existe; não será sobrescrita.")
    frame = load_labeled_frame(args.dataset, args.manifest)
    batch = draw_batch(frame, "validation", args.size)
    owners = pd.read_csv(args.hatebr, usecols=["id", "account_post"]).set_index("id").account_post
    batch["post_de"] = batch.id.map(owners)
    write_reading_sheet(batch, args.output)
    audit = {
        "batch": args.output.stem,
        "split": "validation",
        "population": "comentários ofensivos",
        "seed": SEED,
        "ids": batch.id.tolist(),
        "hatebr_sha256": calculate_sha256(args.hatebr),
    }
    write_json(Path(f"outputs/tables/{args.output.stem}_audit.json"), audit)
    print(json.dumps({**audit, "ids": len(audit["ids"])}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
