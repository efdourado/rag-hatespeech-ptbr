"""Cria o manifesto congelado do MultiPICo em português e uma auditoria sem textos."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from rag_hatespeech_ptbr.experiments import write_json
from rag_hatespeech_ptbr.multipico import SOURCE_REVISION, SPLIT_SEED, create_split, load_items
from rag_hatespeech_ptbr.splits import calculate_sha256


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source", type=Path, nargs="?",
        default=Path("data/raw/multipico/multipico_anonimized.csv"),
    )
    parser.add_argument(
        "--output", type=Path, default=Path("data/processed/multipico_split_manifest.csv")
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Manifesto já existe e está congelado.")
    items = create_split(load_items(args.source))
    items[["reply_id", "post_id", "variety", "split"]].to_csv(args.output, index=False)
    report = {
        "source_sha256": calculate_sha256(args.source),
        "source_revision": SOURCE_REVISION,
        "manifest_sha256": calculate_sha256(args.output),
        "seed": SPLIT_SEED,
        "splits": {
            name: {
                "items": len(part),
                "posts": int(part.post_id.nunique()),
                "ironic": int(part.irony_label.eq(1).sum()),
                "non_ironic": int(part.irony_label.eq(0).sum()),
                "tied": int(part.irony_label.isna().sum()),
                "by_variety": part.variety.value_counts().sort_index().to_dict(),
            }
            for name, part in items.groupby("split")
        },
        "split_by_source": pd.crosstab(items.split, items.source).to_dict("index"),
    }
    write_json(Path("outputs/tables/multipico_split_audit.json"), report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
