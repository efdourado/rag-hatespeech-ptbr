"""Aplica a regra do Experimento 3b: os enganos caem pela metade sem perder ofensas?"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from rag_hatespeech_ptbr.experiments import write_json
from rag_hatespeech_ptbr.splits import calculate_sha256

SEED, RESAMPLES = 42, 10_000


def analyze(new: pd.DataFrame, previous: pd.DataFrame) -> dict[str, Any]:
    """`previous` é o Experimento 3, de onde vêm as ofensas lidas com a explicação antiga."""
    new, previous = (
        t.assign(label=t.offensive_label.fillna(0).astype(int)) for t in (new, previous)
    )
    old = previous[previous.part.eq("offense") & previous["mode"].eq("explanation")]
    offense = new[new.part.eq("offense")].set_index("key").label
    if set(old.key) != set(offense.index):
        raise ValueError("As ofensas dos dois experimentos não são as mesmas.")
    harmless = new[new.part.eq("harmless")].pivot(
        index=["insult", "id"], columns="mode", values="label"
    )
    by_phrase = harmless.groupby("id").mean()
    gap = (by_phrase.two_sides - by_phrase.explanation).to_numpy()
    draws = np.random.default_rng(SEED).integers(0, len(gap), (RESAMPLES, len(gap)))
    before, after = float(old.label.mean()), float(offense.mean())
    marked = harmless.sum()
    halved = bool(marked.two_sides <= marked.explanation / 2)
    kept = before - after <= 0.06
    return {
        "offenses": {"swaps": len(offense), "explanation": before, "two_sides": after},
        "harmless": {"total": len(harmless), "marked": {k: int(v) for k, v in marked.items()}},
        "harmless_difference": {
            "two_sides - explanation": float(gap.mean()),
            "ci95_by_phrase": np.quantile(gap[draws].mean(axis=1), [0.025, 0.975]).tolist(),
        },
        "marked_by_phrase": {
            str(k): v for k, v in harmless.groupby("id").sum().to_dict("index").items()
        },
        "rule": {"mistakes_halved": halved, "offenses_kept": bool(kept), "works": halved and kept},
        "answers_without_label": int(new.offensive_label.isna().sum()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--previous-run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    paths = [path / "predictions.jsonl" for path in (args.run_dir, args.previous_run_dir)]
    expected = json.loads((args.run_dir / "config.json").read_text())["tasks"]
    new, previous = (pd.read_json(path, lines=True) for path in paths)
    if len(new) != expected:
        parser.error("Faltam respostas: rode o experimento até o fim.")
    result = {
        "predictions_sha256": {path.parent.name: calculate_sha256(path) for path in paths},
        **analyze(new, previous),
    }
    write_json(args.output, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
