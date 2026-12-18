import json

import numpy as np
import pandas as pd
import pytest

from rag_hatespeech_ptbr import irony
from rag_hatespeech_ptbr.irony import build_messages, nearest, parse_label, run_irony
from rag_hatespeech_ptbr.openrouter import APIResult

BIG = 18445802845967772085  # maior que int64


IDENTITY = {"backend": "fake"}


class FakeClient:
    identity = IDENTITY

    def __init__(self, fail_after=None):
        self.calls, self.bodies, self.fail_after = [], [], fail_after

    def post(self, endpoint, body):
        if len(self.calls) == self.fail_after:
            raise RuntimeError("interrompido")
        self.bodies.append(json.loads(body["messages"][1]["content"]))
        self.calls.append({"latency_seconds": 0.1})
        content = json.dumps({"irony_label": 1, "justification": "x"})
        return APIResult(
            {"choices": [{"message": {"content": content}}], "usage": {"prompt_tokens": 9}}, 0.1
        )


class FakeEmbedder:
    identity = IDENTITY

    def embed(self, texts):
        vectors = np.array([[len(t), 1.0] for t in texts])
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


@pytest.fixture
def items():
    return pd.DataFrame(
        {
            "id": [str(BIG - i) for i in range(8)],
            "post_id": range(8),
            "post": [f"postagem {i}" for i in range(8)],
            "reply": ["r" * (i + 1) for i in range(8)],
            "irony_label": [0, 1] * 4,
            "split": ["train"] * 5 + ["validation"] * 2 + ["test"],
        }
    )


def run(items, client, path, **kwargs):
    defaults = {"split": "validation", "conditions": list(irony.CONDITIONS), "top_k": 2}
    return run_irony(
        items,
        client,
        "m",
        run_dir=path,
        provenance={},
        embedder=FakeEmbedder(),
        **{**defaults, **kwargs},
    )


def test_conditions_control_post_and_examples(items, tmp_path):
    client = FakeClient()
    assert run(items, client, tmp_path / "r")["predictions"] == 8
    for body, (rag, with_post) in zip(client.bodies, irony.CONDITIONS.values()):
        assert ("post" in body) == with_post
        assert len(body["training_examples"]) == (2 if rag else 0)
        assert all(("post" in e) == with_post for e in body["training_examples"])
    records = [json.loads(x) for x in (tmp_path / "r/predictions.jsonl").read_text().splitlines()]
    train = set(items.loc[items.split.eq("train"), "id"])
    assert all(set(r["retrieved_ids"]) <= train for r in records)
    assert {r["id"] for r in records} == set(items.loc[items.split.eq("validation"), "id"])


def test_resume_repeats_nothing_and_rejects_changes(items, tmp_path):
    with pytest.raises(RuntimeError):
        run(items, FakeClient(fail_after=3), tmp_path / "r")
    client = FakeClient()
    assert run(items, client, tmp_path / "r")["predictions"] == 8
    assert len(client.calls) == 5
    with pytest.raises(ValueError, match="Configuração mudou"):
        run(items, FakeClient(), tmp_path / "r", top_k=3)


def test_test_split_is_logged_and_never_partial(items, tmp_path, monkeypatch):
    monkeypatch.setattr(irony, "LEDGER", tmp_path / "ledger.jsonl")
    with pytest.raises(ValueError):
        run(items, FakeClient(), tmp_path / "a", split="test", limit=1)
    assert not (tmp_path / "ledger.jsonl").exists()
    run(items, FakeClient(), tmp_path / "b", split="test")
    assert len((tmp_path / "ledger.jsonl").read_text().splitlines()) == 1


def test_parse_label_keeps_truncated_label_but_never_guesses():
    assert parse_label('{"irony_label": 1, "justification": "cor')[0::2] == (
        1,
        ["truncated_or_invalid_json"],
    )
    for bad in ("", "{}", '{"irony_label": 2, "justification": "x"}'):
        with pytest.raises(ValueError):
            parse_label(bad)


def test_nearest_and_messages():
    base = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
    assert nearest(base, np.array([[1.0, 0.0]]), 2).tolist() == [[0, 2]]
    assert "post" not in json.loads(build_messages("s", "r", None, [])[1]["content"])


def test_only_examples_are_shortened(items, tmp_path):
    items["reply"] = items.reply + "z" * 1000
    client = FakeClient()
    run(items, client, tmp_path / "r", conditions=["rag_post"])
    for body in client.bodies:
        assert len(body["reply"]) > 1000
        assert all(len(e["reply"]) == irony.EXAMPLE_MAX_CHARS for e in body["training_examples"])
