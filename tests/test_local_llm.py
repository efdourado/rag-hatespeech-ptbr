import json

import pytest

from rag_hatespeech_ptbr.llm import LLMClassifier, parse_prediction_tolerant
from rag_hatespeech_ptbr.local_llm import LocalTransformersClient
from rag_hatespeech_ptbr.openrouter import APIResult


def content(**changes):
    value = {
        "offensive_label": 1,
        "justification": "Insulto.",
        "evidence": ["idiota", "inventado"],
        "retrieved_example_ids": [2, 2, 99],
    }
    value.update(changes)
    return json.dumps(value)


def test_tolerant_parser_keeps_label_and_records_discarded_fields():
    result = parse_prediction_tolerant(content(), "seu idiota", {2})
    assert result.offensive_label == 1
    assert result.evidence == ["idiota"]
    assert result.retrieved_example_ids == [2]
    assert result.format_issues == ["non_literal_evidence", "invalid_example_ids"]


def test_tolerant_parser_recovers_only_an_explicit_label_from_truncation():
    result = parse_prediction_tolerant('{"offensive_label": 0, "justification": "o com', "x", set())
    assert result.offensive_label == 0
    assert result.format_issues == ["truncated_or_invalid_json"]
    for bad in ("", "é ofensivo: 1", '{"offensive_label": '):
        with pytest.raises(ValueError):
            parse_prediction_tolerant(bad, "x", set())
    with pytest.raises(ValueError):
        parse_prediction_tolerant(content(offensive_label=2), "x", set())


def test_local_client_rejects_missing_weights_and_sampling(tmp_path):
    with pytest.raises(ValueError, match="config.json"):
        LocalTransformersClient(tmp_path)
    (tmp_path / "config.json").write_text("{}")
    client = LocalTransformersClient(tmp_path)
    with pytest.raises(ValueError, match="determinística"):
        client.post("chat/completions", {"model": "m", "temperature": 1})
    with pytest.raises(ValueError, match="Endpoint"):
        client.post("embeddings", {"model": "m"})


def test_truncated_response_is_error_unless_tolerance_is_explicit():
    class Fake:
        def post(self, endpoint, body):
            return APIResult(
                {
                    "choices": [
                        {
                            "finish_reason": "length",
                            "message": {"content": '{"offensive_label": 1, "just'},
                        }
                    ]
                },
                0.0,
            )

    with pytest.raises(ValueError, match="truncada"):
        LLMClassifier("m", client=Fake()).predict("x", [])
    tolerant = LLMClassifier("m", client=Fake(), tolerate_format_issues=True)
    assert tolerant.predict("x", []).offensive_label == 1
