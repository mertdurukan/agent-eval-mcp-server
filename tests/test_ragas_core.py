"""Tests for the RAGAS wrapper, with all heavy deps mocked."""

from __future__ import annotations

import pytest

from agent_eval_mcp import ragas_core


def test_evaluate_sample_requires_api_key(no_api_key: None, fake_ragas_modules: None) -> None:
    ragas_core._get_llm.cache_clear()
    ragas_core._get_embeddings.cache_clear()
    with pytest.raises(ragas_core.MissingAPIKeyError):
        ragas_core.evaluate_sample("q", "a", ["c1"])


def test_generate_testset_requires_api_key(no_api_key: None) -> None:
    with pytest.raises(ragas_core.MissingAPIKeyError):
        ragas_core.generate_testset(["doc"], n=2)


def test_evaluate_sample_without_reference(api_key: None, fake_ragas: None) -> None:
    scores = ragas_core.evaluate_sample("q", "a", ["c1", "c2"])
    assert scores == {"faithfulness": 0.9, "answer_relevancy": 0.9}
    assert all(isinstance(v, float) for v in scores.values())


def test_evaluate_sample_with_reference_adds_metrics(api_key: None, fake_ragas: None) -> None:
    scores = ragas_core.evaluate_sample("q", "a", ["c1"], reference="ref")
    assert "llm_context_precision_with_reference" in scores
    assert "context_recall" in scores
    assert all(isinstance(v, float) for v in scores.values())


def test_evaluate_sample_filters_non_float_fields(api_key: None, fake_ragas: None) -> None:
    scores = ragas_core.evaluate_sample("q", "a", ["c1"])
    assert "user_input" not in scores
    assert "explanation" not in scores
