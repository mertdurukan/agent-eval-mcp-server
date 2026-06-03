"""Smoke tests for the 5 MCP tools, with ragas_core fully mocked."""

from __future__ import annotations

from typing import Any

import pytest

from agent_eval_mcp import server


def _fake_scores(*args: Any, **kwargs: Any) -> dict[str, float]:
    return {"faithfulness": 0.9, "answer_relevancy": 0.8}


def test_evaluate_rag_ok(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(server.ragas_core, "evaluate_sample", _fake_scores)
    result = server.evaluate_rag("q", "a", ["c1"])
    assert result["ok"] is True
    assert result["scores"] == {"faithfulness": 0.9, "answer_relevancy": 0.8}
    assert result["used_reference"] is False


def test_evaluate_rag_missing_key(monkeypatch: pytest.MonkeyPatch) -> None:
    def _raise(*args: Any, **kwargs: Any) -> dict[str, float]:
        raise server.ragas_core.MissingAPIKeyError("no key")

    monkeypatch.setattr(server.ragas_core, "evaluate_sample", _raise)
    result = server.evaluate_rag("q", "a", ["c1"])
    assert result["ok"] is False
    assert "error" in result


def test_evaluate_agent_trace_ok(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(server.ragas_core, "evaluate_sample", _fake_scores)
    trace = {
        "trace_id": "t1",
        "user_input": "q",
        "final_response": "a",
        "steps": [
            {
                "role": "assistant",
                "content": "x",
                "retrieved_contexts": ["c1"],
                "tool_calls": [{"name": "search"}],
            }
        ],
    }
    result = server.evaluate_agent_trace(trace)
    assert result["ok"] is True
    assert result["summary"]["tool_call_count"] == 1
    assert result["summary"]["step_count"] == 1
    assert result["scores"] == {"faithfulness": 0.9, "answer_relevancy": 0.8}


def test_evaluate_agent_trace_invalid() -> None:
    result = server.evaluate_agent_trace({"final_response": "missing user_input"})
    assert result["ok"] is False
    assert "error" in result


def test_compare_models_picks_highest_average(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _by_answer(question: str, answer: str, *args: Any, **kwargs: Any) -> dict[str, float]:
        mapping = {
            "weak": {"faithfulness": 0.1, "answer_relevancy": 0.2},
            "strong": {"faithfulness": 0.9, "answer_relevancy": 0.95},
        }
        return mapping[answer]

    monkeypatch.setattr(server.ragas_core, "evaluate_sample", _by_answer)
    result = server.compare_models("q", {"model-a": "weak", "model-b": "strong"}, ["c1"])
    assert result["ok"] is True
    assert result["winner"] == "model-b"


def test_generate_golden_set_respects_n(monkeypatch: pytest.MonkeyPatch) -> None:
    def _gen(documents: list[str], n: int = 5) -> list[dict[str, Any]]:
        return [{"question": f"q{i}"} for i in range(n)]

    monkeypatch.setattr(server.ragas_core, "generate_testset", _gen)
    result = server.generate_golden_set(["doc1", "doc2"], n=3)
    assert result["ok"] is True
    assert result["count"] == 3
    assert len(result["samples"]) == 3


def test_generate_golden_set_missing_key(monkeypatch: pytest.MonkeyPatch) -> None:
    def _raise(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        raise server.ragas_core.MissingAPIKeyError("no key")

    monkeypatch.setattr(server.ragas_core, "generate_testset", _raise)
    result = server.generate_golden_set(["doc"], n=2)
    assert result["ok"] is False


def test_detect_eval_drift_detected() -> None:
    result = server.detect_eval_drift({"faithfulness": 0.9}, {"faithfulness": 0.7}, threshold=0.05)
    assert result["ok"] is True
    assert result["drift_detected"] is True
    assert "faithfulness" in result["drifted_metrics"]


def test_detect_eval_drift_not_detected() -> None:
    result = server.detect_eval_drift({"faithfulness": 0.9}, {"faithfulness": 0.88}, threshold=0.05)
    assert result["ok"] is True
    assert result["drift_detected"] is False
    assert result["drifted_metrics"] == []
