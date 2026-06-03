"""Tests for the custom agent trace schema (no LLM involved)."""

from __future__ import annotations

import pytest

from agent_eval_mcp.trace_schema import (
    AgentTrace,
    TraceValidationError,
    parse_trace,
)


def _valid_trace() -> dict[str, object]:
    return {
        "trace_id": "abc-123",
        "user_input": "When was the first Super Bowl?",
        "final_response": "January 15, 1967.",
        "reference": "The first Super Bowl was on January 15, 1967.",
        "steps": [
            {
                "role": "assistant",
                "content": "Let me search.",
                "retrieved_contexts": ["ctx-a", "ctx-b"],
                "tool_calls": [{"name": "search", "arguments": {"q": "super bowl"}}],
            },
            {
                "role": "assistant",
                "content": "Found it.",
                "retrieved_contexts": ["ctx-b", "ctx-c"],
                "tool_calls": [
                    {"name": "lookup", "arguments": {}},
                    {"name": "format", "arguments": {}},
                ],
            },
        ],
    }


def test_parse_trace_valid() -> None:
    trace = parse_trace(_valid_trace())
    assert isinstance(trace, AgentTrace)
    assert trace.trace_id == "abc-123"
    assert trace.user_input == "When was the first Super Bowl?"
    assert len(trace.steps) == 2


def test_parse_trace_invalid_raises() -> None:
    with pytest.raises(TraceValidationError):
        parse_trace({"final_response": "missing user_input"})


def test_all_contexts_dedup_preserves_order() -> None:
    trace = parse_trace(_valid_trace())
    assert trace.all_contexts() == ["ctx-a", "ctx-b", "ctx-c"]


def test_tool_call_count() -> None:
    trace = parse_trace(_valid_trace())
    assert trace.tool_call_count() == 3
