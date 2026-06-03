"""Custom JSON agent trace formati (Langfuse'suz).

evaluate_agent_trace tool'u bu semayi kabul eder. Langfuse opsiyonu bilincli
olarak kapsam disi birakilmistir; ileride ayri bir adapter olarak eklenebilir.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError


class ToolCall(BaseModel):
    """Bir adim icinde yapilan tek bir arac cagrisi."""

    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    output: Any | None = None


class TraceStep(BaseModel):
    """Agent yurutmesindeki tek bir adim (model cevabi + opsiyonel arac cagrilari)."""

    role: Literal["user", "assistant", "tool", "system"] = "assistant"
    content: str = ""
    retrieved_contexts: list[str] = Field(default_factory=list)
    tool_calls: list[ToolCall] = Field(default_factory=list)


class AgentTrace(BaseModel):
    """Tum agent yurutmesini temsil eden custom JSON trace."""

    trace_id: str | None = None
    user_input: str
    final_response: str
    reference: str | None = None
    steps: list[TraceStep] = Field(default_factory=list)

    def all_contexts(self) -> list[str]:
        """Tum adimlardan toplanan retrieved context'ler (benzersiz, sirali)."""
        seen: set[str] = set()
        contexts: list[str] = []
        for step in self.steps:
            for ctx in step.retrieved_contexts:
                if ctx not in seen:
                    seen.add(ctx)
                    contexts.append(ctx)
        return contexts

    def tool_call_count(self) -> int:
        return sum(len(step.tool_calls) for step in self.steps)


class TraceValidationError(ValueError):
    """Gecersiz trace JSON'u verildiginde firlatilir."""


def parse_trace(trace_json: dict[str, Any]) -> AgentTrace:
    """Ham dict'i AgentTrace'e cevirir; gecersizse anlasilir hata firlatir."""
    try:
        return AgentTrace.model_validate(trace_json)
    except ValidationError as exc:
        raise TraceValidationError(f"Gecersiz agent trace formati: {exc.errors()}") from exc
