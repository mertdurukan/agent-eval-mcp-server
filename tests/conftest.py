"""Shared pytest fixtures.

All fixtures here keep tests fully offline: no real OpenAI/RAGAS calls are made.
"""

from __future__ import annotations

import sys
import types
from collections.abc import Iterator

import pytest

from agent_eval_mcp import ragas_core


@pytest.fixture
def api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """Set a dummy OPENAI_API_KEY so key checks pass without a real key."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-dummy")


@pytest.fixture
def no_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ensure OPENAI_API_KEY is absent to exercise the missing-key branch."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)


class _FakeRow:
    def __init__(self, data: dict[str, object]) -> None:
        self._data = data

    def items(self) -> object:
        return self._data.items()


class _FakeIloc:
    def __init__(self, row: _FakeRow) -> None:
        self._row = row

    def __getitem__(self, index: int) -> _FakeRow:
        return self._row


class _FakePandas:
    def __init__(self, data: dict[str, object]) -> None:
        self.iloc = _FakeIloc(_FakeRow(data))


class _FakeResult:
    def __init__(self, data: dict[str, object]) -> None:
        self._data = data

    def to_pandas(self) -> _FakePandas:
        return _FakePandas(self._data)


class _FakeDataset:
    def __init__(self, rows: list[dict[str, object]]) -> None:
        self.rows = rows

    @classmethod
    def from_list(cls, rows: list[dict[str, object]]) -> _FakeDataset:
        return cls(rows)


class _Metric:
    name = "metric"

    def __init__(self, *args: object, **kwargs: object) -> None:
        pass


@pytest.fixture
def fake_ragas_modules(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Inject lightweight fake `ragas` modules so heavy deps are never imported.

    The real `_get_llm` / `_get_embeddings` are left intact, so the API-key
    check still runs.
    """

    class Faithfulness(_Metric):
        name = "faithfulness"

    class ResponseRelevancy(_Metric):
        name = "answer_relevancy"

    class LLMContextPrecisionWithReference(_Metric):
        name = "llm_context_precision_with_reference"

    class LLMContextRecall(_Metric):
        name = "context_recall"

    def evaluate(
        dataset: _FakeDataset,
        metrics: list[_Metric],
        llm: object,
        embeddings: object,
    ) -> _FakeResult:
        data: dict[str, object] = dict(dataset.rows[0])
        for metric in metrics:
            data[metric.name] = 0.9
        data["explanation"] = "not-a-number"
        return _FakeResult(data)

    ragas_mod = types.ModuleType("ragas")
    ragas_mod.EvaluationDataset = _FakeDataset  # type: ignore[attr-defined]
    ragas_mod.evaluate = evaluate  # type: ignore[attr-defined]

    metrics_mod = types.ModuleType("ragas.metrics")
    metrics_mod.Faithfulness = Faithfulness  # type: ignore[attr-defined]
    metrics_mod.ResponseRelevancy = ResponseRelevancy  # type: ignore[attr-defined]
    metrics_mod.LLMContextPrecisionWithReference = (  # type: ignore[attr-defined]
        LLMContextPrecisionWithReference
    )
    metrics_mod.LLMContextRecall = LLMContextRecall  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "ragas", ragas_mod)
    monkeypatch.setitem(sys.modules, "ragas.metrics", metrics_mod)
    yield


@pytest.fixture
def fake_ragas(fake_ragas_modules: None, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Fake `ragas` modules plus stubbed LLM/embeddings for scoring tests."""
    monkeypatch.setattr(ragas_core, "_get_llm", lambda *a, **k: object())
    monkeypatch.setattr(ragas_core, "_get_embeddings", lambda *a, **k: object())
    yield
