"""agent-eval-mcp-server: 5 evaluation tool'unu stdio MCP uzerinden expose eder.

FastMCP burada izole edilmistir; MCP v2 (`McpServer`) gecisinde yalnizca bu
dosya degisir. RAGAS cagrilari `ragas_core` modulune delege edilir.
"""

from __future__ import annotations

from typing import Any

from mcp.server.fastmcp import FastMCP

from . import ragas_core
from .trace_schema import TraceValidationError, parse_trace

mcp = FastMCP("agent-eval")

DRIFT_THRESHOLD = 0.05


@mcp.tool()
def evaluate_rag(
    question: str,
    answer: str,
    contexts: list[str],
    reference: str | None = None,
) -> dict[str, Any]:
    """Bir RAG cevabini RAGAS ile skorlar.

    Faithfulness ve ResponseRelevancy her zaman hesaplanir. `reference` verilirse
    LLMContextPrecisionWithReference ve LLMContextRecall de eklenir.
    """
    try:
        scores = ragas_core.evaluate_sample(question, answer, contexts, reference)
        return {"ok": True, "scores": scores, "used_reference": bool(reference)}
    except ragas_core.MissingAPIKeyError as exc:
        return {"ok": False, "error": str(exc)}


@mcp.tool()
def evaluate_agent_trace(trace_json: dict[str, Any]) -> dict[str, Any]:
    """Custom JSON agent trace'ini degerlendirir (Langfuse gerekmez).

    Trace'ten user_input/final_response/contexts cikartilir, RAGAS ile skorlanir
    ve adim/arac-cagrisi ozeti dondurulur.
    """
    try:
        trace = parse_trace(trace_json)
    except TraceValidationError as exc:
        return {"ok": False, "error": str(exc)}

    summary = {
        "trace_id": trace.trace_id,
        "step_count": len(trace.steps),
        "tool_call_count": trace.tool_call_count(),
    }
    try:
        scores = ragas_core.evaluate_sample(
            question=trace.user_input,
            answer=trace.final_response,
            contexts=trace.all_contexts(),
            reference=trace.reference,
        )
        return {"ok": True, "summary": summary, "scores": scores}
    except ragas_core.MissingAPIKeyError as exc:
        return {"ok": False, "error": str(exc), "summary": summary}


@mcp.tool()
def compare_models(
    question: str,
    answers_by_model: dict[str, str],
    contexts: list[str],
    reference: str | None = None,
) -> dict[str, Any]:
    """Ayni soru icin birden cok modelin cevabini RAGAS ile karsilastirir.

    Her model evaluate_rag ile skorlanir; ortalama skora gore kazanan secilir.
    Not: Model sayisi kadar LLM-as-judge cagrisi yapilir (maliyet/rate-limit).
    """
    results: dict[str, dict[str, float]] = {}
    try:
        for model_name, answer in answers_by_model.items():
            results[model_name] = ragas_core.evaluate_sample(question, answer, contexts, reference)
    except ragas_core.MissingAPIKeyError as exc:
        return {"ok": False, "error": str(exc)}

    averages = {
        model: (sum(scores.values()) / len(scores) if scores else 0.0)
        for model, scores in results.items()
    }
    winner = max(averages, key=lambda model: averages[model]) if averages else None
    return {
        "ok": True,
        "scores_by_model": results,
        "average_by_model": averages,
        "winner": winner,
    }


@mcp.tool()
def generate_golden_set(documents: list[str], n: int = 5) -> dict[str, Any]:
    """Verilen dokumanlardan RAGAS ile golden test set (soru/cevap) uretir."""
    try:
        samples = ragas_core.generate_testset(documents, n)
        return {"ok": True, "count": len(samples), "samples": samples}
    except ragas_core.MissingAPIKeyError as exc:
        return {"ok": False, "error": str(exc)}


@mcp.tool()
def detect_eval_drift(
    baseline_scores: dict[str, float],
    current_scores: dict[str, float],
    threshold: float = DRIFT_THRESHOLD,
) -> dict[str, Any]:
    """Iki eval calismasi arasindaki metrik kaymasini tespit eder.

    Her metrik icin delta = current - baseline hesaplanir; |delta| esigi asarsa
    drift olarak isaretlenir. LLM cagrisi yapmaz (saf hesaplama).
    """
    deltas: dict[str, float] = {}
    drifted: list[str] = []
    for metric, baseline in baseline_scores.items():
        if metric not in current_scores:
            continue
        delta = current_scores[metric] - baseline
        deltas[metric] = delta
        if abs(delta) >= threshold:
            drifted.append(metric)
    return {
        "ok": True,
        "threshold": threshold,
        "deltas": deltas,
        "drifted_metrics": drifted,
        "drift_detected": bool(drifted),
    }


def main() -> None:
    """stdio transport ile MCP server'i baslatir."""
    mcp.run()


if __name__ == "__main__":
    main()
