# Architecture Decision Records

This document records the key technical decisions behind `agent-eval-mcp-server`.

## ADR-1: Use the RAGAS 0.2.x legacy evaluation API

**Status:** Accepted

We pin RAGAS to `>=0.2.10,<0.3` and build on its legacy `evaluate()` API. The
0.2.x line is mature, broadly documented, and its metric classes
(`Faithfulness`, `ResponseRelevancy`, `LLMContextPrecisionWithReference`,
`LLMContextRecall`) are stable. The 0.4+ releases introduce API changes and
migration uncertainty that would add churn without clear benefit for our scope.
Pinning below 0.3 gives us a reproducible, well-understood evaluation surface,
and the wrapper in `ragas_core.py` isolates RAGAS so a future migration is
contained to a single module.

## ADR-2: Build the server on FastMCP

**Status:** Accepted

We use `FastMCP` from the official `mcp` package as the server framework. It is
the recommended pattern for Python MCP servers, exposes tools through a concise
`@mcp.tool()` decorator, and starts quickly over stdio transport. Keeping all
FastMCP usage in `server.py` means a future move to the lower-level
`McpServer` (MCP v2) API touches only that file, while the evaluation logic in
`ragas_core.py` and `trace_schema.py` remains untouched.

## ADR-3: Define a custom JSON trace format instead of depending on Langfuse

**Status:** Accepted

`evaluate_agent_trace` accepts a small, explicit JSON schema validated with
Pydantic rather than coupling to Langfuse or another tracing vendor. This avoids
vendor lock-in, keeps the input format transparent and testable, and lets users
feed traces from any source. A Langfuse (or other backend) adapter can be added
later as an optional layer that maps into this schema, so we keep flexibility
without taking on an external dependency today.

## ADR-4: Use `gpt-4o-mini` as the default judge LLM

**Status:** Accepted

LLM-as-judge metrics default to `gpt-4o-mini`. It offers a strong balance of
cost and quality for scoring tasks, is well supported by RAGAS through the
`langchain-openai` integration, and keeps per-evaluation cost low enough for
iterative use and CI-style batch runs. The model is configurable via the
`RAGAS_LLM_MODEL` environment variable, so users can trade up to a larger model
when higher judgment quality is required.

## ADR-5: Keep `detect_eval_drift` heuristic with no LLM call

**Status:** Accepted

`detect_eval_drift` compares baseline and current metric scores using simple
arithmetic (per-metric delta against a threshold) and never calls an LLM. This
keeps drift detection fast, free, and fully deterministic, which is essential
for repeatable monitoring and regression checks. Reserving LLM calls for the
metric-producing tools keeps the comparison step reliable and side-effect free.
