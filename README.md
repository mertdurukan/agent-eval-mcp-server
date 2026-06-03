# agent-eval-mcp-server

![CI](https://github.com/mertdurukan/agent-eval-mcp-server/actions/workflows/ci.yml/badge.svg)

Production-grade Python MCP server that exposes AI agent quality evaluation tools. RAGAS metrics (faithfulness, context precision/recall, response relevancy) and agent trace evaluation, delivered as 5 tools callable from MCP clients like Cursor and Claude Desktop.

## Tools

| Tool | Description | LLM call |
|------|-------------|:--------:|
| `evaluate_rag` | Score a RAG answer (Faithfulness, ResponseRelevancy; with reference, also ContextPrecision and ContextRecall) | Yes |
| `evaluate_agent_trace` | Evaluate a custom JSON agent trace (no Langfuse dependency) | Yes |
| `compare_models` | Compare multiple model answers for the same question and pick a winner | Yes (one judge call per model) |
| `generate_golden_set` | Generate a golden test set (question/answer pairs) from documents | Yes |
| `detect_eval_drift` | Detect metric drift between two eval runs | No (pure computation) |

## Installation

```bash
pip install -r requirements.txt
cp .env.example .env   # fill in OPENAI_API_KEY
```

Pinned versions: `mcp==1.27.2` (FastMCP, stdio), `ragas>=0.2.10,<0.3` (legacy API). Python `>=3.10`.

## Run

```bash
python -m agent_eval_mcp        # if src/ is on PYTHONPATH
# or
PYTHONPATH=src python -m agent_eval_mcp
```

The server starts on the `stdio` transport and waits for an MCP client to connect.

## MCP client configuration

Cursor / Claude Desktop `mcp.json` example:

```json
{
  "mcpServers": {
    "agent-eval": {
      "command": "python",
      "args": ["-m", "agent_eval_mcp"],
      "env": {
        "PYTHONPATH": "src",
        "OPENAI_API_KEY": "sk-..."
      }
    }
  }
}
```

Use your virtual environment's Python path for `command` (e.g. `.venv/bin/python` on macOS/Linux, `.venv\\Scripts\\python.exe` on Windows).

## Custom trace format (`evaluate_agent_trace`)

Langfuse is intentionally out of scope; the tool accepts only the following JSON schema:

```json
{
  "trace_id": "abc-123",
  "user_input": "When was the first Super Bowl played?",
  "final_response": "The first Super Bowl was played on January 15, 1967.",
  "reference": "The first Super Bowl was on January 15, 1967.",
  "steps": [
    {
      "role": "assistant",
      "content": "...",
      "retrieved_contexts": ["The first AFL-NFL World Championship Game was played on January 15, 1967."],
      "tool_calls": [{"name": "search", "arguments": {"q": "first super bowl"}}]
    }
  ]
}
```

## Cost and rate-limit notes

- All `evaluate_*`, `compare_models`, and `generate_golden_set` tools use **LLM-as-judge** (default: `gpt-4o-mini`) and require `OPENAI_API_KEY`. Without a key, tools return `{"ok": false, "error": ...}`.
- `compare_models` scales with the number of models; `generate_golden_set` scales with the sample count. Watch cost and rate limits on large inputs.
- `detect_eval_drift` uses no LLM — free and fast.

## Notes

- Uses the RAGAS legacy (v0.2.x) API. Active metric classes: `Faithfulness`, `LLMContextPrecisionWithReference`, `LLMContextRecall`, `ResponseRelevancy`.
- FastMCP is isolated in a single file (`server.py`); migrating to MCP v2 (`McpServer`) requires changes only to that file.

## License

MIT — see [LICENSE](LICENSE).
