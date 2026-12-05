# Local AI Productivity Agent for Windows

Tracks local Windows activity and uses an LLM agent (LangChain + LangGraph + FastMCP) to classify sessions, plan your day, remember patterns, and answer questions grounded in precomputed metrics.

## Layout

- `backend/seed.py` - Synthetic activity generator (21 days + edge cases + labeled examples)
- `backend/db.py` - SQLite models, privacy filters, session-building, memory/proposal tables
- `backend/classify.py` - Rules baseline + local-first LLM activity classifier + eval CLI
- `backend/agent.py` - Agent tools, Chroma session retrieval, LangGraph `StateGraph`, SSE streaming
- `backend/mcp_server.py` - Thin FastMCP wrapper exposing the agent tools over `stdio`
- `backend/api.py` - FastAPI routes (`/health`, `/usage`, `/sessions`, `/goals/progress`, `/proposals`, `/chat`)
- `backend/tracker.py` - Windows foreground/idle tracker (Phase 8)
- `backend/tests/` - Unit tests and eval harness
- `frontend/` - Vite + React + TypeScript + Tailwind + shadcn/ui + Recharts + TanStack Query

## Quickstart

```powershell
# Backend setup & tests
uv sync
uv run python -m backend.seed
uv run pytest -v

# Start FastAPI backend
uv run uvicorn backend.api:app --reload --host 127.0.0.1 --port 8000

# Frontend build / dev server
cd frontend
npm install
npm run dev
```

## SSE Chat Endpoint (`POST /chat`)

Request body:

```json
{ "message": "How much deep work did I do on 2026-12-04?", "thread_id": "optional-id" }
```

Response (`Content-Type: text/event-stream`) emits typed SSE frames (`event: <type>\ndata: <json>\n\n`):

- `tool_call`: `{"id": "call_1", "name": "get_usage", "args": {"start": "2026-12-04", "end": "2026-12-04", "group_by": "category"}}`
- `tool_result`: `{"tool_call_id": "call_1", "name": "get_usage", "summary": "get_usage (2026-12-04..2026-12-04, category): 319.0m active, 55.0m idle, 5 buckets"}`
- `memory_used`: `{"notes": [{"id": 1, "note": "focus drops after about 35 minutes", "created_at": "2026-12-05T09:00:00"}]}`
- `proposal`: `{"proposal_id": 1, "kind": "focus_plan", "status": "pending", "details": {...}, "created_at": "..."}`
- `token`: `{"text": "On 2026-12-04 you logged 195.0 minutes..."}`
- `done`: `{"thread_id": "optional-id", "answer": "On 2026-12-04 you logged 195.0 minutes..."}`
- `error`: `{"message": "...", "type": "...", "thread_id": "optional-id"}`

## Embeddings & Retrieval (`data/chroma`)

`search_history` indexes one generalized, privacy-safe summary per non-idle session in Chroma (`{topic_label} | {app_label} | {category} | {time_of_day}`): raw window titles are never stored in Chroma or returned by retrieval tools.

By default (`EMBEDDING_MODEL=local`), Chroma uses `LocalTextEmbeddingFunction`:
- **How it works**: a deterministic 384-dimensional feature-hashing vectorizer using `blake2b` (`dim=384`) over whitespace tokens (weight `4.0`) and character trigrams (weight `1.0`), L2-normalized.
- **Why kept**: zero external downloads or local embedding daemon required (downloading Chroma's default 79 MB `ONNXMiniLM_L6_V2` archive timed out in offline/slow setup checks).
- **Limits**: lexical and fuzzy trigram matching only — it does **not** capture semantic synonyms (for example, searching `"coding"` will not match `"programming"` without token/trigram overlap). To use true neural embeddings, set `EMBEDDING_MODEL=ollama:nomic-embed-text` (or another local Ollama embedding model) or `EMBEDDING_MODEL=google_genai:gemini-embedding-001` (with browser domains stripped unless `ALLOW_CLOUD_TITLES=true`).

## FastMCP Server (`backend/mcp_server.py`)

Run standalone over `stdio`:

```powershell
uv run python -m backend.mcp_server
```

Claude Desktop `claude_desktop_config.json` entry:

```json
{
  "mcpServers": {
    "productivity-agent": {
      "command": "c:\\AI Productivity tracer\\.venv\\Scripts\\python.exe",
      "args": ["-m", "backend.mcp_server"],
      "cwd": "c:\\AI Productivity tracer"
    }
  }
}
```
