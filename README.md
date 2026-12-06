# Local AI Productivity Agent for Windows

A local-first Windows activity tracker and LangGraph productivity assistant. It records foreground window and idle state locally, optionally receives active browser domains from a Manifest V3 extension, groups events into cleaned sessions in SQLite, classifies activity using rules plus a local Ollama model, indexes privacy-safe session summaries in Chroma, and provides a React UI backed by FastAPI and FastMCP tools.

## Architecture Overview

```mermaid
flowchart LR
    Tracker["Windows Tracker (backend/tracker.py)"] -->|"1s raw_events"| SQLite[("SQLite DB (data/activity.db or data/live.db)")]
    Extension["Browser Extension (extension/ MV3)"] -->|"POST /ingest/tab + X-Ingest-Token (hostname only)"| API["FastAPI Backend (backend/api.py)"]
    API -->|"tab_events + domain spans"| SQLite
    SQLite -->|"build_sessions (gaps, midnight, micro-switch, privacy filter)"| Sessions["Session Builder (backend/db.py)"]
    Sessions --> SQLite
    SQLite -->|"unambiguous: rules; ambiguous: local LLM"| Classifier["Activity Classifier (backend/classify.py + Ollama)"]
    Classifier -->|"category, reason, scrubbed topic_label"| SQLite
    Classifier -->|"topic_label, app_label, category, time_of_day"| Chroma[("Chroma Index (data/chroma or data/chroma_live)")]
    SQLite --> MCP["MCP / Agent Tools (backend/agent.py & backend/mcp_server.py)"]
    Chroma --> MCP
    MCP --> Agent["LangGraph Agent (StateGraph + SqliteSaver)"]
    Agent -->|"POST /chat (SSE)"| API
    SQLite <-->|"metrics, review, memory, plans, proposals"| API
    SQLite -->|"numeric aggregates only"| Reflection["Nightly Reflection Graph (backend/reflect.py + APScheduler)"]
    Reflection -->|"validated notes, params, memory_events"| SQLite
    Agent -->|"propose_action (pending only)"| Proposals["Pending Proposals (focus_plan / app_limit)"]
    Proposals -->|"approve / reject"| API
    API <-->|"Vite /api proxy (:5173 -> 127.0.0.1:8000)"| UI["React UI (Today, Chat, Plan & Memory, Review, Evals)"]
```

## Data Flow: Raw Event to Memory Note

1. **Foreground capture & tab domains**: `backend/tracker.py` polls Windows every ~1 second (`GetForegroundWindow`, `psutil` process name with `ApplicationFrameHost.exe` child resolution, window title, and `GetLastInputInfo` idle seconds) and flushes batches to `raw_events`. Separately, the browser extension posts bare hostnames to `POST /ingest/tab` (`tab_events`), which `apply_domain_reports_to_events` maps onto browser `raw_events.domain`.
2. **Pre-storage privacy filter**: `is_excluded_event` drops configured password/banking processes (`EXCLUDED_APPS`), banking/vault domains (`EXCLUDED_DOMAINS`), and Incognito/InPrivate/Private Browsing browser windows before session construction, API output, or indexing. On tracker startup, `prune_old_raw_events` deletes `raw_events` older than `RAW_EVENT_RETENTION_DAYS` (default `14`).
3. **Session construction**: `build_sessions` in `backend/db.py` merges consecutive same-app + same-site + same-idle polls, splits gaps larger than `SESSION_GAP_SECONDS` (default `45`s, plus sleep/crash gaps closing at the last recorded event), splits midnight boundaries cleanly, absorbs micro-switches `<= MICRO_SWITCH_MAX_SECONDS` (`20`s), and treats passive media (VLC or YouTube/video pages) as active until `idle_seconds > PASSIVE_MEDIA_LIMIT_SECONDS` (`2700`s).
4. **Hybrid classification & review**: `classify_sessions_in_db` routes single-purpose desktop apps (`Outlook`, `Teams`, `Spotify`, `VLC`, etc.) and clear-cut browser domains (social media, news, shopping, webmail, calendars via `CLEAR_CUT_BROWSER_DOMAIN_CATEGORIES`) directly to deterministic rules (`classify_by_rules`), while sending ambiguous/unknown browser domains (`youtube.com`, `github.com`, `stackoverflow.com`, docs sites, `localhost`, unlisted domains) and mixed-use desktop apps (IDEs/editors, terminals, note-taking apps, Slack/Discord) to local Ollama (`ollama:qwen3:4b`, `reasoning=False`, `num_ctx=2048`). Sessions with `category_source="user"` (from `POST /review/{session_id}`) are never overwritten and feed a separate `--eval-user` check.
5. **Chroma indexing**: `refresh_session_index` stores one generalized summary (`{topic_label} | {app_label} | {category} | {time_of_day}`) per non-idle session in Chroma (`LocalTextEmbeddingFunction` 384-dim `blake2b` hashing by default).
6. **Agent, Reflection & Validated Memory Notes**: Nightly or manual reflection (`backend/reflect.py`) feeds deterministic `compute_patterns` and `compute_plan_adherence` metrics plus passive `<memory_notes_data>` into the reflection LLM. Proposed `add`/`update`/`archive` actions must pass `validate_node` (exact metric existence, `±max(1.0, 5%)` tolerance, `sample_days >= 5` for pattern notes, `validate_memory_note` content/length checks, number grounding against cited `evidence`, deterministic confidence scoring, and derived structured `params` like `afternoon_block_cap_minutes`) before saving to `memory_notes` with a revertible `memory_events` snapshot.

---

## Layout

- `backend/seed.py` — Deterministic 21-day synthetic generator (`data/synthetic_seed.json`, `65` labeled examples, edge cases, `3` goals)
- `backend/db.py` — SQLite schema/migrations, privacy filters, session builder, review queue, memory/proposal tables, DB write guard (`confirm_db_write_target`)
- `backend/classify.py` — Rules baseline, a-priori app/domain routing, local Ollama structured classifier, title scrubbing, eval CLIs
- `backend/tracker.py` — Windows Win32 + `psutil` foreground/idle logger (writes `data/live.db` by default)
- `backend/agent.py` — Privacy-collapsing tools, Chroma search, LangGraph `StateGraph`, `SqliteSaver` checkpointer, SSE streamer
- `backend/reflect.py` — Behavioral patterns, plan adherence, deterministic `plan_day`, reflection LangGraph + APScheduler
- `backend/mcp_server.py` — FastMCP `stdio` server exposing the 7 agent tools
- `backend/api.py` — FastAPI REST + SSE routes, local Origin/Host middleware, `/ingest/tab` token auth
- `extension/` — Unpacked Manifest V3 browser extension for active tab hostnames ([`extension/README.md`](extension/README.md))
- `frontend/` — Vite + React + TypeScript UI (`Today`, `Chat`, `Plan & Memory`, `Review`, `Evals`)

---

## Setup (Windows)

### Prerequisites
- Python `>=3.11` and [`uv`](https://docs.astral.sh/uv/)
- Node.js + `npm`
- [Ollama](https://ollama.com/) installed locally

### Install & Configure

```powershell
# 1. Install backend Python dependencies (includes pywin32 and psutil on Windows)
uv sync

# 2. Install frontend dependencies
cd frontend
npm install
cd ..

# 3. Pull the local classifier model used in evaluations
# (If `ollama` is not on PATH in a restricted shell, invoke "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe")
ollama pull qwen3:4b
ollama list

# 4. Create local environment file (defaults to seed DB data/activity.db)
Copy-Item .env.example .env
```

> **Note on `.env`:** `.env.example` sets `CLASSIFIER_MODEL=ollama:qwen3:8b`, `AGENT_MODEL=google_genai:gemini-3.5-flash-lite`, `LLM_MODEL=google_genai:gemini-3.5-flash-lite`, `EMBEDDING_MODEL=local`, `ACTIVITY_DB_PATH=data/activity.db`, `ALLOW_CLOUD_TITLES=false`, and `RUN_LIVE_AGENT_EVALS=false`. Update `CLASSIFIER_MODEL=ollama:qwen3:4b` in `.env` if you pulled the `4b` model, and add `GOOGLE_API_KEY=...` in `.env` if using Gemini for Chat/Reflection. For live browser domain tracking, load the unpacked Chrome/Brave/Edge extension following [`extension/README.md`](extension/README.md).

---

## Run Modes & Safety Guards

Both `.env` and `.env.example` default `ACTIVITY_DB_PATH` to `data/activity.db` (the synthetic seed database). Live data stays isolated in `data/live.db`, `data/chroma_live`, and `data/checkpoints_live.db` (all gitignored under `data/`).

Commands that write sessions/events (`backend.classify --classify-db`, `backend.classify --reclassify`, and non-dry-run `backend.tracker`) print the target database path and existing `sessions` count before running, and **require `--yes` whenever the target is not `data/activity.db`**.

### Mode 1: Seed Demo Mode (`data/activity.db`)

```powershell
# Terminal 1: Start FastAPI against data/activity.db (--reload enabled)
.\run-seed.ps1

# Terminal 2: Start Vite dev server (http://localhost:5173 -> proxies /api to 127.0.0.1:8000)
cd frontend
npm run dev
```

To regenerate/reload the seed JSON and reclassify `data/activity.db`:

```powershell
# Re-generate data/synthetic_seed.json (optional; synthetic_seed.json is already present)
uv run python -m backend.seed --days 21 --seed 42

# Load synthetic_seed.json into SQLite data/activity.db
uv run python -c "from backend.db import load_seed; print(load_seed())"

# Classify / reclassify data/activity.db and rebuild Chroma (no --yes needed for default seed DB)
uv run python -m backend.classify --classify-db --reclassify
```

### Mode 2: Live Windows Tracking Mode (`data/live.db`)

```powershell
# Terminal 1: Start FastAPI against data/live.db (no --reload, reflection defaults to yesterday)
.\run-live.ps1

# Terminal 2: Dry-run foreground tracker (~30s, writes nothing), then start live capture (--yes required)
uv run python -m backend.tracker --dry-run
uv run python -m backend.tracker --yes

# Terminal 3: Start frontend UI
cd frontend
npm run dev

# Classify accumulated live sessions and rebuild data/chroma_live (--yes required for data/live.db)
uv run python -m backend.classify --classify-db --db data/live.db --yes
```

---

## Test & Eval Commands

```powershell
# Default backend test suite (76 tests; runs local Ollama classifier gates, skips live cloud agent/reflection evals)
uv run pytest -v

# Frontend unit tests and production TypeScript/Vite build
cd frontend
npm test
npm run build
cd ..

# Classifier evals (writes data/eval_results/classifier_<model>.json + classifier.json)
uv run python -m backend.classify --eval

# Seed ground-truth session eval (same-generator synthetic check; writes sessions_<model>.json + sessions.json)
uv run python -m backend.classify --eval-sessions

# User-corrected session eval (refuses cloud models unless ALLOW_CLOUD_TITLES=true)
uv run python -m backend.classify --eval-user

# Optional live cloud agent & reflection evals (off by default when RUN_LIVE_AGENT_EVALS=false; uses Gemini quota)
$env:RUN_LIVE_AGENT_EVALS="true"; uv run pytest -v -k "test_eval_agent_numeric_consistency or test_eval_agent_plan_constraints"
$env:RUN_LIVE_AGENT_EVALS="true"; uv run pytest -v -k test_eval_reflection_live
```

---

## Design Decisions & Privacy

- **Where raw window titles live and where they never go**:
  - Stored locally in SQLite (`raw_events.window_title` and `sessions.title`) and passed only inside `<untrusted_window_title>` to a local `ollama:*` classifier (truncated at `CLASSIFIER_MAX_TITLE_CHARS=1200` within `num_ctx=2048` so system instructions are never clipped).
  - Never stored in Chroma (`refresh_session_index` indexes `{topic_label} | {app_label} | {category} | {time_of_day}`), never logged for excluded apps/domains/incognito windows, and never returned by REST/SSE APIs (`SessionPublic`, `ReviewQueueResponse`, `_strip_raw_titles`, `sanitize_classifier_report`) or MCP tools.
  - `sanitize_topic_label` drops LLM-generated `topic_label` values that echo URLs, domains, paths, file extensions, or ≥75% overlapping substrings of the raw window title, falling back to generic category topics.
- **What the cloud model sees vs. the local model**:
  - **Local classifier (`ollama:qwen3:4b`)**: sees `process_name`, `app_label`, sanitized/truncated `<untrusted_window_title>`, duration, hour/weekday, and neighbor app labels. Refuses cloud classifier or `--eval-user` execution with `PermissionError` unless `ALLOW_CLOUD_TITLES=true`.
  - **Cloud Chat Agent (`AGENT_MODEL`, default `google_genai:gemini-3.5-flash-lite`) & cloud embeddings**: when `ALLOW_CLOUD_TITLES=false` (`_is_cloud_privacy_restricted`), `collapse_label_for_privacy` strips browser domains (`Brave (github.com)` -> `Brave`) from `get_usage(group_by="tab")` and `search_history`, and `search_history` omits `topic_label` from tool outputs.
  - **Reflection (`LLM_MODEL`)**: receives strictly numeric aggregates (`<computed_aggregates>` from `compute_patterns` / `compute_plan_adherence`) and passive delimited `<memory_notes_data>` — never window titles, domains, or topic labels.
- **Approval flow (`Proposals`)**:
  - Neither Chat (`propose_action`) nor `Plan my day` (`plan_day`) can write directly to `approved_focus_plans` or `approved_app_limits`. Both create `Proposal` rows (`focus_plan` or `app_limit`, schema-validated via Pydantic `ConfigDict(extra="forbid")`) with `status="pending"`.
  - Changes take effect only after explicit user action via `POST /proposals/{id}/approve` (or `POST /proposals/{id}/reject`). Duplicate approval/rejection attempts return `409 Conflict`.
- **Memory note validation (`validate_memory_note` & `validate_node` in `backend/db.py` / `backend/reflect.py`)**:
  - Normalized length `1..240` characters (`MAX_MEMORY_NOTE_LENGTH=240`), `kind in {"pattern", "preference", "goal"}`, `source in {"user", "chat", "reflection"}`, `confidence in [0.0, 1.0]`.
  - Rejects URLs, domains, file paths, and file extensions (`_MEMORY_URL_OR_PATH_RE`), prompt-injection/tool directives (`_MEMORY_INSTRUCTION_RE`), and absolute claims (`always`, `never`, `consistently`, `guaranteed` via `_MEMORY_ABSOLUTE_RE`).
  - Deduplicates active notes via exact normalized text or `≥ 0.85` Jaccard token overlap (`is_duplicate_memory`), caps active notes at `MAX_ACTIVE_MEMORY_NOTES=15` (archiving lowest-confidence/oldest unpinned notes cleanly), and records before/after JSON snapshots in `memory_events` with one-click `POST /memory/events/{id}/revert`.
  - Reflection pattern notes additionally require `sample_days >= 5`, metric values matching `compute_patterns` within `±max(1.0, 5%)`, inline numeric grounding (`_validate_note_numbers`), deterministic `compute_reflection_confidence`, and deterministic `params` extraction.
- **Origin & token protections (`backend/api.py` & `frontend/vite.config.ts`)**:
  - State-changing HTTP endpoints (`POST`, `PUT`, `PATCH`, `DELETE`, excluding `/ingest/tab`) check `Host` against `{"127.0.0.1", "localhost", "::1", "test", "testserver"}` (any port) and `Origin` (when present) against `http://localhost:<port>`, `http://127.0.0.1:<port>`, and `http://[::1]:<port>` (`403` otherwise, including `Origin: null` and non-local/HTTPS origins). Missing `Origin` is allowed only on valid local `Host` when neither `Sec-Fetch-Site: cross-site` nor a foreign `Referer` is sent.
  - Because `frontend/vite.config.ts` serves on `port: 5173` with `proxy["/api"]` targeting `http://127.0.0.1:8000` (`changeOrigin: true`), FastAPI sees `Host: 127.0.0.1:8000` alongside `Origin: http://localhost:5173` or `Origin: http://127.0.0.1:5173`, both of which are allowed.
  - `POST /ingest/tab` uses constant-time `X-Ingest-Token` verification (`INGEST_TOKEN` or auto-generated `data/.ingest_token`), accepts only bare domain hostnames via `_HOSTNAME_RE` (max `253` chars, rejecting paths/queries/URLs), and drops excluded domains or incognito tabs.

---

## Measured Evaluation Results (`data/eval_results/`)

> All stored numbers below come from synthetic labeled examples or same-generator synthetic seed blocks in `data/synthetic_seed.json`. Real-world user evaluation is **not yet measured** because no real user-labeled evaluation file (`data/eval_results/user_classifier.json`) exists yet.

### Synthetic Classifier Split (`65` synthetic examples: `dev=43`, `held_out=22`; `same_domain=9` dev / `4` held-out)

| System / Model | Dataset & Type | Dev Overall | Dev Ambiguous | Dev Same-Domain | Held-Out Overall (`n=22`) | Held-Out Ambiguous (`n=11`) | Held-Out Same-Domain (`n=4`) | Fallbacks |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Rules baseline | Synthetic labeled (`n=65`) | 62.8% (`27/43`) | 44.8% (`13/29`) | 44.4% (`4/9`) | 68.2% (`15/22`) | 36.4% (`4/11`) | 25.0% (`1/4`) | `0` |
| `google_genai:gemini-3.5-flash-lite` | Synthetic labeled (`n=65`) | 100.0% (`43/43`) | 100.0% (`29/29`) | 100.0% (`9/9`) | 86.4% (`19/22`, `+18.2%`) | 81.8% (`9/11`) | 75.0% (`3/4`) | `0` |
| `ollama:qwen3:4b` (local) | Synthetic labeled (`n=65`) | 88.4% (`38/43`) | 82.8% (`24/29`) | 100.0% (`9/9`) | 86.4% (`19/22`, `+18.2%`) | 72.7% (`8/11`) | 50.0% (`2/4`) | `0` |

### Seed Ground-Truth Session Eval (`sessions_qwen3_4b.json` — Same-Generator Synthetic, `n=240` sessions, `0` unmatched)

| System | Dataset & Type | Strict Accuracy (`n=240`) | Grouped Accuracy (`deep_work + debugging`, `n=240`) | Notes |
| :--- | :--- | :---: | :---: | :--- |
| Rules baseline | Same-generator synthetic (`n=240`) | 77.1% (`185/240`) | 90.4% (`217/240`) | Confuses `debugging -> deep_work` (`32`), `tutorial -> entertainment` (`14`) |
| Hybrid (`ollama:qwen3:4b` + a-priori rules) | Same-generator synthetic (`n=240`) | 87.1% (`209/240`, `+10.0%`) | 94.6% (`227/240`, `+4.2%`) | Skips LLM on `32.9%` (`69/210`) of non-idle sessions (`41.2%` overall incl. `30` idle) |

### Other Eval Suites (`data/eval_results/`)
- **9-question live agent eval (`agent.json`)**: Not currently saved in `data/eval_results/` (`RUN_LIVE_AGENT_EVALS=false`; mocked 9-question agent grounding and plan-constraint tests pass in `uv run pytest -v`).
- **Live reflection gate eval (`reflection.json`)**: Not currently saved in `data/eval_results/` (`RUN_LIVE_AGENT_EVALS=false`; mocked deterministic focus-drop gate passes in `uv run pytest -v`).
- **Real-data user correction eval (`user_classifier.json`)**: Not yet measured (`0` user corrections in `data/activity.db`).

---

## Known Limitations

- **Synthetic evaluation bias**: Classifier accuracy (`65` examples) and seed-session accuracy (`240` sessions) come from `backend/seed.py`; real-world desktop accuracy has not been measured yet.
- **Small held-out sample size**: Held-out has `22` examples total (`11` ambiguous, `4` same-domain ambiguous), so a single item changes overall held-out score by `4.5` percentage points (`25` points on same-domain).
- **`4B` local model boundary confusions**: `ollama:qwen3:4b` still swaps `deep_work` and `debugging` (`9` errors each direction on `n=240`) and over-predicts `deep_work` on `studying` docs pages (`6` errors).
- **Agent and reflection eval dependency on cloud LLM**: Live 9-question agent evals and reflection evals target `AGENT_MODEL` / `LLM_MODEL` (Gemini), have no saved live result JSONs right now, and hit cloud rate limits on free-tier keys.
- **Browser domain visibility requires the extension**: Without `extension/` loaded and paired via token, domain extraction falls back to window titles and labels unknown pages simply as the browser name.
- **No Windows installer or autostart**: `run-live.ps1` and `backend.tracker` must be started manually (no Task Scheduler autostart, tray icon, or `.msi` installer).
- **Retention, privacy, and lexical retrieval constraints**: Raw events expire after `RAW_EVENT_RETENTION_DAYS=14`, incognito/excluded sessions are omitted without counters, default `EMBEDDING_MODEL=local` uses lexical/trigram hashing (`blake2b`) rather than neural semantic embeddings, and cloud models cannot see domains or `topic_label` unless `ALLOW_CLOUD_TITLES=true`.
- **Cloud free-tier quota**: `google_genai:gemini-3.5-flash-lite` free tier reaches `429 RESOURCE_EXHAUSTED` quickly during tool loops or repeated reflection runs.

---

## Demo Script (5–7 Minutes, Seed Database)

Start the seed backend (`.\run-seed.ps1`) and React frontend (`cd frontend; npm run dev`), then open `http://localhost:5173`. Data covers `2026-11-15` to `2026-12-05` (`240` sessions).

1. **Today (`~1:00`)**
   - Default view opens on **`2026-12-05`**. Point out `Total Tracked`, `Active Time`, and `Idle Time` KPI cards.
   - In the left chart (`Category Breakdown`), click **`Apps & Tabs`** to toggle domain/app breakdown, then back to **`Category`**.
   - Hover a block in **`Session Timeline`** to inspect app/site, category, and exact times while confirming no raw window titles are exposed in the UI.
   - Scroll to **`Goal Progress`** (`Deep Work & Debugging >= 3h`, `Study & Tutorials >= 45m`, `Entertainment Cap <= 45m`) and **`Last 7 Days Trend`**.
2. **Review (`~1:00`)**
   - Click the **`Review`** nav tab. Highlight the four metric cards: `Audit Sample Agreement`, `Flagged Agreement`, `Corrections Made`, and `Review Queue Breakdown`.
   - Show the active card's reason badge (`Disagreement (LLM vs Rules)` or `Ambiguous source`), generalized `topic_label`, and `Context: prev -> current -> next` neighbor apps.
   - Click a category button (or press `1`–`8`) to save a correction (`category_source="user"`), show `Corrections Made` increment, then click **`Undo last (U)`** to revert cleanly. Toggle **`All sessions`** + **`Filter by day`** briefly to show full history browsing.
3. **Chat & Approval Flow (`~1:30`)**
   - Click the **`Chat`** nav tab. Notice `Thread ...` ID (persisted via `SqliteSaver`) and right-hand **`Proposals`** panel.
   - Run these three grounded prompts sequentially (expanding **`Reasoning trail`** on the answers):
     1. `"How many total minutes did I spend on deep work and debugging on 2026-12-04?"` — shows `get_usage` / `get_goal_progress` returning exact precomputed totals.
     2. `"When did I last work on LangGraph state machine?"` — shows `search_history` matching `LangGraph state machine` sessions from Week 2 (`2026-11-22`..`2026-11-28`) using privacy-safe `topic_label` without exposing raw titles.
     3. `"Create an app limit capping Chrome entertainment to 30 minutes per day."` — calls `propose_action` and renders a **`pending`** `App Limit` proposal card inline and in the **`Proposals`** panel without modifying active rules yet.
   - **Approval flow**: Click **`Approve`** (or **`Reject`**) on the pending `ProposalCard` to transition it to `approved`/`rejected` with `decided_at` timestamp (and show that double-clicking does not re-apply).
4. **Plan & Memory + Reflection (`~1:30`)**
   - Click the **`Plan & Memory`** nav tab on **`2026-12-05`**. Point out **`Behavioral Patterns (21-day window)`** (`Morning focus`, `Afternoon focus`, `Median pre-switch`, `Switch rate`) and the **`Plan vs Actual (2026-12-05)`** dual-track overlay + `Block Breakdown`.
   - Click **`Run reflection now`** (shows `Last Reflection Run` card — either `completed` or `skipped` idempotency badge if already run for `2026-12-05`; explain **`Re-run (force)`**). Point out validated `evidence` and computed `confidence` pills on **`Memory Notes`**.
   - Click **`Plan my day`** to deterministically create a **`Focus Plan`** proposal respecting afternoon block caps and daily goals, then click **`Approve`** on it to update `Plan vs Actual`.
   - Under **`Memory Notes`**, enter `"Visit https://example.com"` and click **`Add note`** to demonstrate code-level rejection (`validate_memory_note`), add `"Prefer 40m focus blocks before lunch"`, then click **`Revert`** in **`Memory Change Log`** to undo it cleanly.
5. **Evals (`~0:45`)**
   - Click the **`Evals`** nav tab. Show **`Synthetic Classifier Eval`** (`Model Comparison` cards for `gemini-3.5-flash-lite` vs `ollama:qwen3:4b`, small-sample warning badge, `Held-Out Per-Category Accuracy`), **`Seed Ground-Truth Session Eval`** (`87.1%` strict / `94.6%` grouped), and **`Agent 9-Question Eval`** / **`Reflection Gate Eval`** CLI commands.

### Fallback if Cloud Model (`GOOGLE_API_KEY`) Is Rate-Limited (`429 RESOURCE_EXHAUSTED`)
- **Works offline with zero cloud calls**: `Today` (all charts/timeline/goals), `Review` (queue, corrections, undo), `Plan & Memory` -> **`Plan my day`** (`plan_day` is deterministic), **`Plan vs Actual`**, manual `Memory Notes` CRUD + **`Revert`**, **`Approve`**/**`Reject`** on pending proposals, `Evals` stored reports, and all `backend.classify` CLI classification/eval commands (`ollama:qwen3:4b`).
- **Degraded on cloud rate limit**: **`Chat`** (`POST /chat` displays `"Model is busy, try again in a few seconds."` with a **`Retry`** button) and **`Run reflection now`** (`POST /reflect` logs `status="failed"`).
- **Local workaround (optional)**: Set `AGENT_MODEL=ollama:qwen3:4b` and `LLM_MODEL=ollama:qwen3:4b` in `.env` and restart the backend; note a 4B model is slower and less reliable than Gemini for multi-step tool calling and structured JSON validation in reflection (and live agent/reflection evals were not validated on 4B).

---

## Screenshots Checklist (`docs/screenshots/`)

Capture the following real UI screens from `http://localhost:5173` (using seed mode `.\run-seed.ps1`) and save them under `docs/screenshots/`:

- [ ] `docs/screenshots/01-today-overview.png` — **`Today`** tab on `2026-12-05` showing KPIs, `Category Breakdown`, `Last 7 Days Trend`, `Session Timeline`, and `Goal Progress`
- [ ] `docs/screenshots/02-today-apps-tabs.png` — **`Today`** tab with `Apps & Tabs` toggle selected and timeline hover tooltip visible
- [ ] `docs/screenshots/03-review-queue.png` — **`Review`** tab showing agreement stats, reason badge, generalized `topic_label`, neighbor `Context`, and `1`–`8` category buttons
- [ ] `docs/screenshots/04-chat-and-proposals.png` — **`Chat`** tab showing streamed answer, expanded `Reasoning trail`, inline proposal card, and right-hand `Proposals` panel
- [ ] `docs/screenshots/05-plan-and-memory.png` — **`Plan & Memory`** tab showing `Plan vs Actual` dual-track overlay, `Behavioral Patterns`, `Memory Notes` with evidence pills, and `Memory Change Log`
- [ ] `docs/screenshots/06-evals-comparison.png` — **`Evals`** tab showing `Model Comparison` (`gemini-3.5-flash-lite` vs `ollama:qwen3:4b`) and `Seed Ground-Truth Session Eval` (`strict` & `grouped`)

---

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
