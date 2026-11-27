# Personal Job Application Agent

A job-search assistant that tracks applications as a timeline of events and lets you query and update them in natural language. It combines a LangGraph agent, a time-aware RAG engine, a personal-profile RAG, and an MCP server that exposes 13 tools.

Built with Python, LangGraph, Google Gemini, ChromaDB, SQLite, Streamlit and the Model Context Protocol (MCP).

---

## Features

**Application tracking.** Add and remove jobs, move them through stages (Saved, Applied, Interviewing, Offer, and so on), and log timeline events such as interviews, recruiter notes and deadlines. Available from a Streamlit dashboard (Home overview, day-by-day pipeline, board and job detail), an interactive CLI, and one-shot CLI commands.

**LangGraph agent.** Chat requests run through a four-node state graph. The model first decides what is needed (native tool calling, with the same prompt, tools and chat history for Gemini and Anthropic), then the graph executes the chosen tools, runs any searches the model asked for, and synthesizes an answer. The model always makes the decision: there are no keyword rules. If no API key is configured or the model call fails, the app shows the error instead of guessing.

**Time-series RAG.** Standard vector search ignores time, so "latest status of my Google application" can return an old screening note. This engine stores each event as an `(entity, event type, timestamp, text)` chunk and scores results as:

```
final_score = (1 - w) * semantic_similarity + w * temporal_score
```

The temporal score supports exponential recency decay ("latest", "recent"), time-window filtering ("this week", "October 2026") and future proximity (upcoming interviews and deadlines). It also flags applications with no activity for more than 14 days.

**What goes where.** SQLite is the source of truth. Lists, counts, dates and statuses ("what did I apply to on 13 Nov?") are answered by the `list_applications` tool, which filters the database exactly (`date_from`, `date_to`, `company`, `status`). RAG is only for fuzzy, meaning-based questions ("roles mentioning LLM agents"). The index is a derived mirror: every write path (sheet sync, MCP save/status/event tools, chatbot, dashboard) calls `TemporalRAGEngine.reindex()`, and a hash-based `reconcile()` runs after each sync and on first use to add missing chunks, refresh changed ones and delete orphans. When the index count differs from the database, RAG answers carry a warning, and an empty RAG result never means "you have none".

**Personal profile RAG.** A second index holds facts about you (experience, skills, education, preferences, interview stories) so the agent can answer questions such as "which saved jobs fit my target role?". Paste your resume into the dashboard or CLI to chunk and ingest it.

**MCP server.** `python main.py serve-mcp` starts an MCP server over stdio that any MCP client (Claude Desktop, Cursor and others) can connect to. It exposes 13 tools:

| Tool | Purpose |
| --- | --- |
| `save_job` | Save a new job |
| `update_job_status` | Move a job to a new stage |
| `log_timeline_event` | Record an interview, note or feedback |
| `list_applications` | List and filter applications |
| `get_job_timeline` | Chronological history for one job |
| `temporal_rag_search` | Time-aware semantic search |
| `get_stagnant_applications` | Jobs with no recent activity |
| `get_funnel_analytics` | Stage conversion rates |
| `sync_calendar_reminder` | Generate a Google Calendar link and `.ics` file |
| `save_personal_fact` | Add a fact to your profile |
| `query_personal_profile` | Semantic search over your profile |
| `get_personal_profile` | Read profile entries by category |
| `sync_google_sheets` | Sync jobs with a Google Sheet (optional) |

> **Note:** The in-app chatbot imports these tool functions and calls them directly in the same process. Only external clients such as Claude Desktop talk to the server over the MCP protocol.

**Calendar invites.** Generates a one-click Google Calendar link and a downloadable `.ics` file. This does not use the Google Calendar API, so no OAuth is needed.

**Observability.** Optional LangSmith tracing, off by default.

---

## Project structure

```
.
├── main.py                      # CLI entrypoint
├── requirements.txt
├── .env.example                 # Copy to .env and add your keys
├── src/
│   ├── config.py                # Environment config
│   ├── models.py                # Pydantic schemas
│   ├── observability.py         # Optional LangSmith tracing
│   ├── prompts/                 # Every LLM prompt in one place
│   │   ├── router.py            # Routing prompt (which tools to call)
│   │   └── reply.py             # Reply prompt and message templates
│   ├── agent/                   # The LLM agent
│   │   ├── langgraph_agent.py   # LangGraph graph (reason, tools, retrieve, synthesize)
│   │   ├── llm_router.py        # Router prompt and provider adapters
│   │   ├── tool_registry.py     # Tool schemas for Gemini / Anthropic
│   │   ├── agent.py             # Reply generation and direct tool helpers for the CLI
│   │   └── application_query.py # Shared implementation of list_applications
│   ├── rag/                     # Retrieval
│   │   ├── temporal_rag.py      # Time-series RAG engine
│   │   ├── personal_rag.py      # Personal profile RAG
│   │   ├── vector_store.py      # ChromaDB wrapper
│   │   └── embedding_store.py   # Embedding helpers
│   ├── storage/
│   │   └── database.py          # SQLite persistence
│   ├── evals/                   # Automated retrieval, routing & E2E evals
│   │   ├── fixtures.py
│   │   └── harness.py
│   ├── integrations/
│   │   ├── mcp_server.py        # MCP server and tool definitions
│   │   ├── google_tools.py      # Calendar link and .ics generation
│   │   ├── job_enricher.py      # Web/AI backfill for missing job details
│   │   └── sheets_sync.py       # Optional Google Sheets sync
│   └── ui/
│       ├── dashboard.py         # Streamlit dashboard
│       ├── ui_helpers.py
│       ├── formatters.py        # Terminal output for the CLI
│       ├── theme.css
│       └── cli.py               # Rich terminal UI
└── tests/                       # pytest suite, mirrors src/
```

---

## Getting started

### 1. Install

```bash
git clone <your-repo-url>
cd <repo-folder>
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure

```bash
cp .env.example .env             # Windows: copy .env.example .env
```

Open `.env` and set `GEMINI_API_KEY`. You can get a key from [Google AI Studio](https://aistudio.google.com/apikey). `.env` is git-ignored. The chat assistant needs a working Gemini or Anthropic key. Without one, or if the key is rejected, the app says so instead of falling back to anything else. The dashboard tables, the CLI list and timeline commands, and the MCP server do not need a key.

You can also set or change AI keys, Google Sheets, and LangSmith settings from the dashboard without editing any file: open **Settings** in the sidebar. Values saved this way live in `data/user_settings.json` (and `credentials.json`, both git-ignored) and take priority over `.env`.

### 3. Run

```bash
python main.py ui                          # Streamlit dashboard
python main.py interactive                 # Interactive CLI
python main.py ask "What's the status of my Stripe application?"
python main.py ask-graph "Which jobs need a follow-up?"   # Via LangGraph, with node tracing
python main.py list --status Applied
python main.py timeline Stripe
python main.py metrics
python main.py stagnant --days 14
python main.py profile
python main.py enrich                      # Backfill missing descriptions/skills
python main.py eval --suite retrieval      # Run offline retrieval evals
```

### 4. Connect an MCP client

Start the server with `python main.py serve-mcp`, or add it to your client config (for example `claude_desktop_config.json`), using the absolute path to your clone:

```json
{
  "mcpServers": {
    "personal-job-agent": {
      "command": "python",
      "args": ["/absolute/path/to/this/repo/main.py", "serve-mcp"]
    }
  }
}
```

---

## Optional: Google Sheets sync

Set `GOOGLE_SHEET_URL` in `.env`. Reading works for any sheet that is viewable by link. For two-way sync, create a Google Cloud service account, download its key as `credentials.json` in the project root, and share the sheet with the service account's email. `credentials.json` is git-ignored; never commit it.

---

## Tests

```bash
pytest -v
```

The suite covers the Pydantic models, SQLite persistence, the time-series scoring maths, the personal RAG, MCP tool invocation, and the agent's tool execution, router and error reporting. Tests use fake clients and run without an API key.

---

## Known limitations

- The agent runs at most 4 tool calls per message.
- The router sees only the last 6 chat messages, so follow-ups that refer to something older can be misread.
- There is no fallback: if the AI provider fails (no key, bad key, quota, network), the chat shows the error and does nothing else.
- Tool choice quality depends entirely on the model; a weaker model may pick the wrong tool or arguments. Missing required arguments are never guessed: the tool does not run and the reply asks for them.

---

## Privacy

Your jobs, profile and calendar files are stored locally in `data/` and are git-ignored. Text you chat about is sent to the configured LLM provider (Gemini by default).

---

## License

MIT. See [LICENSE](LICENSE).
