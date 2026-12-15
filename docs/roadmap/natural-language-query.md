# Natural-language query

Once the warehouse holds games, clips, events, lineups and models, the limit is
how fast a person can turn a question into a query. Natural-language query (NLQ)
lets a user ask in English ("how does the Lakers' spacing change with Davis at
centre?") and get an answer computed by an LLM agent that uses tools over the
warehouse and clips, with every number cited to the query or clip it came from.
It uses the Claude API behind a provider interface. In the terminal it is the
`ASK <GO>` function: the fastest route from a hunch to evidence, without hiding
the evidence.

**Branch:** feature/natural-language-query · **Size:** L · **Depends on:** data-warehouse (uses lineup-analytics, shot-quality-model, play-type-classifier, clip-search tools when present)

## User stories

1. As an analyst, I ask "Which lineups have the best net rating with Davis at centre, min 100 possessions?" and get a table, a one-paragraph answer, and citations I can click to see the SQL and rows.
2. As a coach, I ask "show me Curry's corner threes off screens in the 4th" and get a playlist (via clip-search) plus a summary.
3. As an analyst, I ask a follow-up ("and without Green?") and the agent keeps context.
4. As an admin, I choose the model and provider, set a monthly budget, and can run fully offline with NLQ disabled.
5. As a reviewer, I can see every tool call the agent made and re-run it.

## Design

### Provider interface (`src/court_replay/nlq/provider.py`)
- `LLMProvider` protocol: `run_turn(system, messages, tools, *, stream_cb) -> TurnResult` returning content blocks, tool calls, stop reason and usage. Implementations: `AnthropicProvider` (`nlq/anthropic_provider.py`) and `FakeProvider` (scripted tool calls for tests). Other providers can be added behind the same interface.
- Configuration (env or settings): `COURT_REPLAY_LLM_PROVIDER=anthropic`, `COURT_REPLAY_LLM_MODEL` default **`claude-opus-5-5`**, with `claude-sonnet-5-5` as the documented cheaper/faster option; `COURT_REPLAY_LLM_EFFORT` default `medium` (set explicitly; Opus 5.5's default is `medium` and thinking is always on); `COURT_REPLAY_LLM_MONTHLY_BUDGET_USD`.
- Credentials: the official `anthropic` Python SDK (MIT) with the zero-argument client, which reads `ANTHROPIC_API_KEY` or an `ant auth login` profile; the key is never stored in clips, the warehouse or logs.

### Agent loop (`src/court_replay/nlq/agent.py`)
- A self-hosted manual tool-use loop on the Messages API (the tools must run next to the user's local DuckDB and clip files, and every call is logged for citation and review). Anthropic's hosted Managed Agents was considered; it would mean exposing the local warehouse to a remote sandbox, so it is out of scope for v1.
- Request settings for `claude-opus-5-5` / `claude-sonnet-5-5`: streaming (`client.messages.stream(...)` and `get_final_message()`), `thinking: {"type": "adaptive"}`, `output_config: {"effort": ...}`, `max_tokens` ≈ 16k; `tool_choice` `auto` only (both models reject forced `any`/`tool` choices with a 400); tools defined with `strict: true` and `additionalProperties: false`; parallel tool calls answered with all `tool_result` blocks in one user message; `is_error: true` results for failed tools.
- Always append the full `response.content` (including thinking blocks) to history; never edit past turns (preserved-thinking rules on these models), and check `stop_reason` before reading content: handle `refusal` (show `stop_details` category, offer rephrasing) and `max_tokens`. Enable the server-side refusal fallback (`betas=["server-side-fallback-2026-07-01"]`, `fallbacks="default"`) when the provider supports it; record which model answered.
- Prompt caching: a frozen system prompt (role, citation rules, the warehouse schema from `/api/wh/tables`, metric definitions from the docs) marked with `cache_control`, deterministic tool order, volatile content (date, user question) after the breakpoint.
- Limits: max 12 tool calls per question, 60 s wall clock per tool, row caps on results returned to the model (first 200 rows + summary statistics; the full result stays server-side and is cited).

### Tools (`src/court_replay/nlq/tools.py`)
| Tool | Input | Output |
| --- | --- | --- |
| `describe_schema` | `{tables?: [str]}` | columns, types, descriptions |
| `run_sql` | `{sql, purpose}` | read-only DuckDB via `warehouse.query`; rows (capped), `citation_id` |
| `structured_query` | `QuerySpec` JSON | same as `/api/wh/query` |
| `resolve_entity` | `{text, kind?}` | candidates from `/api/resolve` |
| `lineup_stats` / `onoff` | ids, season, filters | from lineup-analytics |
| `spacing_split` | team, player, season | mean convex-hull spacing (`stats.spacing` logic) with/without player on court |
| `search_clips` | `SearchQuery` JSON | playlist items (clip-search) |
| `clip_summary` | `clip_id` | `analyse()` team/box summary |
| `make_chart` | `{type: bar|line|scatter|table, data_ref: citation_id, x, y}` | chart spec rendered by the UI (no code execution) |

Every tool result gets a `citation_id` (`c1`, `c2`, …) persisted with its SQL/arguments, row hash and timestamp. The system prompt requires every number in the final answer to carry `[c#]`; the server validates that cited ids exist and flags numbers without citations.

### Safety and privacy
- SQL tools use a read-only DuckDB connection with an allow-list of tables and a timeout; no file functions (`read_csv`, `COPY`, `ATTACH`) allowed (parser check + DuckDB `enable_external_access=false`).
- Data sent to the provider: schema, tool results (aggregates, capped rows). A settings page explains this; a "local only" mode disables NLQ. Player-health-adjacent tables (pose/fatigue) are excluded from tools unless an admin opts in.

### API and UI
- `POST /api/ask` body `{"question", "conversation_id?"}` → Server-Sent Events: `status`, `tool_call` (name, args), `tool_result` (citation_id, preview), `text` (streamed), `final` (answer markdown with `[c#]`, charts, playlists), `error`.
- `GET /api/ask/{conversation_id}` history; `GET /api/ask/citations/{id}` (SQL/args + rows, CSV download).
- `web/js/ask.js` panel (terminal code `ASK`): input box, streamed answer, inline citation chips that open the rows/SQL, rendered charts (Canvas 2D), "Open playlist" for clip results.

## Implementation steps

1. `provider.py` protocol and `FakeProvider`; settings and budget accounting from `usage` (input/output/cache tokens).
2. `tools.py` with JSON schemas (`strict: true`) and implementations over the warehouse; citation store table `nlq_citations`.
3. `AnthropicProvider`: streaming, adaptive thinking, effort, refusal handling and fallbacks, prompt caching; optional dependency extra `nlq = ["anthropic"]`.
4. `agent.py` loop with limits, parallel tool execution, error results, citation validation.
5. `/api/ask` SSE endpoint, conversation persistence, citations endpoint.
6. `ask.js` panel and terminal registration; chart rendering from specs.
7. Evaluation set: 60 questions over a synthetic warehouse with known answers (`tests/nlq_eval/`), run manually against real models (costs money, not in CI).
8. Docs: `docs/ask.md` (setup, privacy, cost, citation format).

## Testing

- CI with `FakeProvider`: scripted tool-call sequences exercise the loop (parallel calls, tool errors, max-call limit, refusal stop reason, missing citations flagged).
- SQL guard tests: writes, `ATTACH`, `read_csv`, `COPY`, very long queries are rejected.
- Offline eval against the real API (opt-in): exact-match or tolerance-match on numeric answers **≥ 85 %**; citation coverage (numbers with valid citations) **≥ 95 %**; median latency and cost per question reported.
- Prompt-cache check: `cache_read_input_tokens > 0` from the second question in a session.

## Risks and open questions

- LLM answers can be wrong while sounding right; the citation requirement and visible tool calls are the main defence. Never let the model compute final numbers without a tool.
- Cost: Opus-class models with many tool calls can be expensive; budgets, Sonnet option, and caching mitigate.
- Data leaves the machine to the model provider; some users (teams) may not allow that. Provide the local-only switch; check provider data-retention terms for your organisation.
- League data licences may forbid sending licensed data to third-party processors; users must check their data agreements.
- Model ids and API behaviour change over time; keep model and beta flags in configuration, not code constants.

## Done when

- [ ] `ASK <GO>` answers questions over the warehouse with streamed text, charts, playlists and clickable citations.
- [ ] Provider interface with Anthropic (default `claude-opus-5-5`) and fake providers; offline mode.
- [ ] SQL safety and loop-limit tests pass in CI; eval script reports accuracy and cost.
- [ ] Privacy and cost documented.
