# Public API and SDK

The server already exposes a REST API (`/api/clips`, `/api/import/*`,
`/api/videos/*`, `/api/jobs/{id}`) and a WebSocket (`/ws/live`), and FastAPI
generates an OpenAPI document at `/openapi.json` and docs at `/docs` by default.
But these are internal endpoints for the web app: unversioned, unauthenticated,
returning view-shaped payloads (for example `frames.bin`, a packed float array
for the viewer). This feature defines a versioned public API (REST + WebSocket)
with API keys, scopes and rate limits, published OpenAPI docs, a Python SDK, and
Excel/Sheets export. It makes court-replay a platform others can build on,
which is how terminals become ecosystems.

**Branch:** feature/public-api-sdk · **Size:** L · **Depends on:** collaboration (users, roles), data-warehouse

## User stories

1. As a developer, I create an API key with read scopes in my account settings and call `GET /v1/players/{id}/shots` from my scripts.
2. As a data scientist, I `pip install court-replay-sdk` and do `cr.clips.frames(clip_id)` to get a pandas DataFrame in court feet.
3. As an integrator, I subscribe to `/v1/stream` for live scores, PBP and alerts with my key.
4. As an analyst, I export any table to Excel, or pull it into Google Sheets via a URL, without code.
5. As an admin, I see per-key usage, revoke keys, and keys are rate-limited so a script cannot take the server down.

## Design

### API surface (`src/court_replay/api_v1/`)
- A separate FastAPI `APIRouter(prefix="/v1")` mounted in `server.create_app`; internal `/api/*` routes stay for the web app and may change freely.
- Resources (JSON, cursor pagination `?cursor=&limit=`, ISO dates, court-feet coordinates documented once):
  - `GET /v1/clips`, `GET /v1/clips/{id}` (metadata from `match.json`), `GET /v1/clips/{id}/frames?format=parquet|csv|json&start=&end=&tracks=` (long format, `FRAME_COLUMNS`), `GET /v1/clips/{id}/events`, `GET /v1/clips/{id}/box`.
  - `GET /v1/games`, `/v1/games/{id}`, `/v1/games/{id}/pbp`, `/v1/games/{id}/box`, `/v1/games/{id}/winprob`.
  - `GET /v1/players`, `/v1/players/{id}`, `/v1/players/{id}/shots`, `/v1/players/{id}/tracking`, `/v1/teams/{id}/lineups`, `/v1/play_types`.
  - `POST /v1/query` (structured `QuerySpec`, same allow-list as `/api/wh/query`).
  - `POST /v1/clips:import` (CSV/SportVU upload; scope `write`), `POST /v1/videos` + `POST /v1/videos/{id}:extract` (scope `extract`), `GET /v1/jobs/{id}`.
- WebSocket `/v1/stream`: auth by `Authorization` header or a `?token=` short-lived ticket from `POST /v1/stream/tickets`; channels `scoreboard`, `pbp:<game_id>`, `alerts`, mirroring `/ws/feed` messages with a `version: 1` envelope.
- Errors: RFC 9457 problem+json (`type, title, status, detail`). Versioning: breaking changes go to `/v2`; additive changes allowed in v1; `Deprecation`/`Sunset` headers.

### Keys, scopes, limits
- `api_keys(id, user_id, prefix, hash, scopes, created_at, last_used_at, expires_at, revoked)` in `app.db` (collaboration). Keys look like `cr_live_<prefix>_<secret>`; only a SHA-256 hash of the secret is stored; shown once at creation.
- Scopes: `read`, `write`, `extract`, `stream`, `query`, `admin`. A key never exceeds its user's role.
- Rate limiting: token bucket per key (default 10 req/s burst 50; `query` 1 req/s; `extract` 5 jobs/day) in-process, or in Redis/Valkey when gpu-scaling's queue is present (shared across workers). Headers `RateLimit-Limit`, `RateLimit-Remaining`, `RateLimit-Reset`; 429 with `Retry-After`.
- Usage: `api_usage(key_id, day, route, count, bytes)` aggregated in memory and flushed every minute.

### OpenAPI and docs
- Curated OpenAPI 3.1 for `/v1` only (`openapi_url="/v1/openapi.json"`, tags, examples, response models with Pydantic), docs at `/v1/docs`; the internal `/docs` can be disabled in production (`COURT_REPLAY_INTERNAL_DOCS=0`).
- Hand-written guide `docs/api/README.md` (auth, coordinates, pagination, rate limits, examples).

### Python SDK (`sdk/python/`, package `court-replay-sdk`)
- Hand-written thin client on `httpx` (BSD-3): `Client(base_url, api_key)`, resources `clips`, `games`, `players`, `teams`, `query`, `jobs`, `stream` (async iterator over the WebSocket via `websockets`, BSD-3); returns pandas DataFrames for tabular endpoints (pandas optional extra), retries with backoff on 429/5xx honouring `Retry-After`.
- Generated models from the OpenAPI document (e.g. `datamodel-code-generator`, MIT) committed to the repo, regenerated in CI and checked for drift.
- Versioned independently (`0.1.x` for API v1); published under MIT.

### Excel and Sheets
- `GET /v1/export/{resource}.xlsx?...` (same filters as the JSON endpoints) built with `openpyxl` (MIT): one sheet per table, typed columns, a "Notes" sheet with definitions and data provenance.
- Google Sheets without OAuth: `GET /v1/export/{resource}.csv?key=<read-only share token>` for `IMPORTDATA()`; share tokens are separate, read-only, per-query and revocable (never a full API key in a spreadsheet URL). A native Sheets add-on is out of scope.
- Web UI: "Export → Excel / CSV link" in the box score, lineups and data panels.

## Implementation steps

1. `api_v1` router skeleton, problem+json errors, pagination helpers, Pydantic response models for clips/events/box.
2. API key model, creation/revocation endpoints and UI in account settings (collaboration's user menu); auth dependency accepting `Authorization: Bearer`.
3. Scope checks and role ceiling; audit log entries for key usage.
4. Token-bucket limiter (in-process), headers, 429s; pluggable Redis/Valkey backend.
5. Clip, game, player, team, query and job resources; frames streaming as Parquet/CSV without loading everything in memory (pyarrow dataset slicing).
6. `/v1/stream` WebSocket with tickets and channels.
7. Curated OpenAPI, `/v1/docs`, guide.
8. Python SDK, generated models, tests against a live `TestClient` server; publish workflow (manual).
9. Excel export and CSV share tokens.
10. Usage dashboard for admins.

## Testing

- Contract tests: the `/v1/openapi.json` document is snapshotted; CI fails on breaking changes (removed fields/paths, type changes) using a diff check (e.g. `oasdiff`, Apache-2.0, as a dev tool).
- Auth/scope matrix tests for every `/v1` route; keys never returned after creation; revoked/expired keys rejected.
- Rate limit tests with a fake clock: burst then 429 with correct `Retry-After`.
- SDK tests: round-trip a demo clip (`cr.clips.frames`) equals `Clip.load().frames`; stream iterator receives scoreboard messages from the replay provider.
- Excel export opens with openpyxl and matches JSON values.

## Risks and open questions

- **Redistribution of league data**: exposing official PBP/box data through a public API can breach the provider's terms; resources sourced from licensed providers can be restricted to internal roles via a per-source `redistributable` flag.
- Exposing the server publicly requires collaboration's auth plus TLS via a reverse proxy; document a production deployment.
- Frames endpoints can be large; enforce limits and stream responses.
- Maintaining backward compatibility costs effort; keep v1 small at first.

## Done when

- [ ] `/v1` REST and stream endpoints with API keys, scopes and rate limits, documented at `/v1/docs`.
- [ ] Python SDK installable, tested, returning DataFrames.
- [ ] Excel export and Sheets-compatible CSV share links.
- [ ] Contract, auth and rate-limit tests in CI.
