# Data warehouse

Today each clip is an island: a folder under `data_dir()/clips/` with
`match.json` and `frames.parquet`, analysed on demand by `server.load_bundle`
(cached in memory by mtime). Nothing answers "all of this player's corner threes
this season" or "every clip of this lineup". The warehouse is a DuckDB database
over Parquet that holds games, teams, players, seasons, clips, events,
possessions and shots, fed by clips (via `stats.analyse`) and by official feeds
(via play-by-play-sync), with a query API and a backfill tool for historical
data. In a Bloomberg-style terminal the warehouse is the security master and
history database: every panel, model, search and the natural-language agent
query it.

**Branch:** feature/data-warehouse · **Size:** L · **Depends on:** play-by-play-sync

## User stories

1. As an analyst, every clip I import or extract is indexed automatically, and I can list clips by team, player, date or event type.
2. As an analyst, I can query season-level tables (games, box scores, PBP) next to tracking-derived events with SQL or a structured API.
3. As a data engineer, I run `court-replay warehouse backfill --season 2015-16` to load historical games from a configured provider, resumably.
4. As a model builder (shot quality, win probability), I get a stable, versioned training table without re-parsing clips.

## Design

### Storage layout
- `data_dir()/warehouse/warehouse.duckdb`: catalogue and small dimension tables.
- `data_dir()/warehouse/parquet/<table>/season=<s>/part-*.parquet`: large fact tables, Hive-partitioned, written by the ingest jobs and exposed as DuckDB views (`read_parquet(..., hive_partitioning=true)`). Tracking frames are **not** copied; the `clip_frames` view reads each clip's `frames.parquet` in place by path.
- Schema migrations: `src/court_replay/warehouse/migrations/NNN_*.sql`, applied in order and recorded in `schema_version`.

### Tables (core)
- `teams(team_id, abbr, name, conference, colour)`; `players(person_id, name, birth_date?, height_in?, position)`; `seasons(season, start_date, end_date, type)`.
- `games(game_id, season, date, home_team_id, away_team_id, home_score, away_score, status, source)`.
- `rosters(game_id, team_id, person_id, number, starter)`.
- `boxscores(game_id, person_id, team_id, minutes, pts, … , plus_minus, source)` (official) and `tracking_box(clip_id, track_id, person_id?, …)` mirroring `analyse()["box"]`.
- `pbp(game_id, event_num, period, game_clock, …)` (canonical schema from `feeds/schema.py`).
- `clips(clip_id, path, title, source, fps, n_frames, game_id?, period?, start_game_clock?, end_game_clock?, has_video, home_team_id?, away_team_id?, ingested_at, analysis_version)`.
- `clip_tracks(clip_id, track_id, role, person_id?, name, number)`.
- `events(clip_id, idx, type, frame, end_frame, team, track_id, person_id?, x, y, x2, y2, result, points, three, distance, contest_ft, assist_track, official_event_num?, origin)` from `analyse()["events"]` plus reconciliation.
- `shots` (view over `events` where `type = 'shot'`, joined with PBP when matched) and `possessions(clip_id, poss_idx, team, start_frame, end_frame, points, outcome)` derived from `analyse()["possession"]` runs.
- Feature tables added by later features register themselves (e.g. `shot_xp`, `play_types`, `matchups`, `stints`) through the same migration mechanism.

### Modules
- `src/court_replay/warehouse/__init__.py`: `connect(read_only=True)` with a process-wide lock for writes (DuckDB allows one writer process).
- `warehouse/ingest.py`: `ingest_clip(clip_dir)` (runs `stats.analyse`, writes clip/track/event/possession rows, idempotent by `clip_id` + `analysis_version`), `ingest_game(provider, game_id)` (games, rosters, box, PBP).
- `warehouse/backfill.py`: date-range/season iteration over a `PbpProvider`, a `backfill_state` table (game_id, status, attempts, error), resumable, rate-limited.
- `warehouse/query.py`: a small structured query layer (`QuerySpec`: table, filters, group_by, metrics, order, limit) compiled to parameterised SQL with an allow-list of tables/columns; raw SQL allowed only read-only and with a timeout.
- `analysis_version` constant in `stats.py` bumped whenever heuristics change, so `ingest_clip` re-derives stale rows.

### API
- `GET /api/wh/tables` → schema (names, columns, types, descriptions).
- `POST /api/wh/query` body `QuerySpec` JSON → `{columns, rows, sql, elapsed_ms}`; `format=csv|parquet|json`.
- `POST /api/wh/sql` body `{"sql": "...", "limit": 10000}` → read-only connection, `SET statement_timeout`-style limit via a watchdog thread; disabled when auth is on unless role ≥ analyst.
- `GET /api/wh/players/{person_id}`, `/teams/{team_id}`, `/games/{game_id}` convenience endpoints.
- `POST /api/wh/ingest/clip/{clip_id}`, `POST /api/wh/backfill` (job) and `GET /api/wh/backfill/status`.
- Hooks: `server.make_demo`, `import_*_route`, extract jobs and `/ws/live` `save` call `ingest_clip` after `clip.save`; `delete_clip` removes rows.

### CLI
`court-replay warehouse init|ingest <clip...>|ingest-all|backfill --provider csv|fake|nba_cdn --season 2015-16 [--from --to]|query "<sql>"|vacuum`.

### UI
- Library page (`app.js` `library()`): filter bar (team, player, date, has video, source) backed by `/api/wh/query` on `clips`.
- New `#/data` page (`web/js/data.js`): table browser and SQL console with results grid, CSV download; this becomes the terminal's `SQL <GO>` panel.

### Libraries (licences)
DuckDB (MIT), PyArrow (Apache-2.0, already a dependency), pandas (BSD-3, already). Optional Polars (MIT) for fast transforms.

## Implementation steps

1. Add `duckdb` to dependencies (it is small and wheels exist for all platforms) and `src/court_replay/warehouse/` with `connect`, migrations runner, `001_core.sql`.
2. `analysis_version` in `stats.py`; `ingest_clip` with idempotent upsert (delete-then-insert by `clip_id` in a transaction).
3. Possession table derivation from `possession_team` runs, with points from made shots.
4. `ingest_game` from a `PbpProvider` (games, rosters, box, PBP), linking `clips.game_id` when a clip has `sync.json`.
5. Backfill loop with state table, retries, rate limiting; CLI.
6. `query.py` `QuerySpec` compiler with allow-lists and parameter binding; read-only raw SQL with timeout.
7. Server routes and ingest hooks after every clip save/delete.
8. Library filters in `app.js`; `#/data` page.
9. Docs: `docs/warehouse.md` (table reference, which columns are official vs tracking-derived).
10. Benchmarks: ingest 100 synthetic 120 s clips; target query latency.

## Testing

- Ingest demo clips (seeds 0–9): row counts equal `len(analyse()["events"])` etc.; re-ingest is idempotent; changing `analysis_version` re-derives.
- Totals check: `SUM(points)` per team per clip from `events` equals `analyse()["teams"][team]["points"]`.
- Backfill with the fake provider: 50 games, kill mid-way, resume completes without duplicates.
- Query layer: rejects unknown columns, SQL injection attempts in filter values, writes via `/api/wh/sql`.
- Performance: 1,000 clips / 1M events, typical aggregations **< 300 ms** on a laptop.

## Risks and open questions

- DuckDB single-writer: the API server and a backfill CLI cannot write concurrently. Route writes through the job queue (gpu-scaling) or a writer lock file; readers use read-only connections.
- Historical data rights: a backfill from unofficial NBA endpoints is subject to their terms and rate limits; default to the CSV/fake providers and document that users must have rights to the data they load. Do not bundle league data.
- SportVU 2015–16 logs circulating on GitHub have no clear licence; the app supports importing them but should not redistribute them.
- Tracking frames stay in clip folders; if a user moves or deletes folders outside the app, `clips.path` goes stale: add a `warehouse doctor` check.

## Done when

- [ ] Every new or changed clip is indexed automatically; library filters use the warehouse.
- [ ] Backfill from a provider is resumable and idempotent.
- [ ] `/api/wh/query` and read-only SQL work with allow-lists and timeouts.
- [ ] Table reference documented; totals tests pass.
