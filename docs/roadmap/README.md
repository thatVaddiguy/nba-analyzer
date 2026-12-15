# court-replay roadmap

Implementation plans for growing court-replay from a single-clip replay viewer into
"the Bloomberg terminal of NBA analytics": every game, clip and model in one
keyboard-first workspace, live and historical, with the evidence one click away.

Each plan is one feature branch (`feature/<slug>`) and follows the same structure:
summary, user stories, design, implementation steps, testing, risks, and
acceptance checklist. The plans are written against the code as it is today
(`tracking.py` clip format, `stats.py` heuristics, `synthetic.py` ground truth,
`extract/` pipeline, `live.py`, `server.py`, the vanilla-JS viewer in `web/js/`).

## Index

| # | Feature | Branch | Size | Depends on | Summary |
| --- | --- | --- | --- | --- | --- |
| 1 | [Auto-calibration](auto-calibration.md) | `feature/auto-calibration` | L | none | Detect court lines/keypoints to fit the homography with no clicks; re-anchor after cuts, offline and live. |
| 2 | [Player identification](player-identification.md) | `feature/player-identification` | L | none | Jersey-number OCR + rosters put names on tracks; re-ID stitches fragments across occlusions and cuts. |
| 3 | [Ball 3D tracking](ball-3d-tracking.md) | `feature/ball-3d-tracking` | L | none | Dedicated ball detector and gravity-constrained flight fitting for arcs, release angle, entry angle and depth. |
| 4 | [Pose estimation](pose-estimation.md) | `feature/pose-estimation` | L | none | Skeletons for shooting form, jump height, landing/fatigue proxies and wrist-based ownership. |
| 5 | [Play-by-play sync](play-by-play-sync.md) | `feature/play-by-play-sync` | L | none | Provider interface for official PBP/box data; align to clips by clock or event sequence; reconcile with tracking events. |
| 6 | [Live game feed](live-game-feed.md) | `feature/live-game-feed` | M | play-by-play-sync | Ticker of today's games and streaming PBP over `/ws/feed`, independent of video. |
| 7 | [Data warehouse](data-warehouse.md) | `feature/data-warehouse` | L | play-by-play-sync | DuckDB/Parquet store of games, players, clips, events and possessions; query API; resumable backfill. |
| 8 | [Shot quality model](shot-quality-model.md) | `feature/shot-quality-model` | M | data-warehouse | Expected points per shot and shot-making above expectation, with explanations. |
| 9 | [Play type classifier](play-type-classifier.md) | `feature/play-type-classifier` | L | data-warehouse | Screens, PnR, iso, post-up, handoffs, cuts, transition from tracking; PPP by play type. |
| 10 | [Defensive analytics](defensive-analytics.md) | `feature/defensive-analytics` | L | data-warehouse | HMM matchups, switches, help, closeouts, contests, rim protection, gravity. |
| 11 | [Lineup analytics](lineup-analytics.md) | `feature/lineup-analytics` | M | data-warehouse, play-by-play-sync | Stints, on/off, ratings, plus-minus and lineup comparison with sample-size shrinkage. |
| 12 | [Win probability](win-probability.md) | `feature/win-probability` | M | data-warehouse, live-game-feed | Calibrated live WP, leverage and WPA on ticker, scorebug and timeline. |
| 13 | [Similarity search](similarity-search.md) | `feature/similarity-search` | L | data-warehouse, play-type-classifier | Role-aligned possession and player embeddings; "plays like this", "players like this", sketch search. |
| 14 | [Clip search](clip-search.md) | `feature/clip-search` | M | data-warehouse, play-type-classifier | Query → faceted results → playlists of synced video + replay, with export. |
| 15 | [Terminal workspace](terminal-workspace.md) | `feature/terminal-workspace` | XL | none | Docking multi-panel desk with command line (`CURRY <GO> SHOT`), link groups, layouts, watchlists. |
| 16 | [Alerts](alerts.md) | `feature/alerts` | M | live-game-feed, data-warehouse | Rule and anomaly alerts (runs, fouls, lineups, streaks, fatigue proxies) to UI and signed webhooks. |
| 17 | [Natural-language query](natural-language-query.md) | `feature/natural-language-query` | L | data-warehouse | `ASK <GO>`: Claude tool-use agent (default `claude-opus-5-5`) over the warehouse with cited answers, behind a provider interface. |
| 18 | [Scouting reports](scouting-reports.md) | `feature/scouting-reports` | M | data-warehouse, shot-quality-model, play-type-classifier, natural-language-query (optional) | HTML/PDF team, player and game reports with charts and a fact-checked LLM summary. |
| 19 | [Projections and props](projections-and-props.md) | `feature/projections-and-props` | M | data-warehouse, play-by-play-sync | Player/team projections with intervals; optional comparison with user-supplied lines. |
| 20 | [Collaboration](collaboration.md) | `feature/collaboration` | XL | none | Accounts, roles, auth on every route, saved telestration, comments, shared playlists. |
| 21 | [Public API and SDK](public-api-sdk.md) | `feature/public-api-sdk` | L | collaboration, data-warehouse | Versioned `/v1` REST/WebSocket API with keys and rate limits, OpenAPI docs, Python SDK, Excel/Sheets export. |
| 22 | [Multi-camera fusion](multi-camera-fusion.md) | `feature/multi-camera-fusion` | XL | none (better after auto-calibration, ball-3d-tracking) | Sync and fuse several camera angles into one more complete track set; triangulate the ball. |
| 23 | [GPU scaling](gpu-scaling.md) | `feature/gpu-scaling` | L | none | Durable job queue and workers, batched GPU inference shared by live streams, compose GPU profile. |

"Depends on" lists hard dependencies. Soft ones (a feature works better when
another has landed) are noted inside each plan.

## Suggested build order

### Phase 1 — Foundations
**play-by-play-sync, data-warehouse, terminal-workspace, gpu-scaling**

- The warehouse is a hard dependency of ten other features, and it needs the
  canonical PBP schema and provider interface from play-by-play-sync to backfill
  official data. Build those two first, in that order.
- terminal-workspace has no dependencies but requires refactoring the large
  `replay.js` closure into panels. Doing it early means every later feature
  ships as a panel instead of being bolted onto the old tabbed side panel, and
  avoids refactoring around a dozen new tabs later.
- gpu-scaling replaces the single-thread `_executor`/in-memory `_jobs` with a
  durable queue. Backfill, model training and all of Phase 2's computer vision
  are long-running jobs; a queue first avoids reworking each of them.

### Phase 2 — Better tracking from video (parallel)
**auto-calibration, player-identification, ball-3d-tracking, pose-estimation**

- Independent of each other and of Phase 1, so they can run in parallel with
  separate owners (they could even start during Phase 1).
- They raise the quality of footage and live tracking that every analytics
  feature consumes. Suggested internal order: auto-calibration first (others
  re-use its per-frame `camera.parquet`), then ball-3d-tracking (its
  `projection.py` camera model is reused by pose and multi-camera), then
  player-identification and pose-estimation.
- Each extends `tests/broadcast.py` (full court markings, cuts, numbers, a true
  projection camera, stick figures); coordinate those test-harness changes.

### Phase 3 — Core analytics
**live-game-feed, shot-quality-model, play-type-classifier, defensive-analytics, lineup-analytics**

- All need the warehouse (Phase 1). live-game-feed also reuses play-by-play-sync
  providers. lineup-analytics needs player identification for footage clips
  (Phase 2); SportVU clips work without it.
- play-type-classifier comes before Phase 4 because both similarity-search and
  clip-search depend on it. Several features add opt-in behaviours to
  `synthetic.py` (screens, switches, substitutions, contest effects); keep them
  opt-in so existing seeds and tests stay stable.

### Phase 4 — Live intelligence and discovery
**win-probability, alerts, clip-search, similarity-search, natural-language-query, collaboration**

- win-probability and alerts need the live feed (Phase 3); alerts can use WP.
- clip-search and similarity-search need play types (Phase 3) and share the
  playlist component.
- natural-language-query is most useful once the warehouse holds Phase 3's
  tables, which become its tools.
- collaboration has no hard dependency but belongs here: it must land before
  anything exposes the server beyond localhost (public API), and it gives
  playlists, layouts and annotations owners and sharing.

### Phase 5 — Outputs and platform
**scouting-reports, projections-and-props, public-api-sdk, multi-camera-fusion**

- scouting-reports composes shot quality, play types, lineups, defence and the
  NLQ provider, so it comes last among the analytics.
- projections-and-props benefits from all Phase 3 rates.
- public-api-sdk needs collaboration's users and roles for API keys, and is most
  valuable once the data model has settled, which keeps `/v1` stable.
- multi-camera-fusion is XL, serves users with several camera angles, and is
  much easier after auto-calibration, ball-3d-tracking and gpu-scaling.

## Cross-cutting notes

- **Data rights.** Several plans touch NBA data and broadcast footage. Network
  providers for official data are opt-in, rate-limited and documented as subject
  to their owners' terms; no league data is bundled; synthetic data drives CI.
- **Ground truth.** Wherever possible tests use `synthetic.py` and
  `tests/broadcast.py`, extended with opt-in behaviours, with explicit metric
  thresholds in each plan.
- **No build step.** Front-end work stays vanilla ES modules on Canvas 2D, as
  today.
- **Clip format.** New per-clip data goes into optional files or optional
  columns so `FORMAT_VERSION = 1` clips keep loading.

## A note on sizes

Sizes are rough estimates of engineering effort for one experienced developer,
meant only for relative planning: **S** ≈ days, **M** ≈ 1–2 weeks, **L** ≈ 3–6
weeks, **XL** ≈ 2+ months. Computer-vision features in particular can grow
substantially once they meet real footage; re-estimate after each feature's
first spike.
