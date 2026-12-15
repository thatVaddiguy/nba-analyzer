# Live game feed

The live page today is video-only: `/ws/live` takes JPEG frames, detects and
tracks people, and keeps running stats for one camera. A terminal needs the
whole slate: every game being played today, scores, clocks and play-by-play
updating continuously, whether or not anyone has video. This feature adds a
scoreboard/ticker of today's games and streams play-by-play into the app as a
data source independent of video, built on the provider interface from
play-by-play-sync. It is the "market data feed" of the basketball terminal: the
ticker on top of every screen, the source for alerts and win probability, and
the clock that live video can be synced against.

**Branch:** feature/live-game-feed · **Size:** M · **Depends on:** play-by-play-sync

## User stories

1. As a user, I open the app and see a ticker with every game today (teams, score, period, clock, status) that updates by itself.
2. As an analyst, I click a game and get a live game page: scorebug, play-by-play stream, live box score, team comparison, without any video.
3. As a live-overlay user, I link my camera session to a live game so the overlay shows the official score/clock and names.
4. As a developer, I can run the whole feed offline from a recorded replay file for demos and tests.

## Design

### Server components
- `src/court_replay/feeds/live.py`: `LiveFeedHub`, an asyncio service started in `create_app()` (FastAPI lifespan) when `COURT_REPLAY_LIVE_FEED` names a provider. It polls the provider's scoreboard every `poll_s` (default 15 s idle, 5 s for in-progress games, with jitter), and each in-progress game's PBP incrementally (by last `event_num`), diffing snapshots into typed updates.
- Uses `PbpProvider` from `feeds/base.py`; extend the protocol with `scoreboard(date) -> list[GameState]` and `pbp_since(game_id, after_event_num)`. Providers: `fake.py` (synthetic games advanced in simulated time from `synthetic.py`), `replay_provider.py` (replays a recorded NDJSON log at 1×–20× speed), `nba_cdn.py` (opt-in, see Risks).
- `GameState` (`feeds/schema.py`): `game_id, status (scheduled|live|halftime|final|postponed), period, game_clock, home/away {id, abbr, name, score, timeouts, fouls, bonus}, possession (if provided), start_time_utc, last_event_num, updated_at`.
- Persistence: append every update as NDJSON to `data_dir()/feeds/live/<date>/<game_id>.ndjson` (also the recording format for `replay_provider`). When data-warehouse lands, a writer flushes finished games into it.

### API
- `GET /api/live/games?date=YYYY-MM-DD` → `[GameState]`.
- `GET /api/live/games/{game_id}` → `{state, pbp: [PbpEvent], box: [BoxScore rows]}`.
- WebSocket `/ws/feed`: client sends `{"type": "subscribe", "games": ["*"] | [ids], "pbp": true}`; server sends `{"type": "scoreboard", "games": [...]}` on connect, then `{"type": "game", "state": {...}}` on change and `{"type": "pbp", "game_id", "events": [...]}` per batch, `{"type": "heartbeat", "t"}` every 15 s. Separate from `/ws/live` (which stays the video channel).
- `/ws/live`: new client message `{"type": "link_game", "game_id": "..."}`; `LiveSession` then attaches the latest `GameState` to each `result` as `game: {score, period, clock}` and uses the official roster for names.
- CLI: `court-replay feed record --provider nba_cdn --date today -o feed.ndjson`, `court-replay feed replay feed.ndjson --speed 5` (serves it).

### UI
- New `web/js/ticker.js`: a slim, horizontally scrolling bar mounted by `app.js` above every page (library, replay, live), showing games from `/ws/feed`; flashes on score change; click → `#/game/{id}`.
- New route `#/game/{id}` → `web/js/game.js`: scorebug (reuse the scorebug CSS from `replay.js`), PBP list (same row component as `playsPanel`, extracted into `web/js/plays.js`), live box score table (same columns as `boxPanel`), team comparison bars (same as `teamsPanel`). Keyboard: `[`/`]` to switch games.
- `live.js`: "Link to game" select in the side panel, official score in the panel header.
- The ticker and game page become panels in terminal-workspace later.

## Implementation steps

1. Extend `feeds/schema.py` with `GameState`; extend `PbpProvider` with `scoreboard` and `pbp_since`; implement them in `fake.py` and `csv_provider.py` (static).
2. NDJSON recording format and `replay_provider.py` with speed control; a small recorded fixture under `tests/data/feed_sample.ndjson` (synthetic, not real NBA data).
3. `LiveFeedHub`: polling loop, diffing, backoff on errors (exponential, capped), per-provider rate limiter from `feeds/cache.py`.
4. FastAPI lifespan hook in `server.create_app` to start/stop the hub; `capabilities` reports `live_feed: provider|null`.
5. REST endpoints `/api/live/games`, `/api/live/games/{id}`.
6. `/ws/feed` with subscriptions, fan-out via per-connection `asyncio.Queue` (drop oldest when a slow client falls behind, then resend a full `scoreboard`).
7. `link_game` in the `/ws/live` handler and `LiveSession` (store `game_state` and roster).
8. `ticker.js`, `game.js`, `plays.js` extraction (shared by `replay.js`), routing in `app.js`.
9. CLI `feed record` / `feed replay`.
10. `nba_cdn.py` scoreboard/PBP live support behind explicit opt-in; document the terms caveat in the README.
11. Docs: `docs/feed.md` with the WS protocol (mirroring `docs/live.md`).

## Testing

- `replay_provider` + `fake` provider drive the hub in tests with a fake clock: every score change in the fixture produces exactly one `game` message; PBP events arrive in order with no duplicates or gaps (check `event_num` continuity).
- WebSocket test with `TestClient` (as in `test_live.py::test_websocket_protocol`): subscribe, receive scoreboard, receive pbp batches, heartbeat.
- Slow-consumer test: a client that does not read gets a resync `scoreboard` rather than unbounded memory growth.
- Latency target with the replay provider: provider change → client message **< 500 ms** p95 in-process.
- Provider failure: 5xx/timeouts back off and the UI shows "stale since hh:mm".
- Corrections: a fixture that edits a past event's scorer yields one `pbp_correction` and an updated box score.
- Date handling: a fixture straddling midnight UTC keeps games on the league's (US Eastern) date.
- `link_game`: a `/ws/live` session linked to a fixture game includes `game.score` in each `result`, and `to_clip` writes official team names.

## Risks and open questions

- **Data rights**: real-time NBA data is a licensed product. The public nba.com JSON endpoints are unofficial, undocumented and governed by NBA.com terms that restrict commercial use and automated access; they may block or throttle. Default to the fake/replay providers, make network providers opt-in with conservative polling, and support a licensed vendor adapter for production use. Do not redistribute fetched data via the public API without rights.
- Polling granularity means updates lag the real game by 5–30 s; label it "near real time".
- Corrections: providers edit or delete past events (scorer changes). Diff by `event_num` and emit `{"type": "pbp_correction"}` rather than assuming append-only.
- Time zones: "today" must be the league's date (US Eastern), not the server's.

## Done when

- [ ] Ticker shows today's games and updates live from the fake and replay providers, with an opt-in real provider.
- [ ] `#/game/{id}` page shows scorebug, streaming PBP and live box score with no video.
- [ ] Live overlay can link to a game and show the official score.
- [ ] `/ws/feed` protocol documented and covered by tests.
