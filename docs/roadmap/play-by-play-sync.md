# Play-by-play sync

Every stat in the app comes from positions alone (`stats.py` notes say so, and the
scorebug in `replay.js` reads "tracking-derived score"). Official play-by-play
(PBP) and box-score feeds know the real score, the shooter's name, free throws,
fouls, timeouts and substitutions, but nothing about positions. This feature
ingests PBP and box scores, aligns them to tracking clips by game clock or by
event sequence, and reconciles the two: official events get positions and
contest distances; heuristic events get real names and outcomes; disagreements
are surfaced. It is the bridge between court-replay's tracking world and the
league's official record, which the terminal's warehouse, lineups, win
probability and search all rely on.

**Branch:** feature/play-by-play-sync · **Size:** L · **Depends on:** none

## User stories

1. As an analyst, I import a SportVU game and its PBP; the scorebug shows the real score and clock, and the Plays tab shows official descriptions ("Curry 26' 3PT Jump Shot (3 PTS) (Green 5 AST)").
2. As an analyst, each official shot gets its tracking location, closest defender distance and an "x/y from tracking" marker; each heuristic shot shows whether the official record agrees.
3. As a data engineer, I can plug in a different PBP provider (a licensed vendor or a CSV export) without touching alignment code.
4. As a reviewer, I see a reconciliation report: matched, official-only, tracking-only events, and the clock offset used.

## Design

### Canonical PBP schema (`src/court_replay/feeds/schema.py`)
`PbpEvent` dataclass / parquet `pbp.parquet` columns: `game_id, event_num, period, game_clock (s), wall_clock (optional ISO), team (home|away|null), person_id, person_name, event_type (shot|free_throw|rebound|turnover|foul|violation|substitution|timeout|jump_ball|period_start|period_end|other), sub_type, made (bool|null), points, shot_x_ft, shot_y_ft (provider coords converted to court feet, centre origin), assist_person_id, steal_person_id, block_person_id, home_score, away_score, description, raw (JSON string)`.
`BoxScore` parquet `boxscore.parquet`: `game_id, person_id, team, name, number, starter, minutes, pts, fgm, fga, tpm, tpa, ftm, fta, oreb, dreb, ast, stl, blk, tov, pf, plus_minus`.
`Game` record: `game_id, date, season, home/away team ids, abbreviations, names, final score, status`.

### Providers (`src/court_replay/feeds/`)
- `base.py`: `PbpProvider` protocol: `games(date) -> list[Game]`, `pbp(game_id) -> list[PbpEvent]`, `boxscore(game_id)`, `roster(game_id)`; `Capabilities` (live?, historical?, shot coordinates?).
- `csv_provider.py`: canonical CSV/parquet import (always available, the default).
- `nba_cdn.py`: optional adapter for the NBA's public JSON endpoints used by nba.com (e.g. `cdn.nba.com/static/json/liveData/playbyplay/playbyplay_<gameId>.json`) and/or the community `nba_api` package; **disabled by default** and gated by an explicit setting because terms are unclear (see Risks).
- `fake.py`: deterministic provider generating PBP from `synthetic.py` `Truth` (for tests and the demo).
- Licensed vendors (e.g. Sportradar) can be added as further adapters; none is bundled.
- `cache.py`: on-disk cache under `data_dir()/feeds/<provider>/` with rate limiting (token bucket, default 1 request/2 s) and ETag/If-Modified-Since handling.

### Alignment (`src/court_replay/sync.py`)
- **Clock path** (SportVU, any clip with `clock.parquet` game_clock): map each PBP event to the first frame with the same `period` and `game_clock` ≤ event clock; refine within ±3 s by matching event type (e.g. PBP shot to the nearest heuristic shot `frame`).
- **Sequence path** (footage/live clips without a game clock): dynamic programming alignment (Needleman–Wunsch style) between the heuristic event sequence (`shot made/missed`, `rebound`, `turnover`) and PBP events, with a single clock offset + drift fitted by robust regression on matched pairs. Optional user hint: "this clip starts at Q2 7:41".
- Output `sync.json` in the clip folder: `{provider, game_id, method, offset_s, drift, matched: [{pbp_event_num, frame, heuristic_index, score}], unmatched_pbp: [...], unmatched_tracking: [...]}` and `pbp.parquet` (the slice of events covering the clip, with a `frame` column).

### Reconciliation (`src/court_replay/reconcile.py`)
- Merged event list where each event has `origin: "official" | "tracking" | "both"`, official fields (names, points, assists, fouls) and tracking fields (`x, y, contest, end_frame`).
- Score: per-frame official score from PBP replaces `ClipModel.derive()`'s tracking score when synced; the tracking score is kept as `score_tracking` for comparison.
- Track ↔ person mapping: SportVU `track_id` already equals NBA `playerid` (`importers.clip_from_sportvu`), so `person_id` = `track_id`. For footage, matched shots vote "shooter track → person_id", feeding player-identification.

### API
- `POST /api/clips/{id}/pbp` (multipart CSV/parquet upload, or JSON `{"provider": "nba_cdn", "game_id": "0021500495"}`) → job; runs fetch + sync.
- `GET /api/clips/{id}/pbp` → merged events + `sync.json` summary; `DELETE` to unlink.
- `GET /api/feeds/providers`, `GET /api/feeds/games?date=YYYY-MM-DD&provider=...`.
- `analyse()` result keeps `events`; `load_bundle` adds `official` (merged events), `official_clock`, `sync` when present.
- CLI: `court-replay pbp fetch <game_id> --provider nba_cdn -o data/pbp/`, `court-replay pbp sync <clip> --pbp file.csv`.

### UI
- `replay.js` scorebug: official score/clock with a small "official" tag, falling back to tracking.
- `playsPanel`: source filter (Official / Tracking / Both), badges for mismatches, official descriptions; foul, free-throw, timeout and substitution rows (new icons).
- New **Sync** section in `teamsPanel` ("About this clip"): provider, offset, match rate, button to re-sync with a clock hint.
- `shotsPanel`: toggle "official shots with tracking location".

## Implementation steps

1. `feeds/schema.py` with dataclasses, parquet schemas and court-coordinate conversion helpers (provider coords → feet, centre origin, `+x` to the right rim).
2. `feeds/base.py` protocol, `csv_provider.py`, `fake.py` (PBP from `Truth`: shots with clock from `clock.parquet`, rebounds, steals as turnovers).
3. `feeds/cache.py` with rate limiting; `nba_cdn.py` adapter behind `COURT_REPLAY_ENABLE_NBA_CDN=1`.
4. `sync.py` clock path; unit tests with the demo clip and fake PBP.
5. `sync.py` sequence path with offset/drift fit; tests with clock removed and a random offset.
6. `reconcile.py` merged events and per-frame official score.
7. Persist `pbp.parquet`, `sync.json` in the clip folder; `Clip.save` already preserves extra files.
8. Server endpoints and `load_bundle` additions; invalidate `_cache` on sync.
9. CLI subcommands in `cli.py`.
10. UI: scorebug, Plays filters/badges, Sync section, shot toggle.
11. Docs: `docs/pbp.md` for the schema and providers; README "How the stats work" updated.

## Testing

- Fake provider on demo seeds 0–4: clock-path match rate **100 %** for shots; sequence path with clock removed and a random offset in [−30, 30] s recovers the offset within **±0.2 s** and matches **≥ 95 %** of shots.
- Noise robustness: drop 20 % of heuristic events and add 10 % spurious ones; matched-pair precision ≥ 95 %.
- SportVU fixture (`tests/test_importers._game`) plus a hand-written PBP: `person_id` mapping and official score per frame.
- Reconciled box score equals the provider box score for synced full games.

## Risks and open questions

- **Terms of use**: NBA.com/stats and cdn.nba.com endpoints are unofficial, undocumented, can change without notice, may block cloud IPs, and their terms of use restrict commercial reuse. `nba_api` is an MIT-licensed client, but that licence does not cover the data. Ship them disabled, rate-limited, for personal use, and recommend a licensed provider for anything commercial.
- PBP clocks are rounded (tenths of a second at best) and some events (e.g. rebounds) are logged late; alignment must tolerate ±2 s.
- Clips extracted from footage have no game clock; scoreboard OCR would help and is a possible follow-up, not in scope.
- PBP shot coordinates use provider-specific axes and units; verify each adapter with known shots.

## Done when

- [ ] A SportVU clip synced with PBP shows the official score, names and descriptions, with ≥ 95 % shot matching.
- [ ] Footage-like clips without a clock align by sequence in tests.
- [ ] Providers are pluggable; CSV works offline; network providers are opt-in.
- [ ] Reconciliation report is visible in the viewer and via the API.
