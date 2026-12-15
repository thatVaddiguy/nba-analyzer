# Lineup analytics

Basketball decisions are made five players at a time, but court-replay only
reports per-player and per-team totals (`analyse()["box"]`, `["teams"]`). Lineup
analytics splits time into stints (intervals where the same ten players are on
the floor) and reports minutes, possessions, points for/against, offensive,
defensive and net rating per 100 possessions, plus-minus, on/off splits, and
lineup-vs-lineup comparisons, combining official substitutions (play-by-play)
with tracking (who is actually on the floor) and tracking-derived context such
as spacing. In the terminal, lineups are first-class instruments: you can
watchlist them, compare them side by side and query them in English.

**Branch:** feature/lineup-analytics · **Size:** M · **Depends on:** data-warehouse, play-by-play-sync (player-identification for footage)

## User stories

1. As a coach, I see every five-man unit used this season with minutes, net rating and possessions, sortable, with sample-size warnings.
2. As an analyst, I pick a player and see on/off: team net rating, pace, spacing and shot profile with him on vs off the floor.
3. As an analyst, I compare two lineups side by side (ratings, play types, shot quality, spacing) and jump to their stints' clips.
4. As a viewer of a single clip, a scorebug strip shows the current lineups and each player's +/- in the clip.

## Design

### Stint derivation (`src/court_replay/lineups.py`)
- **From PBP** (authoritative for full games): start from starters in `rosters` (`starter = true`), apply `substitution` events in order; stints break at substitutions and period starts. Possessions per stint from PBP (field-goal attempts, turnovers, free-throw trips, offensive rebounds; the standard possession estimate as a fallback).
- **From tracking** (clips, especially footage/live): per frame, the set of observed home/away player tracks with `person_id` (SportVU track_id is the NBA person id; footage needs player-identification). A stint changes when the on-court set changes and stays changed for ≥ 3 s (debounce, ignoring brief occlusions where `observed` is false). Possessions from `possession_team` runs; points from events or synced official score.
- Merge: when a clip is synced to PBP, PBP stints win and tracking checks them (players present in tracking but not in PBP lineup are flagged).

### Metrics
- Per stint: duration, possessions (for/against), points for/against, plus-minus; tracking extras when available: average spacing (`stats.spacing`), shot quality xPTS (shot-quality-model), play-type mix (play-type-classifier), distance run.
- Per lineup (unordered set of 5 person_ids, key = sorted ids joined): sums and ratings: ORtg = 100·PF/poss, DRtg = 100·PA/poss, Net, pace.
- On/off per player: team ratings with the player on vs off within the same games; two-man and three-man combinations.
- Sample size: show possessions and an empirical-Bayes shrunk net rating (shrink toward team average with prior strength ~ 300 possessions) alongside raw numbers.

### Data model
- Warehouse tables: `stints(game_id?, clip_id?, team_id, stint_idx, start_period, start_clock, end_period, end_clock, start_frame?, end_frame?, p1..p5, opp1..opp5, poss_for, poss_against, pts_for, pts_against, source)`, `lineups` view grouping by the sorted five; `onoff_season` materialised view.
- Clip bundle: `lineups: [{start_frame, end_frame, home: [track_ids], away: [track_ids], pts_home, pts_away}]` and per-player `plus_minus` in `box` rows.
- API: `GET /api/clips/{id}/lineups`; `GET /api/wh/lineups?team=&season=&min_poss=&size=5|3|2` → rows; `GET /api/wh/onoff/{person_id}?season=`; `POST /api/wh/lineups/compare` body `{"a": [ids], "b": [ids], "season": "..."}` → metrics + stint list (with clip ids/frames for playlists).

### UI
- `replay.js` scorebug: a lineup strip (five numbers per team) under the score; box score gains a `+/-` column.
- New **Lineups** tab in the replay side panel: stints of this clip with ratings; click a stint to loop it (`S.loop` already exists).
- New `web/js/lineups.js` page/panel: sortable lineup table with shrunk vs raw net rating, on/off view per player, two-lineup comparison (bars like `teamsPanel`). Becomes `LINE <GO>` in terminal-workspace.

## Implementation steps

1. `lineups.py` PBP stint builder with tests on hand-written PBP (starters, subs during free throws, period starts).
2. Tracking stint builder with debounce; requires `person_id` on tracks (SportVU now, footage via player-identification).
3. Possession counting per stint (tracking runs; PBP estimate formula as fallback) and points attribution.
4. Merge/check logic when both sources exist; mismatch flags.
5. Warehouse migration (`stints`, views) and ingest for clips and games.
6. Metrics including empirical-Bayes shrinkage, on/off, 2/3-man combos.
7. API endpoints.
8. Synthetic substitutions: opt-in `subs=True` in `synthetic.py` adding bench players (new track ids) swapped in at dead balls (after made shots), recorded in `Truth.subs`; default off.
9. UI: lineup strip and +/- in `replay.js`; Lineups tab; `lineups.js` page.
10. Docs: `docs/lineups.md` with definitions and caveats about sample size.

## Testing

- Synthetic with `subs=True`: tracking stints match `Truth.subs` boundaries within **±1 s** for **100 %** of substitutions; plus-minus per player equals the truth computed from scripted makes.
- PBP fixture: stints and possessions match hand-computed values; sum of stint points equals final score.
- On/off identity: for each team-game, on-minutes + off-minutes = game minutes; Σ player plus-minus = 5 × team margin.
- Shrinkage: lineups with few possessions move toward the team mean; large-sample lineups barely move.
- Occlusion robustness: hiding one player (`observed = false`) for 2 s in a synthetic clip does not create a new stint (debounce works); hiding him for 10 s does, and the PBP merge flags it.
- SportVU fixture: tracks are NBA person ids, so tracking stints need no identification step; stints change when a track disappears and another appears.
- API: `/api/wh/lineups/compare` returns stints with clip ids and frame windows that open as loops in the viewer.

## Risks and open questions

- Clips are short and partial; per-clip lineup ratings are anecdotes. Always show possessions and prefer full-game PBP stints for ratings.
- Tracking-only lineups on footage depend on identification quality and camera coverage (players off-camera look like substitutions); the debounce and PBP merge mitigate but do not eliminate this.
- Substitution timing in PBP is logged at stoppages; fine for stints, but tracking-derived boundaries may differ by seconds.
- PBP data rights as in play-by-play-sync.

## Done when

- [ ] Stints are derived from PBP and from tracking, and reconciled when both exist.
- [ ] Lineup table, on/off and comparison work from the warehouse with sample-size handling.
- [ ] Viewer shows current lineups and +/-; stints are clickable loops.
- [ ] Synthetic and PBP identity tests pass.
