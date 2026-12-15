# Win probability

A score and a clock do not say how much a moment matters. Win probability (WP)
estimates each team's chance of winning from the game state (margin, time left,
possession, home court, team strength), updates on every play, and derives
leverage (how much the next possession can swing WP). On a terminal it is the
"price chart" of a game: a WP line on the scorebug and timeline, WP added per
play and per player, and the signal behind "clutch" alerts.

**Branch:** feature/win-probability · **Size:** M · **Depends on:** data-warehouse, live-game-feed (play-by-play-sync for clips)

## User stories

1. As a fan-analyst, every live game in the ticker shows the current home WP and a sparkline.
2. As an analyst, the game page and replay timeline show the WP curve; hovering a play shows its WP change (WPA).
3. As a coach, I see leverage for the current situation and a list of the highest-leverage possessions of a game, each linked to its clip.
4. As a model owner, I can retrain on my warehouse and see calibration by time remaining before promoting.

## Design

### Model (`src/court_replay/winprob/`)
- `features.py`: from a `GameState` or a PBP event: `margin` (home − away), `seconds_left` (regulation + overtime handling), `period`, `possession` (home/away/none; from PBP sequence or tracking `possession_team`), `home` indicator, `pregame_spread` (or Elo difference), `timeouts_left` (when the provider has them), `fouls_to_give/bonus` (when available).
- `model.py`: baseline logistic regression with interaction terms `margin / sqrt(seconds_left + 1)`, `spread · seconds_left/2880` (a standard formulation), plus an optional LightGBM model (MIT) with monotone constraint on margin. Overtime: reset time features per OT period. Calibration via isotonic regression. Artifacts saved like shot-quality (`data_dir()/models/winprob/<version>/`).
- `elo.py`: simple team Elo from warehouse `games` (home advantage, margin-of-victory multiplier, season carry-over) to supply pregame strength when no market spread is given. Users can override with their own spread (no scraping of betting markets).
- `leverage.py`: leverage = expected absolute WP change of the next possession: enumerate outcomes {0, 1, 2, 3 points, turnover} with league-average (or team-specific) probabilities, compute WP after each, take the probability-weighted absolute change, normalised so the average possession is 1.0.
- `wpa.py`: WPA per event = WP after − WP before; credited to the acting player (shooter, turnover committer) and split for assists (configurable).

### Data model
- Warehouse: `wp_events(game_id, event_num, wp_home, leverage, wpa, model_version)`; `elo(team_id, date, rating)`.
- Clip bundle when synced: per-frame `wp_home` (float array, step function between events) under `win_probability` plus `leverage`; tracking-only clips without official score get no WP (a partial-clip WP from tracking score would be misleading).
- Live: `GameState` gains `wp_home`, `leverage`; `/ws/feed` `game` messages include them; `/ws/live` `result.game` includes them when linked.
- API: `GET /api/wh/games/{id}/winprob` → `[{event_num, period, clock, wp_home, leverage, wpa, description}]`; `GET /api/models/winprob`; `POST /api/models/winprob/train`; `POST /api/winprob/eval` body `GameState`-like (what-if calculator).

### UI
- Scorebug (`replay.js` `updateScorebug`, `game.js` from live-game-feed, `ticker.js`): WP percentage under the leading team, leverage dot (grey/amber/red).
- Timeline (`drawTimeline` in `replay.js`): WP line drawn over the possession shading (0–100 % mapped to the timeline height, home colour above 50 %); event tooltips show WPA.
- Game page: full WP chart with period markers, top-10 WPA plays and highest-leverage possessions list (links to clips when the warehouse has them).
- What-if calculator panel (terminal `WP <GO>`): margin, time, possession, spread inputs.

## Implementation steps

1. `features.py` from PBP rows and `GameState`; unit tests for overtime and end-of-period edge cases.
2. Training table builder from warehouse `pbp` + `games` (label = home win), split by season.
3. Baseline logistic model + calibration + metrics (Brier, log loss, calibration by time bucket); save/load/promote.
4. Optional LightGBM model behind the same interface.
5. `elo.py` ratings from `games`; spread override.
6. `leverage.py` and `wpa.py`.
7. Warehouse migration and batch scoring job for historical games.
8. Live scoring in `LiveFeedHub` on each state change; WS fields.
9. Clip bundle WP for synced clips; timeline drawing in `replay.js`.
10. Ticker/game page/scorebug UI; what-if calculator.
11. Docs: `docs/win-probability.md` with the formula, data and caveats.

## Testing

- Synthetic seasons: generate games from a known scoring process (a simple possession Monte Carlo with team strengths), so the true WP at any state is computable by simulation. Model WP vs simulated truth: mean absolute error **< 0.03**; calibration ECE **< 0.02**.
- Boundary checks: WP → 1 as seconds_left → 0 with a positive margin; exactly 0.5-ish at tip-off with equal teams and no home edge; monotone in margin.
- Leverage: average over all possessions ≈ 1.0; final-minute tie game leverage > 3.
- Live: replay provider fixture produces WP on every `game` message, monotone checks on scoring events.
- WPA identity: for every game, the sum of WPA over events equals final WP (0 or 1) minus the opening WP, within floating-point tolerance.
- Overtime: a tie at the end of regulation gives ≈ 0.5 adjusted only by strength and home edge; OT periods reset time features correctly.
- Clip integration: a SportVU clip synced with PBP gets a per-frame `wp_home` that is a step function changing only at PBP event frames; unsynced clips get none.
- Historical evaluation (manual, user data): calibration plot by time-remaining bucket written to the model's `metrics.json`.

## Risks and open questions

- Training needs many complete historical games; PBP rights apply (see play-by-play-sync). Ship only a synthetic-trained default and train locally on users' data.
- Possession at a given moment is not always explicit in PBP (e.g. after fouls); derive carefully and test edge cases.
- Market spreads improve WP a lot but betting data has its own licences and legal context; only accept user-supplied spreads.
- WP displayed during live games can be read as gambling advice; label it as a model estimate.

## Done when

- [ ] Calibrated WP model with versioning, trained from the warehouse.
- [ ] WP and leverage on ticker, game page, scorebug and replay timeline for synced clips.
- [ ] WPA per play and highest-leverage list available via API and UI.
- [ ] Synthetic calibration tests pass in CI.
