# Projections and props

Box scores and tracking describe what happened; a terminal also needs a view of
what is likely to happen next. This feature projects player and team outcomes
for upcoming games (minutes, points, rebounds, assists, threes, pace, team
totals) from rates derived from the warehouse, including tracking-derived rates
(touches, shot quality, play-type usage) where they add signal, with honest
uncertainty. Users can optionally paste or upload market lines they already have
and see the projection next to them. It is the terminal's "estimates" page: a
model view to compare against consensus, not a betting product.

**Branch:** feature/projections-and-props · **Size:** M · **Depends on:** data-warehouse, play-by-play-sync (optional: lineup-analytics, shot-quality-model, live-game-feed)

## User stories

1. As an analyst, for tonight's games I see each player's projected minutes and stat line with an 80 % interval.
2. As an analyst, I upload a CSV of lines I have (player, stat, line, price) and see projection, over/under probability and the difference, sorted by difference.
3. As a coach, I see how a projected rotation change (a player out) shifts minutes and team totals.
4. As a model owner, I can backtest projections on past seasons and see calibration and error.

## Design

### Model (`src/court_replay/projections/`)
- `rates.py`: per player per-36 or per-possession rates from warehouse `boxscores` (official) with exponentially weighted recent form (half-life ~10 games), shrunk toward position/role priors (empirical Bayes: beta-binomial for shooting percentages, gamma-Poisson for counts). Optional tracking features: touches/min, shot-quality xP per attempt (shot-quality-model), play-type usage (play-type-classifier) as covariates in a regularised regression on residuals.
- `minutes.py`: minutes projection from recent minutes, starter flag, injuries/availability entered by the user (no scraping of injury reports), blowout risk from the spread (win-probability Elo or user spread); team minutes constrained to 240 (+ OT expectation) by iterative proportional fitting.
- `team.py`: pace (possessions/48) from both teams' recent pace; team points = Σ player points, reconciled with a team-level model (offensive/defensive ratings from warehouse) by weighted averaging.
- `distributions.py`: per-stat predictive distributions (negative binomial for points/rebounds/assists, binomial over attempts for threes); Monte Carlo (10k draws, vectorised NumPy) for correlated combos (points+rebounds+assists) using a team-level pace shock and player minutes shock.
- `lines.py`: user-supplied lines CSV/JSON (`game_id or date+teams, player, stat, line, over_price?, under_price?`); implied probability from American/decimal prices with vig removed (proportional); projection's P(over) and edge. No line data is fetched from sportsbooks.
- Backtest (`backtest.py`): rolling-origin evaluation by date; MAE, CRPS, interval coverage, calibration of P(over) against realised outcomes on historical lines the user supplies.

### Data model
- Warehouse: `projections(run_id, game_id, person_id, stat, mean, p10, p50, p90, minutes_mean, model_version, created_at)`, `team_projections(run_id, game_id, team_id, pace, points_mean, p10, p90)`, `user_lines(id, owner?, game_id, person_id, stat, line, over_price, under_price, source_note, uploaded_at)`, `availability(game_id, person_id, status, minutes_cap, note, set_by)`.
- API: `POST /api/projections/run` body `{"date": "YYYY-MM-DD"}` (job); `GET /api/projections?date=&team=&player=`; `PUT /api/projections/availability` (rotation what-if); `POST /api/lines` (upload), `GET /api/lines/compare?date=` → rows with projection, P(over), implied P, edge; `GET /api/projections/backtest?season=`.

### UI
- `web/js/projections.js` panel (terminal code `PROJ`): slate view by game, player rows with mean and interval bars, availability toggles (out / minutes cap) that re-run the game instantly via the API, lines comparison table, backtest calibration chart.
- Ticker/game page: projected team totals before tip-off.

## Implementation steps

1. Rates with recency weighting and empirical-Bayes shrinkage from `boxscores`; unit tests on synthetic players with known true rates.
2. Minutes model with availability inputs and the 240-minute constraint.
3. Pace and team totals; reconciliation.
4. Predictive distributions and Monte Carlo combos.
5. Warehouse migrations; projection run job; API.
6. Lines upload/compare with price → probability conversion; no network fetching.
7. Optional tracking covariates (feature flags per available table).
8. Backtest module and API.
9. UI panel and slate view.
10. Docs: `docs/projections.md` with method and responsible-use note.

## Testing

- Synthetic league: simulate seasons with known per-player rates and minutes (a simple generative model), then check projection MAE approaches the irreducible noise, 80 % intervals cover **78–82 %**, and P(over) calibration ECE **< 0.03**.
- Constraints: team minutes sum to 240 ± 0.5 in regulation; marking a starter out redistributes minutes to the same position first.
- Price conversion tests (American, decimal, vig removal).
- Backtest reproducibility: same seed and data → identical metrics.
- What-if consistency: marking a player out never increases his projection above zero, and team points move by less than his projected points (teammates absorb part of the usage).
- Combo stats: Monte Carlo mean of points+rebounds+assists equals the sum of component means within 1 %; the combo's variance exceeds the sum of independent variances when the pace shock is on (positive correlation).
- API tests: `/api/lines/compare` rejects malformed prices and unknown players with 422 and never performs outbound requests (checked by patching the HTTP client).
- Leakage guard: a backtest for date D uses only games before D (assert on the max game date in the training window).

## Risks and open questions

- **Gambling regulation**: odds comparison may be regulated or restricted in some jurisdictions; the feature only compares against lines the user supplies, shows no sportsbook links or affiliate content, and labels outputs as model estimates, not advice. Consider making the lines comparison an opt-in setting.
- Sportsbook odds feeds are licensed data; scraping them typically violates terms of service; do not build scrapers.
- Injury and availability news drive most of the error; without a licensed news/injury feed, users enter availability manually.
- Historical box scores have the same data-rights caveats as play-by-play-sync.

## Done when

- [ ] Player and team projections with intervals for any date in the warehouse, including what-if availability.
- [ ] User-supplied lines comparison with vig-free implied probabilities.
- [ ] Backtests report error and calibration; synthetic coverage tests pass.
- [ ] Responsible-use and data notes documented.
