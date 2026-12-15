# Alerts

A terminal earns its keep by telling you when something happens, not only when
you look. Court-replay computes a lot of live state (running stats in
`LiveSession._stats`, the live game feed, warehouse aggregates) but never pushes
anything. Alerts add rule-based and anomaly-based triggers (hot streaks, scoring
runs, lineup changes, foul trouble, fatigue signals, unusual shooting) evaluated
continuously, pushed to the UI and to webhooks. In the terminal this is the alert
monitor: configurable, explainable, and linked to the panel and clip that
explains each alert.

**Branch:** feature/alerts · **Size:** M · **Depends on:** live-game-feed, data-warehouse (optional: lineup-analytics, win-probability, pose-estimation)

## User stories

1. As an analyst, I get an alert when any team goes on a 10–0 run, with the score, time and a link to the game page.
2. As a coach, I am alerted when a player picks up his 4th foul before the 4th quarter, or when a new lineup enters.
3. As a fan-analyst, I set "notify me when a player on my watchlist has 15+ points by halftime".
4. As an ops engineer, alerts are also POSTed to my Slack/Discord/HTTP webhook, signed, with retries.
5. As an analyst, I get anomaly alerts ("Player X is 6/7 from three, +4.1 above xP") with the evidence.

## Design

### Engine (`src/court_replay/alerts/`)
- `rules.py`: a small declarative rule language stored as JSON (no `eval`):
  `{"id", "name", "scope": {"games": "*"|[ids], "teams": [...], "players": [...], "watchlist": "name"}, "when": {"metric": "run", "op": ">=", "value": 10, "window": {"seconds": 240}}, "cooldown_s": 300, "severity": "info|warn|high", "channels": ["ui", "webhook:slack"]}`.
  Built-in metrics: `run` (unanswered points), `points`, `fouls` (with period condition), `lineup_change`, `stint_net`, `fg_streak` (consecutive makes), `three_streak`, `wp_swing` (from win-probability), `leverage`, `tracking.spacing`, `tracking.top_speed_drop` (fatigue proxy from live tracking), `pose.jump_height_drop` (pose-estimation), `xp_diff` (shot-making above xP).
- `evaluator.py`: stateful evaluators per (rule, game, entity) fed by an event stream: `GameUpdate` (from `LiveFeedHub`), `PbpBatch`, `LiveResult` (from `LiveSession`, via a hook in the `/ws/live` handler), and periodic warehouse checks (for slower aggregates). Each evaluator keeps a ring buffer of recent values.
- `anomaly.py`: rolling z-scores against the player's season baseline from the warehouse (e.g. 3PT% vs expected, minutes vs average, speed vs season average), with an empirical-Bayes adjusted rate so 2/2 does not fire; Poisson tail probability for counts (points, threes) given minutes played. Threshold by p-value with a daily false-alert budget.
- `dispatch.py`: channels: `ui` (WebSocket), `webhook` (HTTP POST with JSON body, `X-CourtReplay-Signature: sha256=<HMAC>` over the body with a per-webhook secret, retries with exponential backoff, dead-letter after 5 tries), formatter presets for Slack and Discord incoming webhooks.
- Storage (warehouse or SQLite if no warehouse): `alert_rules`, `alerts(alert_id, rule_id, ts, game_id, entity, severity, title, body, evidence_json, link)`, `webhooks(id, url, secret_hash, format, enabled)`, `deliveries(alert_id, webhook_id, status, attempts, last_error)`.

### API
- `GET/POST /api/alerts/rules`, `PATCH/DELETE /api/alerts/rules/{id}`, `POST /api/alerts/rules/{id}/test` (evaluate against a recorded game and return what would fire).
- `GET /api/alerts?since=&severity=` (history), `POST /api/alerts/{id}/ack`.
- `GET/POST /api/alerts/webhooks`, `POST /api/alerts/webhooks/{id}/ping`.
- WebSocket: reuse `/ws/feed` with `{"type": "subscribe", "alerts": true}` → `{"type": "alert", "alert": {...}}`.

### UI
- Toasts via `util.js` `toast()` for `high` alerts everywhere; a bell with unread count in the top bar (`app.js`).
- `web/js/alerts.js` panel (terminal code `ALRT`): live list with filters, acknowledge, links to game page/replay at the right frame; rule editor form (metric, operator, value, scope, cooldown, channels) and a "test on recorded game" button.
- Live overlay (`live.js`): alerts for the linked game appear in the side panel.

## Implementation steps

1. Rule schema (JSON Schema + dataclasses) and validation; storage tables.
2. Evaluators for feed-based metrics: `run`, `points`, `fouls`, `lineup_change`, `fg_streak`, `three_streak` over `PbpBatch`/`GameUpdate`.
3. Wire the engine into `LiveFeedHub` (live-game-feed) as a consumer; cooldown and de-duplication.
4. Dispatcher with UI channel over `/ws/feed`, webhook channel with HMAC, retries and dead-letter.
5. REST endpoints for rules, history, webhooks, test mode using `replay_provider`.
6. Anomaly module with warehouse baselines and Poisson/beta-binomial tails.
7. Tracking-based metrics from `LiveSession` results (spacing, speed drop) via a hook in `server.py`'s `/ws/live` loop; pose metrics when available.
8. UI: bell, toasts, alerts panel, rule editor.
9. Docs: `docs/alerts.md` (metrics, rule format, webhook signature verification example).

## Testing

- Replay fixture games (synthetic NDJSON): scripted 10–0 run, foul trouble, lineup change → each rule fires exactly once at the right event; cooldown prevents repeats; no alerts on a fixture without those situations.
- Anomaly false-alert rate on simulated "normal" seasons ≤ the configured budget (e.g. ≤ 1 per 10 games at p < 0.001).
- Webhook: local test server receives signed payloads; signature verifies; 500 responses are retried with backoff; secret never appears in logs or API responses.
- Load: 15 simultaneous games × 50 rules evaluate in < 50 ms per update.
- Rule validation: unknown metrics, operators or scopes are rejected with 422; rules never execute user-supplied code.
- PBP corrections: a corrected or deleted event (live-game-feed `pbp_correction`) retracts or updates an alert instead of firing a second one.
- Tracking metrics: a `LiveSession` fed by `SequenceDetector` with an artificial speed drop fires the fatigue-proxy rule once; with normal play it does not.
- UI: alerts received over `/ws/feed` appear in the panel in order, and acknowledging one updates every open tab.

## Risks and open questions

- Alert fatigue: default rules conservative, per-rule cooldowns, daily caps, and a mute per game.
- Webhooks make outbound requests to user-supplied URLs from the server (SSRF risk, like the stream-URL feature noted in the README). Restrict to http(s), block private address ranges by default, and require admin role when auth exists.
- Fatigue/health-related alerts concern identifiable people; keep them team-internal and role-restricted (collaboration), avoid medical language.
- Live data latency (feed polling) bounds alert latency; say "near real time".

## Done when

- [ ] Rules can be created, tested on recorded games, and fire live to UI and signed webhooks.
- [ ] Built-in run, foul, lineup, streak and anomaly alerts work with cooldowns.
- [ ] Alerts panel with history, acknowledge and deep links.
- [ ] Fixture-driven tests pass, including webhook signing and retries.
