# Defensive analytics

Defence is mostly invisible in box scores, and court-replay's defensive view today
is the `guards` layer in `render.js` (`drawGuards`): each offensive player linked
to the *nearest* defender, frame by frame, plus the shot `contest` distance in
`stats.detect_events`. Nearest-defender lines flicker on every switch and help
rotation. This feature infers who is guarding whom over time, detects switches,
help rotations and closeouts, and measures contest rate, rim protection and
defensive "gravity" (how much attention an offensive player draws). For the
terminal it supplies the defensive half of every player page and the inputs for
matchup-aware shot quality and scouting.

**Branch:** feature/defensive-analytics · **Size:** L · **Depends on:** data-warehouse

## User stories

1. As a coach, I see a stable matchup line per offensive player that changes only at real switches, with switches marked on the timeline.
2. As an analyst, per defender I get: possessions guarded, points allowed and FG% allowed on matchups, contest rate, average contest distance, closeouts and closeout speed, rim-protection FG% allowed within 6 ft.
3. As a scout, per offensive player I get "gravity": average defender attention and how often they draw help.
4. As an analyst, help rotations (a second defender leaving his man to stop the ball) are listed as events I can jump to.

## Design

### Matchup inference (`src/court_replay/defense/matchups.py`)
- Model each defender's assignment as a hidden state over the 5 offensive players (plus "help/none") and fit with an HMM, following the published approach of Franks, Miller, Bornn and Goldsberry (2015, "Characterizing the spatial structure of defensive skill in professional basketball"); our own numpy implementation, no third-party code.
- Emission: defender position vs an ideal guarding point `μ = a·offensive_player + b·ball + c·rim` (convex weights fitted by EM per clip or globally), Gaussian with fitted variance. Transition: high self-transition probability (switches are rare), learned by EM.
- Viterbi per defender per possession, with a constraint pass that discourages two defenders on one man except during help/double teams.
- Outputs: `matchup[f, defender] = offensive track or -1`, and per-frame `attention[f, offensive] = Σ posterior` (the basis for gravity).

### Defensive events (`src/court_replay/defense/events.py`)
- **Switch**: a defender's assignment changes from A to B and B's previous defender takes A within 2 s (team switch) — usually on a screen (play-type-classifier `screens` when available).
- **Help rotation**: a defender's posterior on "ball handler" rises above 0.5 while assigned elsewhere, for ≥ 0.4 s, with handler within 15 ft of the rim; `recovery_s` until back to his man.
- **Double team**: two defenders within 6 ft of the handler for ≥ 0.6 s.
- **Closeout**: offensive player catches (ownership start) on the perimeter with assigned defender > 8 ft away; measure defender approach speed, distance at shot/drive decision, and outcome (shot contested, drive allowed, pass).
- **Contest**: existing `contest` (nearest defender at release) extended with the *assigned* defender's distance, a `contested` flag (≤ 4 ft for jumpers, ≤ 6 ft for rim shots), and defender hand-up from pose when available.
- **Rim protection**: shots within 6 ft of the rim where a defender is within 6 ft of the rim and 5 ft of the shooter; record that defender as rim protector.

### Metrics
- Per defender: matchup possessions, matchup points allowed (points on possessions ending in a shot/turnover by his man), FG% allowed, contests/100 shots faced, average contest distance, closeouts and average closeout speed, rim-protection attempts/FG% allowed, help rotations and average recovery time, switches.
- Per offensive player: gravity = average excess attention over 1.0 (from posteriors), help drawn per 100 touches, doubles drawn.
- Team: switch rate on screens, help frequency, closeout quality.

### Data model
- Clip-level outputs (computed after `analyse` in `server.load_bundle`, cached): `matchups` as a compact array per frame (int8, F × 5 per team) in a second binary endpoint `/api/clips/{id}/matchups.bin`, `defense_events: [...]`, `defense_box: [...]`.
- Shot events gain `contest.assigned_defender`, `contest.assigned_distance`, `contested`, `rim_protector`.
- Warehouse tables: `matchup_stints(clip_id, defender_track, offensive_track, start_frame, end_frame)`, `defense_events(clip_id, type, frame, end_frame, defender, offensive, x, y, value)`, aggregated views `defender_season`, `gravity_season`.
- API: `GET /api/clips/{id}/defense`, `GET /api/wh/defense/players/{person_id}?season=`, `GET /api/wh/defense/matchups?off=&def=&season=` (head-to-head).

### UI
- `render.js` `drawGuards`: use inferred assignments (solid line) instead of nearest defender; dashed line for help; switch flash; colour by distance as today (`OPEN`/`TIGHT`/`COVERED`).
- Timeline (`drawTimeline` in `replay.js`): switch and help markers; new event filters in the Plays tab.
- `playerPanel`: **Defence** section with the metrics above; **Gravity** gauge for offensive players.
- New **Defence** tab: team defensive table and a matchup matrix (rows defenders, columns offensive players, cell = possessions guarded / points allowed).

## Implementation steps

1. Ground truth in `synthetic.py`: defenders already guard `off_ids()[k]` in `_Sim.set_targets`; record `Truth.matchups` per frame (cheap) and add opt-in `switches=True` (swap assignments after a scripted screen) and `help=True` (nearest weak-side defender sags toward a driving handler) behaviours. Defaults unchanged.
2. `defense/matchups.py`: emission/transition model, EM for weights, forward–backward and Viterbi in numpy; per-possession runs from `possession_team`.
3. Constraint pass and attention/gravity computation.
4. `defense/events.py`: switches, help, doubles, closeouts, contests, rim protection.
5. Metrics aggregation per clip; extend shot event contest fields (without changing existing keys).
6. `server.load_bundle` integration, `matchups.bin` endpoint, cache.
7. Warehouse migrations and ingest; season/head-to-head endpoints.
8. UI: assignment-based `drawGuards`, timeline markers, Defence tab, player panel sections.
9. Docs: `docs/defense.md` with definitions and the model.

## Testing

- Synthetic seeds 0–9 (`switches`/`help` on): frame-level matchup accuracy vs `Truth.matchups` **≥ 95 %** (nearest-defender baseline is reported for comparison and must be beaten); switch detection precision/recall **≥ 85 %** within ±0.5 s; help events recall ≥ 80 %.
- Stability: number of assignment changes per possession ≤ 1.5× the true number (nearest-defender typically flickers far more).
- Contest metrics: `contest.distance` keys unchanged for existing tests (`test_detects_scripted_events` still passes).
- SportVU spot check (not CI): matchups on 20 possessions vs hand labels.

## Risks and open questions

- Footage only shows part of the court; weak-side defenders are often missing, which corrupts assignments. Only score frames with ≥ 4 defenders observed and report coverage.
- Zone defences break the man-to-man assumption; detect high "none" posterior rates and label possessions as zone-like instead of forcing assignments.
- "Points allowed" attribution is contested in the analytics community; show raw counts with definitions.
- The HMM approach is from a published paper; we implement it ourselves, so no code licence issue, but cite the paper in docs.

## Done when

- [ ] Inferred matchups replace nearest-defender lines, with switches and help marked.
- [ ] Defender and gravity metrics are available per clip and per season from the warehouse.
- [ ] Synthetic matchup and switch targets pass in CI; existing tests unchanged.
- [ ] Definitions documented.
