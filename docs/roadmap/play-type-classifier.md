# Play type classifier

`stats.detect_events` finds passes, shots, rebounds and turnovers, but not *what
the offence ran*. Play types (pick-and-roll ball handler and roll man, isolation,
post-up, handoff, off-screen, transition, cut, spot-up, putback) are the
vocabulary coaches and front offices use, and points per possession (PPP) by play
type is a standard scouting table. This feature detects screens and actions from
tracking, labels each possession and its finishing action, and aggregates PPP
and frequency by team, player and lineup. In the terminal it turns raw events
into searchable, comparable "instruments": every playlist, scouting report and
similarity query can filter by play type.

**Branch:** feature/play-type-classifier · **Size:** L · **Depends on:** data-warehouse

## User stories

1. As an analyst, each possession in the Plays tab is tagged (e.g. "PnR → roll man, made 2") and I can filter the timeline by play type.
2. As a coach, I see a team table of frequency and PPP by play type, and the same for a selected player (as ball handler, roller, screener, cutter).
3. As a scout, I see screen events (who screened for whom, where, and how the defence covered it) on the court.
4. As a model owner, I can inspect the rule-based detector's decisions and compare them with a learned classifier on labelled data.

## Design

### Possession and action segmentation (`src/court_replay/plays/segment.py`)
- Possessions: runs of `possession_team` (already in `analyse()`), split at shots, turnovers and cuts; each possession gets `start_frame, end_frame, team, outcome (made2/made3/miss/turnover/foul?), points` (points from events; official when synced).
- Transition: possession reaches the frontcourt within 6 s of the change of possession with ≤ 2 passes, or a numbers advantage (offensive players ahead of the ball line > defenders).
- Half-court phase: frames after the ball handler crosses half court until the end.

### Action detectors (`src/court_replay/plays/actions.py`, rule-based, all in court feet and attack frame)
- **Screen**: an off-ball teammate stops (speed < 3 ft/s for ≥ 0.3 s) within 4 ft of the ball handler's (on-ball) or a cutter's (off-ball) defender path, and the screened player passes within 5 ft of the screener while their defender's distance increases or is blocked. Output `screen(frame, screener, user, defender_of_user, on_ball, x, y)`.
- **Pick-and-roll / pop**: on-ball screen followed within 3 s by the screener moving toward the rim (roll, Δdistance to rim < −6 ft) or to the perimeter (pop).
- **Handoff (DHO)**: a pass shorter than 6 ft where passer and receiver come within 3 ft, receiver moving ≥ 6 ft/s.
- **Isolation**: handler holds ≥ 3 s with teammates ≥ 12 ft away on average and no screens; one defender within 6 ft.
- **Post-up**: catch within 15 ft of the rim and outside the restricted area with back to basket (velocity/facing proxy: handler moving away from rim ≤ 2 ft/s while defender between handler and rim), hold ≥ 1.5 s.
- **Off-screen**: off-ball screen then catch within 2 s by the screened player.
- **Cut**: off-ball player accelerates toward the rim (≥ 12 ft/s, ≥ 8 ft closer) and receives a pass or is the target of a pass lane (existing `drawLanes` geometry).
- **Spot-up**: catch and shoot/drive by a stationary perimeter player without a prior action.
- **Putback**: offensive rebound and shot within 2 s.
- Each detector returns a confidence; the possession's **finishing play type** follows the Synergy-style convention: the action that led directly to the shot/turnover/foul (last action within 3 s before the finish).

### Learned classifier (optional, `plays/model.py`)
Possession sequences → features (action counts, durations, handler touches, spacing from `stats.spacing`) → LightGBM (MIT) multi-class. Used to calibrate/replace rules when labelled data exists. Labels come from users' corrections in the UI.

### Data model
- New clip-level outputs (computed in `server.load_bundle` after `analyse`, cached): `possessions: [{idx, start, end, team, play_type, actions: [...], points, outcome}]`, `screens: [...]` and `actions: [...]` with frames, players and confidence.
- Warehouse: `possessions` gains `play_type`, `play_conf`; new tables `actions(clip_id, poss_idx, type, frame, end_frame, primary_track, secondary_track, defender_track, x, y, conf)` and `play_type_labels(clip_id, poss_idx, label, user, ts)` for corrections.
- API: `GET /api/clips/{id}/plays` (possessions/actions), `PUT /api/clips/{id}/plays/{poss_idx}` body `{"label": "pnr_bh"}` (correction), `GET /api/wh/play_types?team=&player=&season=` → `[{play_type, poss, freq, ppp, efg, tov_pct}]`.

### UI
- `replay.js`: new **Possessions** tab: list of possessions with play-type chips and PPP summary table; Plays tab gains a play-type filter; timeline (`drawTimeline`) shows possession bands labelled by play type.
- `render.js`: new layer `screens` (key `Y`; `B` is planned for pose skeletons and `J`/`K` for clip-search playlists): draws screen markers (a bar at the screen spot) and roll/pop arrows for the current possession.
- Team panel: frequency/PPP bars by play type for both teams.

### Synthetic ground truth
`synthetic.py` today scripts passes, drives, jump shots and cuts (`off_ball_cuts`) but no screens. Add opt-in scripted actions (`_Sim(..., plays=True)`): on-ball screen (screener moves to the handler's defender, sets, rolls/pops), handoff, isolation (teammates clear to corners), post-up (big catches at `lpost`/`rpost`), off-screen. Record `Truth.plays: [(start_frame, end_frame, play_type, primary, secondary)]`. Default `plays=False` so existing seeds and tests are unchanged.

## Implementation steps

1. `plays/segment.py` possessions from `possession_team` + events, including transition detection; warehouse migration adding columns/tables.
2. Extend `synthetic.py` with opt-in scripted actions and `Truth.plays`; a test that `plays=False` reproduces current frames exactly.
3. `actions.py`: screen detector first (the building block), with unit tests on hand-built trajectories.
4. PnR/pop, handoff, off-screen, cut detectors.
5. Isolation, post-up, spot-up, putback; finishing-play-type assignment.
6. Wire into `server.load_bundle` (separate cached computation) and ingest into the warehouse.
7. Endpoints: clip plays, corrections, warehouse aggregates.
8. UI: Possessions tab, play-type filter, timeline bands, `screens` layer, team play-type bars.
9. Optional learned classifier trained on synthetic + corrected labels; evaluation script.
10. Docs: `docs/play-types.md` with definitions and thresholds.

## Testing

- Synthetic with `plays=True`, seeds 0–9: per-possession finishing play type accuracy **≥ 85 %**; screen detection precision **≥ 90 %**, recall **≥ 80 %** (match within ±0.5 s and correct screener).
- PPP aggregation equals points/possessions from events in totals tests.
- Robustness: add 0.5 ft Gaussian noise and drop 10 % of frames (`observed=false`): accuracy drops by no more than 10 points.
- SportVU manual spot check (not CI): label 50 possessions by hand and report agreement.

## Risks and open questions

- Play-type definitions are conventions (Synergy's are proprietary); our labels will not match commercial providers exactly. Document our definitions and avoid claiming equivalence.
- Footage tracking with partial camera coverage hides weak-side actions; label possessions with low coverage as "unknown" rather than guessing.
- Thresholds tuned on synthetic data may not transfer; keep them in one config dataclass and expose the evidence for each label.
- Learned classifiers need labelled real possessions; collecting them depends on users' corrections (collaboration) and data rights.

## Done when

- [ ] Possessions are segmented and labelled with play types and confidence in the viewer.
- [ ] Screens are detected and drawn; PPP by play type is available per clip and from the warehouse.
- [ ] Synthetic accuracy targets pass in CI; existing tests unchanged.
- [ ] Corrections are stored and exported for training.
