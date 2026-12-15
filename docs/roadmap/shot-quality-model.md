# Shot quality model

Shots in `stats.detect_events` carry location (`x`, `y`, `distance`, `three`),
outcome and the nearest defender at release (`contest`). That is enough to
estimate how good a shot was before it went in or out. The shot quality model
predicts expected points (xP) per shot from location, defender distance and
closing speed, shot clock, catch-and-shoot vs off-the-dribble, and (when
available) release metrics, and reports shot-making above expectation per player
and team. In the terminal this is the "fair value" column next to the price:
it separates shot selection from shot making, the most-asked question in modern
basketball analytics.

**Branch:** feature/shot-quality-model · **Size:** M · **Depends on:** data-warehouse (training data); uses ball-3d-tracking and play-by-play-sync when present

## User stories

1. As an analyst, each shot in the Plays list and shot chart shows xP (e.g. "1.12 xP, made") and the features that drove it.
2. As a coach, the box score shows xPTS vs PTS and shot-making (PTS − xPTS) per player.
3. As an analyst, the shot chart can be coloured by xP or by shot-making over zones.
4. As a model owner, I can retrain on my warehouse and compare calibration with the previous model before promoting it.

## Design

### Features (`src/court_replay/shot_quality/features.py`)
Computed per shot event from the dense arrays `stats.analyse` already builds (`Dense`, speeds, ownership):
- Geometry: distance, angle to rim, `three`, corner flag, zone (rim/paint/mid/corner 3/above-break 3).
- Defence: closest defender distance at release (existing `contest`), second-closest, defender closing speed toward shooter over the last 0.5 s (from `stats.speeds` + direction), number of defenders within 6 ft, defender between shooter and rim (angle test).
- Context: shot clock (from `clock.parquet` when present; NaN otherwise), game clock/period, transition flag (possession started < 6 s ago, from `possession_team` runs), score margin (official when synced).
- Shooter action: touch time (frames owned before release, from ownership runs), dribble proxy (ball z oscillation count during the hold; SportVU and demo have ball z), catch-and-shoot = touch < 2 s and ≤ 1 dribble, distance travelled during the touch, shooter speed at release.
- Optional: release angle/height/apex (ball-3d-tracking), jump height (pose-estimation), play type (play-type-classifier).
- Shooter identity is **not** a feature (so the model measures the shot, not the shooter); shooter skill appears in shot-making.

### Model (`src/court_replay/shot_quality/model.py`)
- Two-stage: P(make) by gradient boosting (LightGBM, MIT) with monotone constraints (decreasing in distance, increasing in defender distance), plus a logistic-regression baseline (scikit-learn, BSD-3) for transparency; xP = P(make) × value (2 or 3). Free throws excluded (or constant per player when PBP is synced).
- Calibration with isotonic regression on a held-out season split; report Brier score, log loss, ECE.
- Explanations: per-shot SHAP values via LightGBM's built-in `pred_contrib` (no extra dependency).
- Artifacts: `data_dir()/models/shot_quality/<version>/{model.txt, calibrator.json, features.json, metrics.json}`; `active` symlink/pointer file. A bundled default model trained on synthetic data only, clearly labelled.

### Data
- Training table from the warehouse: `shots` joined with features computed by `shot_quality.features.for_clip(clip)`; stored as `shot_features` (partitioned by season) by a warehouse migration.
- Labels: tracking make/miss, overridden by official PBP outcome when matched (play-by-play-sync).

### Outputs
- `analyse()` (or a post-step in `server.load_bundle`, to keep `stats.py` free of model deps) adds to each shot event: `xp`, `p_make`, `features` (compact dict), `top_factors` (3 SHAP items). Box rows gain `xpts`, `shot_making` (= pts − xpts from FGs). Team rows gain `xpts`, `xefg`.
- Warehouse table `shot_xp(clip_id, idx, model_version, p_make, xp)`.
- API: `GET /api/models/shot_quality` (active version, metrics), `POST /api/models/shot_quality/train` (job, body `{"seasons": [...], "holdout": "2016-17"}`), `POST /api/models/shot_quality/promote/{version}`; `GET /api/wh/players/{id}/shot_quality?season=` (attempts, xPTS, PTS, shot-making per 100 shots, by zone).

### UI
- `replay.js` `boxPanel`: xPTS and +/− shot-making columns (sortable). `playsPanel`: xP chip on shot rows. `shotsPanel`: colour-by selector (result | xP | shot-making by zone hexbin), tooltip with top factors.
- `render.js` `drawShotFx`: xP in the shot pill.
- Terminal function `SQ` (shot quality) later.

## Implementation steps

1. `shot_quality/features.py` with pure-numpy feature extraction from `Dense` + ownership + events; unit tests on hand-built clips (known defender distance and closing speed).
2. Synthetic training data: `synthetic.py` makes shots with `p_make = 0.62 / 0.44 / 0.37` by distance and three; add an opt-in `contest_effect=True` that lowers p_make with defender distance by a known logistic curve, so the model has something to recover (default off keeps existing seeds stable).
3. `model.py` baseline logistic model and LightGBM model, calibration, metrics, save/load.
4. Warehouse migration for `shot_features`, `shot_xp`; batch feature job over ingested clips.
5. Training CLI `court-replay models train shot-quality` and job endpoint.
6. Inference hook in `server.load_bundle` adding `xp` etc.; bundle cache keyed by model version too.
7. Box/team aggregates (xPTS, shot-making) and player season endpoint.
8. UI: box columns, play chips, shot chart colour modes, tooltip factors.
9. Docs: `docs/shot-quality.md` with features, metrics and caveats.

## Testing

- Synthetic with `contest_effect`: the model recovers the known make probability curve — mean absolute error of P(make) by (zone × defender-distance bin) **< 0.03**; xP sums within **3 %** of true expected points over 5,000 shots.
- Calibration: ECE **< 0.02** on held-out synthetic seeds; reliability diagram written to the metrics file.
- Monotonicity tests: increasing defender distance never lowers xP for the LightGBM model.
- On SportVU+PBP (if the user has it): log loss better than a distance-only baseline; report, don't hard-fail CI.
- Feature extraction parity: `features.py` on SportVU fixture equals hand-computed values.

## Risks and open questions

- Tracking-derived shots on footage are noisy (missed shots, wrong shooter); training on them bakes in pipeline errors. Prefer SportVU/official-matched shots for training and mark footage xP as lower confidence.
- Public data for training is scarce: 2015–16 SportVU logs are widely mirrored but have no clear licence; NBA stats shot data is under NBA.com terms. Users train on data they have rights to; the bundled model is synthetic-only.
- Shot clock is missing for footage and live clips (NaN); the model must handle missing values (LightGBM does natively), and scoreboard OCR is out of scope.
- Free throws, and-ones and fouled shots are invisible to tracking; xP on "shots" undercounts value unless PBP is synced.

## Done when

- [ ] Every shot in the viewer has xP with explanations; box and team tables show xPTS and shot-making.
- [ ] Training, evaluation and promotion of model versions work via CLI and API.
- [ ] Synthetic recovery and calibration tests pass in CI.
- [ ] Docs explain features, data and limits.
