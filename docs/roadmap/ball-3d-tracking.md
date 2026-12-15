# Ball 3D tracking

On footage the ball is the weakest part of the pipeline. RF-DETR's COCO "sports
ball" class (`RFDetrDetector`, class 37) misses small, blurred balls;
`pipeline._place_ball` puts a detected ball on the floor under its holder, at a
clicked rim with a height estimated from the image (`_near_rim`), or interpolates
it linearly in court x/y with `z = NaN` and `observed = false`. So shot arcs, release
angle and shot depth exist only for SportVU and the demo game. This feature adds
a dedicated ball detector and fits physical flight (a parabola under gravity) to
image observations, giving true 3D ball flight between release and rim. For the
terminal it unlocks shooting analytics (arc, depth, release height and time)
that teams pay for, and it makes the heuristic shot/pass detection in `stats.py`
much more reliable on footage.

**Branch:** feature/ball-3d-tracking · **Size:** L · **Depends on:** none (better with auto-calibration and pose-estimation)

## User stories

1. As an analyst, I see real shot arcs in the 3D view for clips extracted from footage, not only for SportVU.
2. As a shooting coach, each shot lists release height, release angle, apex height, entry angle and depth (front/back of rim, left/right).
3. As an analyst, passes in flight are tracked, so lob passes and skip passes are told apart.
4. As a developer, every ball point says whether it was detected, fitted or interpolated, with an uncertainty.

## Design

### Data model
- `frames.parquet` ball rows: `z` is filled for fitted flight; `observed` stays "was detected in this frame". Add optional frames column `source` (`"det" | "fit" | "interp" | "hold"`) and `sigma_ft` (position uncertainty). Both optional so old readers keep working.
- New optional clip file `ball_flights.parquet`: one row per fitted flight: `flight_id, start_frame, end_frame, kind ("shot"|"pass"|"rebound"|"unknown"), x0,y0,z0, vx,vy,vz, g_fit, rmse_px, release_angle_deg, apex_ft, entry_angle_deg, depth_ft, lr_ft`.
- Shot events from `stats.detect_events` gain optional keys `release_z`, `release_angle`, `apex`, `entry_angle`, `depth`, `lr` when a flight matches (`frame`..`end_frame`).

### Camera model
The floor homography H (per frame, from `chain_homographies`) cannot place a point above the floor. Add `src/court_replay/extract/projection.py`:
- `camera_from_homography(H_court_to_image, rim_px=None, image_size)`: decompose into K[R|t] assuming square pixels and a principal point at the image centre (Zhang-style, focal length from the two vanishing-point constraints); refine focal length with clicked or auto-detected rim pixels at z = 10 ft when available.
- `project(P, xyz)` and `ray(P, uv)` helpers. Per-frame P is stored alongside the homography in `camera.parquet` (introduced by auto-calibration; created here if that feature has not landed).

### Detection
- `src/court_replay/extract/ball_detect.py`: `BallDetector` protocol returning `frame, u, v, r_px, conf`. Implementations: (a) RF-DETR fine-tuned on a single "basketball" class at high input resolution with tiled inference near the predicted position; (b) a lightweight heatmap tracker over 3 consecutive frames (TrackNet-style idea, own implementation) for blur; (c) `FakeBallDetector` for tests. Orange-colour and motion priors filter false positives (heads, shoes).

### Flight fitting
- `src/court_replay/extract/ball3d.py`:
  - Segment the ball's image track into "held" (inside a player's box, as `_place_ball` decides today), and "free" intervals.
  - For each free interval with ≥ 5 detections, fit `X(t) = X0 + V t + ½ g t²` with `g = (0, 0, -32.17 ft/s²)` by minimising reprojection error of `project(P_f, X(t_f))` to detections (`scipy.optimize.least_squares`, Huber loss). Endpoints are constrained softly: start near the releasing player's hands (≈ 6–9 ft up from pose or box height), end near the rim (shots), a receiver (passes), or the floor (bounces, with restitution).
  - Bounce passes and dribbles: piecewise parabolas joined at z = 0.4 ft.
  - Derived metrics: release angle = atan(vz / |vxy|); apex; entry angle at z = 10 ft; depth/lr = position relative to rim centre when crossing z = 10 ft along the shot direction.
- `pipeline._place_ball` calls `ball3d.fit_flights` after placing held balls; fitted samples replace linear interpolation.
- `stats.detect_events` already uses `z` (`8.5 ≤ z ≤ 14` near rim, crossing 10 ft for makes) so fitted z improves make/miss on footage without changing the heuristic.

### Live
`LiveSession` keeps a short ball history (≈ 1.5 s) and fits the current flight incrementally, adding `ball.z` and `ball.flight` `{release_angle, apex}` to `result`; `docs/live.md` updated.

### UI
- `render.js` `drawShotFx`: show release angle/apex/entry in the shot pill; draw fitted arcs in 3D (`court.js` View already projects z).
- `replay.js` `shotsPanel`: a **Shot profile** sub-view (arc side-view chart, depth/lr scatter around the rim).
- `playerPanel`: average release angle and depth for the selected shooter.

### Libraries (licences)
- SciPy (BSD-3), OpenCV (Apache-2.0), RF-DETR (Apache-2.0) for fine-tuning. Labelled basketball images: community datasets on Roboflow Universe have per-dataset licences (often CC BY 4.0, some unclear): flag; synthetic renders from `tests/broadcast.py` for bootstrapping.

## Implementation steps

1. Add a full projective camera to `tests/broadcast.py`: build P from `base_homography()` plus a chosen focal length, draw the ball at `project(P, (x, y, z))` instead of the current `v - z * 8` approximation, and return true P per frame.
2. `projection.py`: `camera_from_homography`, `project`, `ray`; unit test recovering P from the synthetic H and rim pixel.
3. Optional frames columns `source`, `sigma_ft` in `tracking._validate_frames`; `ball_flights.parquet` writer/loader.
4. `ball3d.segment_free_intervals` using existing holder logic from `_place_ball`.
5. `ball3d.fit_flight` with gravity, Huber loss and endpoint priors; metrics (release angle, apex, entry, depth, lr).
6. Integrate into `pipeline._place_ball`/`extract`, write `ball_flights.parquet` and fitted rows.
7. Attach flight metrics to shot events in `stats.detect_events` (match by frame overlap); surface them in `analyse()` output.
8. `ball_detect.py` protocol + `FakeBallDetector`; RF-DETR single-class fine-tune script `scripts/train_ball_detector.py` (outside CI).
9. Live incremental fitting in `LiveSession._process`; WS docs.
10. UI: shot pill details, 3D arcs, Shot profile view, player averages.

## Testing

- Synthetic: `synthetic.py` shots use a quadratic z(s) with a chosen apex, not real gravity. Add an opt-in `physical=True` flag in `_Sim.start_shot` that picks flight time from g so truth is physical; keep the default unchanged so existing seeds and `test_stats` stay identical.
- With true P and noisy detections (σ = 2 px, 30 % frames missing): release angle error **< 2°**, apex error **< 0.5 ft**, depth error **< 0.3 ft** at median; make/miss from fitted z equals truth for **≥ 95 %** of shots.
- `test_extract_synthetic_broadcast` thresholds still hold; ball `observed` share unchanged.
- SportVU sanity: fit parabolas to SportVU ball z (which is measured) and check g_fit ≈ 32 ft/s² ± 15 % on clear shots.

## Risks and open questions

- Monocular 3D needs a good camera model; a homography-only calibration with unknown focal length is ambiguous for high balls. Rim pixels or auto-detected backboard corners are needed for a reliable focal length.
- Rolling shutter, motion blur and broadcast frame interpolation distort fast passes; 25–30 fps broadcasts give few samples per pass.
- Spin and air drag are ignored; fine for shots under ~30 ft.
- Training a ball detector on broadcast frames requires footage rights; synthetic data alone may not transfer.

## Done when

- [ ] Footage clips have fitted 3D shot arcs with per-shot release/apex/entry/depth.
- [ ] Synthetic accuracy thresholds above pass in CI.
- [ ] Shot panel shows shot profiles; live results include ball height during flight.
- [ ] `docs/tracking-format.md` documents `source`, `sigma_ft` and `ball_flights.parquet`.
