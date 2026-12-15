# Auto-calibration

Today every broadcast video and every live session starts with a person clicking
at least four court landmarks (`calibrate.js`, `live.js`), and a camera cut
breaks the optical-flow chain (`MotionEstimator.step` returns `None`), which
drops tracking until someone clicks again. Auto-calibration finds the court
lines and keypoints in the picture itself, fits the image→court homography with
no clicks, and re-anchors after every cut or drift. For the terminal vision this
is the difference between "an analyst prepares one clip" and "every feed that
arrives is mapped to court space unattended", which everything downstream
(live panels, warehouse backfill, alerts) needs.

**Branch:** feature/auto-calibration · **Size:** L · **Depends on:** none

## User stories

1. As an analyst, I upload a broadcast video and press **Extract** without clicking landmarks; the app proposes keyframes and I only review them.
2. As a live-overlay user, I start a stream and the overlay calibrates itself within a second, and recovers on its own after a replay or a camera cut.
3. As a power user, I can still click landmarks; my manual points always win over automatic ones.
4. As a developer, I can see per-keyframe confidence and reprojection error, so bad automatic fits are rejected rather than silently used.

## Design

### Data model
- `calibration.json` keyframes gain optional fields: `"source": "manual" | "auto"`, `"score": float` (0–1 line-alignment score) and `"error_ft"`. `Calibration.from_json` / `to_json` in `extract/calibration.py` round-trip them; `Calibration.usable()` prefers manual keyframes when two are within one stride.
- `clock.parquet` is unchanged; cuts found by the camera stage are still written as `cut = true`. A new optional clip file `camera.parquet` (`frame, h00..h22, source, score`) stores the per-frame image→court homography so later features (ball 3D, multi-camera, pose) can reuse it instead of re-deriving it.

### New modules
- `src/court_replay/extract/court_model.py`: add `court_polylines()` that samples every painted line and arc (boundary, halfway, centre circle, lanes, free-throw circles, three-point lines, restricted arcs) in court feet. The JS twin already exists as `courtLines()` in `web/js/court.js`; keep the two consistent.
- `src/court_replay/extract/autocal.py`:
  - `line_mask(image) -> np.ndarray`: white/bright line mask (LAB lightness top-hat, low chroma), with person boxes masked as in `MotionEstimator.step`.
  - `propose(image, prior_H=None) -> list[Candidate]`: candidate homographies from (a) a keypoint model when available, else (b) a classical path: LSD segments (`cv2.createLineSegmentDetector`) clustered into long lines, intersections matched to `LANDMARKS` intersections by RANSAC over 4-point sets constrained by line orientation.
  - `refine(image, H) -> (H, score, error_ft)`: maximise alignment of projected `court_polylines()` with the distance transform of the line mask (Levenberg–Marquardt via `scipy.optimize.least_squares`), then `homography.validate`.
  - `auto_keyframe(image, frame) -> Keyframe | None`: returns a `Keyframe` with `H`, `points` filled with synthesised landmark pixels (so the existing UI can display/edit them), `source="auto"`.
  - `is_court_view(image) -> bool`: rejects close-ups, crowd and replay graphics by line coverage.
- `src/court_replay/extract/keypoints.py` (optional, `extract` extra): `KeypointModel` protocol plus a small heatmap network (e.g. a `timm` ResNet-18/HRNet-lite backbone) predicting the `LANDMARKS` names. Loaded only if weights exist in `COURT_REPLAY_WEIGHTS`.

### Pipeline changes
- `extract/pipeline.py::extract`: when `cal` is `None` or has no anchor inside a segment, run `auto_keyframe` on the first court-view frame after each break (`breaks` set) and every `reanchor_s` seconds (new `ExtractOptions.auto_calibrate: bool`, `reanchor_s: float = 8.0`), adding to `anchors` before `chain_homographies`.
- `live.py::LiveSession`: new `auto: bool`; when not calibrated, or when `out["lost"]` is set, call `auto_keyframe` on that frame (throttled to once every 0.5 s) instead of waiting for a `calibrate` message.

### API and WebSocket
- `POST /api/videos/{vid}/autocalibrate` body `{"every_s": 5, "start": 0, "end": null}` → job (same `_jobs` shape as extract); result `{"keyframes": [{frame, points, source, score, error_ft}]}` merged into the saved calibration only on `PUT /api/videos/{vid}/calibration`.
- `POST /api/videos/{vid}/extract` accepts `"auto_calibrate": true` (no saved calibration required).
- WebSocket `/ws/live`: client message `{"type": "autocalibrate", "on": bool}`; `result` gains `"calib": {"source": "auto"|"manual", "score": 0.93}`; new server message `{"type": "recalibrated", "source": "auto", "score", "error_ft"}`. Document in `docs/live.md`.

### UI
- `calibrate.js`: an **Auto-detect** button per frame and **Auto-detect all**; auto keyframes are drawn dashed with their score; clicking a point converts the keyframe to manual.
- `live.js`: **Auto** toggle next to **Calibrate** (default on when the server reports `autocal` in `/api/capabilities`), and a banner flash on `recalibrated`.

### Libraries and data (licences)
- OpenCV (Apache-2.0 since 4.5): LSD, distance transform, RANSAC. SciPy (BSD-3). PyTorch (BSD-3) and `timm` (Apache-2.0) for the optional keypoint model.
- Training data: synthetic renders of the court (from a promoted version of `tests/broadcast.py`'s `_floor_texture`) with random cameras, plus calibrations users have saved, **only with opt-in**. ImageNet-pretrained backbone weights have unclear commercial terms: flag (see Risks).

## Implementation steps

1. Add `court_polylines()` to `extract/court_model.py` with a unit test that the sampled points lie on the lines `courtLines()` draws in `court.js` (shared constants: `THREE_RADIUS`, `LANE_WIDTH` etc. from `tracking.py`).
2. Extend `tests/broadcast.py::_floor_texture` to paint every marking (arcs, circles, free-throw lines) and add `render(..., cut_at=None, alt_homography=None, zoom=0.0)` for a hard cut and a slow zoom.
3. Implement `autocal.line_mask` and `refine` (chamfer refinement from a known rough H). Test: perturb the true H by ±3 % and recover it.
4. Implement the classical `propose` (LSD → line clustering → intersection RANSAC) and `is_court_view`.
5. Add `auto_keyframe` returning a `Keyframe`; extend `Keyframe`/`Calibration` (de)serialisation with `source`, `score`, `error_ft`.
6. Wire into `pipeline.extract`: auto anchors after every break and every `reanchor_s`; manual anchors take priority; write `camera.parquet`.
7. Add the `autocalibrate` job endpoint and the `auto_calibrate` extract option in `server.py`; `capabilities` reports `"autocal": true`.
8. Live: `LiveSession.auto`, throttled re-calibration on `lost`, new WS message types; update `docs/live.md`.
9. UI: auto-detect buttons and score display in `calibrate.js`; Auto toggle and banner in `live.js`.
10. Optional learned path: `keypoints.py` model + a training script `scripts/train_court_keypoints.py` on synthetic renders; plug into `propose` when weights are present.
11. Rim refinement: search for the orange rim ellipse near the projected `left_rim`/`right_rim` (10 ft above the floor point, using the vertical scale `_near_rim` already estimates) to auto-fill rim pixels.
12. README and `docs/tracking-format.md`: document `camera.parquet` and auto keyframes.

## Testing

- Synthetic ground truth from `tests/broadcast.py`: true image→court homography is `inv(pan(f) @ base_homography())`. For 50 frames, project a 2 ft grid of court points: **median error < 0.5 ft, 95th percentile < 1.5 ft**.
- Cut test: `render(cut_at=40, alt_homography=...)`; `extract(..., cal=None, auto_calibrate=True)` must produce positions meeting the same thresholds as `test_extract_synthetic_broadcast` (median < 0.5 ft, p95 < 2 ft) on both sides of the cut.
- Negative test: 50 random noise/crowd-like images → `is_court_view` false and no keyframe (zero false positives).
- Live: `LiveSession(auto=True)` with `SequenceDetector` is calibrated within 5 frames and recovers within 5 frames after the cut.
- Real footage (manual, not CI): on a few licensed clips, compare auto vs manual calibrations; target leave-one-out error ≤ 1.5 ft.

## Risks and open questions

- Real broadcasts have logos painted on the floor, glossy reflections, LED boards and heavy zoom; the classical path may fail on tight shots where few lines are visible. The learned path needs real labelled frames, and NBA broadcast footage is copyrighted: training on it needs rights we may not have. User-saved calibrations are only usable with explicit opt-in.
- Court variants (FIBA lane and three-point distance, NCAA, WNBA) differ from the NBA model in `tracking.py`; add a `court_standard` field later rather than guessing.
- Symmetry: a half-court view can match either basket. Use the prior H from the previous segment and the scoreboard/attack direction (`home_attacks`) to disambiguate; flag low-margin fits instead of guessing.
- ImageNet-pretrained weights and some `timm` checkpoints carry dataset terms that may restrict commercial use; prefer training from scratch on synthetic data or verify each checkpoint's licence.
- LSD availability depends on the OpenCV build; fall back to `cv2.HoughLinesP` if it is missing.

## Done when

- [ ] `extract` runs end to end on the synthetic broadcast with no `calibration.json` and meets existing accuracy thresholds, including across a cut.
- [ ] Live overlay calibrates itself and recovers from a cut without user input.
- [ ] Manual keyframes still override automatic ones; scores and errors are shown in the UI.
- [ ] Docs updated (`docs/live.md`, `docs/tracking-format.md`, README).
