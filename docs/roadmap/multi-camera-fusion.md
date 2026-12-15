# Multi-camera fusion

The extraction pipeline (`extract/pipeline.py`) works on one video at a time: one
calibration, one camera-motion chain, one set of detections. The README is
clear about the consequence: "the broadcast camera shows only part of the
court, players hide each other, and the ball is often hidden". Teams often have
more than one angle (main broadcast, high-wide "all-22" style, baseline cams,
practice-facility cameras). Multi-camera fusion calibrates each camera,
synchronises them in time, and fuses their detections in court space into one
more complete, more accurate track set, with true 3D ball positions where two
views see the ball. For the terminal it raises the ceiling on every
tracking-derived number when better footage exists.

**Branch:** feature/multi-camera-fusion · **Size:** XL · **Depends on:** none (works better with auto-calibration, ball-3d-tracking, player-identification)

## User stories

1. As a video coordinator, I upload a broadcast feed and a high-wide feed of the same game segment, calibrate both, and extract one clip.
2. As an analyst, the fused clip has all ten players observed most of the time, with fewer ID switches than either camera alone.
3. As an analyst, the ball's 3D position is triangulated when two cameras see it, improving shot and pass detection.
4. As a user, I can sync the videos automatically (audio or motion) or by marking one common moment.

## Design

### Data model
- A **video group**: `data_dir()/videos/<group_id>/group.json` `{videos: [{vid, role: "broadcast"|"high_wide"|"baseline"|"other", offset_s, drift_ppm, weight}], sync: {method, confidence}}`. Each member keeps its own `calibration.json` (manual or auto).
- Fused clip: same clip format. `match.json` gets optional `sources: [{video, offset_s, role}]` (list), keeping `source_video`/`video_start_s` for the primary video so the existing video pane works; `boxes.parquet` gains an optional `camera` column; new optional `observations.parquet`: `frame, track_id, camera, x, y, sigma_ft` (per-camera measurements behind each fused point, for audit).
- `frames.parquet` `confidence` becomes meaningful (fused covariance → 0–1), and an optional `n_views` column.

### Modules
- `src/court_replay/extract/sync.py`: time alignment: (a) audio cross-correlation (decode audio with ffmpeg via subprocess into mono 8 kHz, FFT cross-correlation with `scipy.signal`), (b) motion-energy cross-correlation of court-projected player counts/centroid when audio differs, (c) manual: one common event (e.g. a made shot) marked in each video. Returns `offset_s`, optional linear drift, confidence.
- `src/court_replay/extract/multicam.py`:
  - Per camera: existing pass 1 (detections, `torso_colour`, `MotionEstimator`) and homography chain (`chain_homographies`), reused per video by factoring `pipeline.extract` into `detect_and_map(video, cal, opts) -> CameraObservations` (per-frame court points, boxes, colours, H).
  - Resample all cameras to a common timeline (the primary camera's frames or a fixed 25 fps) using offsets.
  - Measurement uncertainty per detection from the homography's local scale (feet per pixel at the feet point; far-court detections are less precise) → covariance.
  - Cross-camera association per frame: cluster court points from different cameras within a gate (Mahalanobis, plus team-colour agreement), at most one detection per camera per cluster (constrained assignment via `linear_sum_assignment` between camera pairs, then merge).
  - Fused measurement = covariance-weighted mean → fed to a tracker. `tracker.track_people` gets an optional per-detection covariance (Kalman update instead of the current fixed blend `0.6 * vel + 0.4 * new_vel`); `breaks` only when *all* cameras lose motion.
  - Ball: when ≥ 2 cameras see the ball, triangulate (DLT) using per-camera projection matrices from ball-3d-tracking's `projection.py` (`camera_from_homography`); otherwise fall back to single-view placement in `_place_ball`.
  - Teams: one `assign_teams` over colour samples from all cameras with a per-camera colour offset (white balance differs) estimated from matched pairs.
- Extraction job: `POST /api/video-groups` body `{videos: [vid...], roles}`; `POST /api/video-groups/{id}/sync` (job) → offsets; `PUT /api/video-groups/{id}` to adjust; `POST /api/video-groups/{id}/extract` (job, same options as single extract).

### UI
- Library: "Footage in progress" groups multiple videos; a **Group videos** action.
- `calibrate.js`: a camera switcher for groups; a sync view showing the videos side by side with an offset slider and the auto-sync result.
- `replay.js` video pane: camera selector (primary by default); boxes filtered by `camera`; 2D court shows per-point `n_views` as ring thickness in a debug layer.

### Libraries (licences)
OpenCV (Apache-2.0), SciPy (BSD-3), NumPy (BSD-3); ffmpeg invoked as a binary (LGPL/GPL depending on build; we do not link it).

## Implementation steps

1. Refactor `pipeline.extract` into `detect_and_map` (per camera) + `assemble_clip` (tracking, teams, ball, save) without behaviour change; `test_extract_synthetic_broadcast` must still pass.
2. Extend `tests/broadcast.py` to render a second camera (different `base_homography`, e.g. a high-wide view covering the full court, and a baseline view) from the same synthetic clip, with a known time offset and its own pan.
3. `sync.py` motion-based and manual sync; audio sync when ffmpeg is available (synthetic videos can carry a generated click track).
4. Measurement covariance from homography Jacobians.
5. Cross-camera association and fusion; Kalman-style tracker update with covariances in `tracker.py` (keep the old path as default for single camera).
6. Multi-camera team assignment with colour offsets.
7. Ball triangulation (requires projection matrices; stub to single-view if ball-3d-tracking has not landed).
8. Video-group storage, endpoints and jobs; `match.json` `sources` and `observations.parquet`.
9. UI: grouping, calibration per camera, sync view, camera selector in the video pane.
10. Docs: `docs/multi-camera.md`.

## Testing

- Two synthetic cameras with partial, overlapping coverage: fused clip has **≥ 95 %** of true player-frames observed (each single camera alone is lower by construction), median position error **< 0.4 ft**, ID switches lower than the better single camera.
- Sync: recovered offset within **±1 frame** for motion sync and ±0.5 frame for click-track audio sync.
- Ball triangulation with true projection matrices: 3D error **< 0.5 ft** median when both views see the ball.
- Single-camera regression: existing extract and live tests unchanged.

## Risks and open questions

- Calibrating several cameras doubles manual work without auto-calibration; strongly recommended first.
- Broadcast feeds include replays and graphics; segments where a camera is not live must be detected (auto-calibration's `is_court_view`) and excluded.
- Frame-rate mismatch and variable frame rate streams complicate sync; resample to a common timeline and record drift.
- Rights: combining feeds does not change footage licensing; each input must be usable.
- Compute scales with cameras; depends on gpu-scaling for practical runtimes.

## Done when

- [ ] Video groups can be synced, calibrated per camera and extracted into one fused clip.
- [ ] Synthetic two-camera tests meet coverage, accuracy, sync and ID-switch targets.
- [ ] Ball triangulation works when two views see it.
- [ ] Single-camera behaviour unchanged.
