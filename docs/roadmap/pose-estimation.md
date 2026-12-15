# Pose estimation

Every person in a clip is a single point on the floor today: `pipeline.extract`
projects the bottom-centre of the detection box through the homography, and
ownership in `stats.ownership` is "nearest player within 3 ft of a low, slow
ball". Pose estimation adds a 2D skeleton (17 COCO keypoints) per player per
frame, lifted to court space where it matters (feet, hips, wrists, head). It
gives shooting-form analysis (release point, elbow and knee angles), jump height,
landing mechanics and fatigue proxies, and better ownership ("ball in the hand"
rather than "ball near the feet"). For the terminal this is the biomechanics
panel next to the box score: the kind of data teams buy from dedicated vendors.

**Branch:** feature/pose-estimation · **Size:** L · **Depends on:** none (uses ball-3d-tracking projection when present)

## User stories

1. As a shooting coach, I select a player and see release height, release time (catch to release), elbow/knee angles at release and how they drift over the clip.
2. As a performance staffer, I see jump height on rebounds and shots and a landing-asymmetry flag per player.
3. As an analyst, I trust ownership more on footage because it uses wrists, not feet.
4. As a viewer, I can toggle skeletons on the video pane and on the 3D court.

## Design

### Data model
- New optional clip file `poses.parquet`: `frame, track_id, kp (int8 0–16, COCO order), u, v, score` (image pixels), plus court-lifted columns `x, y, z` for the keypoints where lifting is defined (ankles on the floor, others via the ankle's vertical line and image scale, or via P from ball-3d-tracking's `projection.py`).
- New derived table `pose_metrics.parquet`: `frame, track_id, metric, value` with metrics `jump_ft`, `release_z_ft`, `elbow_deg`, `knee_deg`, `trunk_lean_deg`, `landing_asym`.
- Shot events gain optional `release_z`, `release_time_s` (catch→release), `elbow_deg`, `knee_deg`, `jump_ft`.
- `/api/clips/{id}` bundle gains `"poses": "/api/clips/{id}/poses"` link when the file exists (kept out of `frames.bin` to keep it small).

### New modules
- `src/court_replay/extract/pose.py`: `PoseModel` protocol `estimate(image, boxes) -> (n, 17, 3)`; implementations `RTMPoseModel` (via ONNX Runtime with RTMPose weights, optional extra `pose`) and `FakePoseModel` for tests; top-down on existing person boxes (`boxes.parquet` / live detections), batched.
- `src/court_replay/extract/pose_lift.py`: smoothing (One-Euro filter), keypoint → court lifting, per-frame foot contact detection.
- `src/court_replay/biomech.py` (pure numpy, no CV deps): jump detection (ankle height above floor estimate / hip vertical displacement relative to standing baseline), joint angles, landing asymmetry, release frame (wrist apex near ball separation), fatigue proxies (rolling jump height, sprint speed decline using `stats.speeds`).

### Stats changes
- `stats.ownership` gets an optional `hands: np.ndarray | None` (F, T, 2) of wrist court positions; when present the distance test uses min(wrist, body) distance with a tighter radius (2 ft) and allows a higher ball (`OWN_MAX_Z` relaxed to 9 ft when a wrist is above 6 ft). The current behaviour is unchanged without poses (SportVU, CSV, demo).
- `analyse()` loads poses when the clip has them (via a new optional argument passed by `server.load_bundle`).

### Live
`LiveSession` runs pose every k-th frame on players near the ball only (budget-aware, `pose_every=3`), adds `players[].kp` (17×3, rounded) to `result`, and uses wrists in `_ownership`.

### UI
- `replay.js` video pane (`buildVideoPane`): skeleton overlay toggle (key `B`, free in `replay.js` `onKey`; `J`/`K` are reserved for clip-search playlists).
- `render.js`: in 3D view, draw lifted skeletons as thin limbs when zoomed in.
- `playerPanel`: new **Biomechanics** section: release height/angle chart over shots, jump heights, landing asymmetry, a fatigue sparkline.
- `live.js`: skeleton toggle in `S.show`.

### Libraries (licences)
- RTMPose / MMPose code is Apache-2.0; **weights' training data matters**: COCO keypoints (CC BY 4.0 annotations) is fine, but some released RTMPose checkpoints also use AI Challenger, CrowdPose, Halpe and others whose terms include research-only clauses: verify per checkpoint (flag).
- ViTPose (Apache-2.0 code; same weight caveat). MediaPipe Pose (Apache-2.0) is single-person and weak at broadcast scale.
- Avoid OpenPose (non-commercial licence) and Ultralytics YOLO-pose (AGPL-3.0, incompatible with shipping inside an MIT app without releasing source of the combined service): flag.
- ONNX Runtime (MIT).

## Implementation steps

1. Define `poses.parquet` schema and loader in `tracking.py` (optional file, like `boxes.parquet`); document in `docs/tracking-format.md`.
2. `pose.py` protocol + `FakePoseModel`; batching over `boxes.parquet` rows.
3. Synthetic truth: in `synthetic.py`, add opt-in per-player vertical state (jump on shots/rebounds with a known peak height, `Truth.jumps`), and in `tests/broadcast.py` render stick figures (head, shoulders, hips, knees, ankles, wrists) from the 3D skeleton so a fake model can return truth+noise.
4. `pose_lift.py`: One-Euro smoothing, foot contact, lifting via ankle floor point and image scale; use `projection.project` when available.
5. `biomech.py`: jumps, angles, release detection, landing asymmetry, fatigue proxies.
6. Pipeline: optional pose pass after tracking in `pipeline.extract` (`ExtractOptions.pose: bool`), writing `poses.parquet` and `pose_metrics.parquet`.
7. `stats.ownership(hands=...)` and plumbing through `analyse()`; keep default path identical (existing tests must not change).
8. Server: `/api/clips/{id}/poses` (compact arrays like `/boxes`), `/api/clips/{id}/pose_metrics`.
9. Real model: `RTMPoseModel` with ONNX Runtime, lazy load from `COURT_REPLAY_WEIGHTS`, GPU when available (`detect.select_device`).
10. Live integration with a time budget, and WS `kp` field.
11. UI overlays and Biomechanics section.

## Testing

- Fake model with truth keypoints + Gaussian noise (3 px): jump height error **< 3 in (0.25 ft)** median; detected jumps recall **≥ 90 %**, precision ≥ 90 % against `Truth.jumps`.
- Ownership with hands on the synthetic broadcast: shot and pass detection must still match `test_detects_scripted_events` criteria, and pass-count error should not grow.
- Release frame within ±2 frames of `Truth.shots` release frame for ≥ 90 % of shots.
- Real model smoke test (not CI): OKS-based keypoint accuracy on a small licensed labelled set.

## Risks and open questions

- Broadcast players are 60–150 px tall; wrists and elbows are often blurred or occluded. Biomechanics from a single broadcast angle is approximate; label metrics as estimates with confidence.
- Jump height from monocular video depends on accurate vertical scale; errors grow with distance from camera.
- Fatigue inferred from movement is health-adjacent data about identifiable people. Keep it team-internal, behind roles (collaboration), and avoid medical claims.
- Compute: pose roughly doubles CV cost per frame; requires GPU scaling for live use.

## Done when

- [ ] `poses.parquet` and `pose_metrics.parquet` are produced for footage clips and documented.
- [ ] Synthetic jump/release tests pass in CI with the fake model.
- [ ] Ownership uses wrists when poses exist, with no regression on existing tests.
- [ ] Skeleton overlay and Biomechanics panel are in the viewer.
