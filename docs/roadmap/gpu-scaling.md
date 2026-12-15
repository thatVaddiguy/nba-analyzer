# GPU scaling

Heavy work runs inside the web server process: extraction jobs go to a
`ThreadPoolExecutor(max_workers=1)` in `server.py`, job state lives in an
in-memory `_jobs` dict (lost on restart), and each `/ws/live` connection creates
its own `LiveSession` with its own `RFDetrDetector(batch=1)`, so two live
streams load two models and compete for one GPU. GPU use is possible today only
by rebuilding the image with a CUDA `TORCH_INDEX` and `--gpus all`. This feature
adds a durable job queue with separate worker processes, GPU inference with
batching across streams, multi-stream live processing, and a docker-compose
profile for GPU workers. Every computer-vision feature on the roadmap (pose,
ball, identification, multi-camera) multiplies compute; this is what keeps the
terminal responsive while it does that.

**Branch:** feature/gpu-scaling · **Size:** L · **Depends on:** none

## User stories

1. As an operator, I run `docker compose --profile gpu up` and get the web server plus N GPU workers; extraction jobs survive server restarts.
2. As an analyst, I queue ten videos for extraction and see their progress and position in the queue; jobs run in parallel up to GPU capacity.
3. As a live user, four streams run at once on one GPU at ≥ 10 fps each, because detections are batched across streams.
4. As a developer, I can still run everything in one process with no Redis for local use and tests.

## Design

### Job queue (`src/court_replay/jobs/`)
- `JobQueue` interface: `enqueue(kind, payload, priority) -> job_id`, `get(job_id)`, `cancel(job_id)`, `list(state)`, progress updates `progress(job_id, fraction, message)`.
- Backends: `InlineQueue` (today's behaviour: thread pool in the server; default when no broker is configured, used by tests) and `RQQueue` using RQ (BSD-2) on a Redis-protocol broker. Prefer **Valkey** (BSD-3) as the broker in compose; Redis ≥ 7.4 changed licence (RSALv2/SSPL, later an AGPLv3 option) — flag for anyone redistributing. Celery (BSD-3) was considered; RQ is simpler for our job shapes.
- Job kinds: `extract` (current `start_extract` body), `autocalibrate`, `identify`, `pose`, `warehouse_ingest`, `backfill`, `report`, `export_mp4`, `train_model`. Payloads are JSON; workers import `court_replay` functions (`pipeline.extract` with its `progress` callback writing to the job store).
- Job state persisted in the broker (RQ job meta) and mirrored into `app.db`/warehouse `jobs` table for history; `GET /api/jobs/{id}` keeps its current response shape (`id, state, progress, message, clip_id, started`) so `calibrate.js` polling keeps working; new `GET /api/jobs?state=` and `DELETE /api/jobs/{id}` (cancel).
- Shared storage: workers and server mount the same `/data` volume (clips and videos are files, as today).

### GPU inference service (`src/court_replay/inference/`)
- `InferenceServer`: one process per GPU holding the detector (and later pose/ball/OCR models), accepting requests over a local socket (ZeroMQ, MPL-2.0 / LGPL for libzmq: flag; or plain asyncio TCP with msgpack, Apache-2.0). Requests are micro-batched: collect frames for up to 8 ms or until batch size B (8–16), run one forward pass, return per-request results. Exposes the existing `Detector` protocol through `RemoteDetector`, so `LiveSession` and `pipeline.extract` need no change beyond the factory (`server.LIVE_DETECTOR_FACTORY` already allows a swap).
- Precision/runtime: FP16 autocast on CUDA; optional ONNX export + ONNX Runtime (MIT) CUDA/TensorRT execution providers. Whether RF-DETR's export path supports our model sizes must be verified (flag); TensorRT itself is under NVIDIA's licence (proprietary SDK terms): optional, not bundled.
- Video decode: optional GPU decode via PyAV/ffmpeg with NVDEC (`h264_cuvid`) when available; CPU decode stays the default (`extract/video.py`).

### Multi-stream live
- `/ws/live` sessions keep their per-session state (`LiveSession`: homography, tracker, stats) in the web process but call `RemoteDetector`; per-session queues of depth 1 keep today's stop-and-wait semantics (drop frames rather than lag, `docs/live.md`).
- Server-side streams (`stream` message) can run in a worker (`live_stream` job kind) publishing results via broker pub/sub to the WebSocket handler, so long-running streams do not pin the web process.
- Admission control: `capabilities` reports `live_slots_free`; refuse new streams when GPU latency p95 exceeds a budget.

### Deployment
- `docker-compose.yml`: keep the default service; add profiles:
  - `queue`: `valkey` service, `worker` service (same image, `CMD court-replay worker --queues default,cpu`).
  - `gpu`: `inference` and `worker-gpu` services built with `TORCH_INDEX=https://download.pytorch.org/whl/cu124`, `deploy.resources.reservations.devices: [{driver: nvidia, count: all, capabilities: [gpu]}]`, env `COURT_REPLAY_INFERENCE=tcp://inference:7000`.
- New CLI commands in `cli.py`: `court-replay worker`, `court-replay inference --device cuda:0 --batch 16`.
- Metrics: `/api/metrics` (Prometheus text format via `prometheus-client`, Apache-2.0): queue depth, job durations, GPU batch size, inference latency, live fps per session.

## Implementation steps

1. `jobs/` interface with `InlineQueue` replicating today's `_executor`/`_jobs` behaviour; switch `server.start_extract` to it (no behaviour change; existing tests pass).
2. Persist job records (`app.db` or a JSON file store if collaboration has not landed) so history survives restarts.
3. `RQQueue` backend, `court-replay worker`, progress via job meta, cancel support.
4. compose `queue` profile with Valkey and a CPU worker; docs.
5. `inference/` server with micro-batching and `RemoteDetector` implementing the `Detector` protocol; FP16 on CUDA.
6. Wire `LIVE_DETECTOR_FACTORY` and `pipeline.extract` to `RemoteDetector` when `COURT_REPLAY_INFERENCE` is set.
7. compose `gpu` profile, CUDA build arg, device reservations.
8. Live stream jobs in workers with pub/sub to the WebSocket handler; admission control.
9. Optional ONNX Runtime/TensorRT path and GPU decode, each behind feature flags with fallbacks.
10. Metrics endpoint and a small ops panel in the UI (queue, workers, GPU utilisation).
11. Docs: `docs/deploy.md` (single process, queue, GPU profiles).

## Testing

- Unit: `InlineQueue` and `RQQueue` (with `fakeredis`, BSD-3, in tests) pass the same contract tests: enqueue, progress, cancel, failure messages.
- Inference batching with a fake model: N concurrent clients get correct, unshuffled results; batch sizes grow with load; latency bounded by the batching window.
- Live: three `TestClient` WebSocket sessions with `SequenceDetector` behind `RemoteDetector` produce the same results as in-process detection (`test_live.py` expectations).
- Restart test: enqueue a job, restart the server process, job continues in the worker and status is still queryable.
- Benchmarks (manual, GPU machine): RF-DETR small at 960 px — target ≥ 40 frames/s aggregate on one modern GPU with batching vs ≤ 15 without; record in `docs/deploy.md`.

## Risks and open questions

- Broker licensing: Redis's licence changes matter if the image is redistributed; default to Valkey and keep the protocol generic.
- GPU memory: multiple models (detector, pose, OCR, ball) per GPU; the inference server must load lazily and cap batch sizes.
- CUDA images are large (several GB); keep CPU `full` and `lite` targets as they are.
- Splitting live state (web process) from inference (GPU process) adds a network hop; keep messages small (JPEG bytes in, detection tables out) and measure.
- Stream URLs in workers keep the SSRF risk noted in the README; respect collaboration's admin-only rule.

## Done when

- [ ] Jobs run through a pluggable queue; history survives restarts; inline mode works without a broker.
- [ ] `docker compose --profile gpu up` runs web, Valkey, inference and GPU workers.
- [ ] Live sessions share one batched detector; multi-stream benchmark recorded.
- [ ] Contract and live parity tests pass in CI.
