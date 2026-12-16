# Deploying and scaling

court-replay runs in four shapes. They use the same image, code and data
folder; only environment variables and the compose file differ.

| Shape | Command | Jobs run in | Detector runs in |
| --- | --- | --- | --- |
| One container (default) | `docker compose up --build` | threads in the web server | the web server (CPU, or GPU with the `gpu` image) |
| Queue + CPU workers | `docker compose -f docker-compose.yml -f compose.queue.yml up --build --scale worker=3` | `worker` containers, through Valkey | each worker |
| GPU | `docker compose -f docker-compose.yml -f compose.gpu.yml up --build --scale worker=4` | `worker` containers, through Valkey | one `inference` container per GPU, shared by everyone |
| Apple Silicon Mac | `scripts/mac-inference.sh`, then `docker compose -f docker-compose.yml -f compose.mac.yml up --build` | threads in the web server | a native process on the Mac's GPU (Metal), see [apple-silicon.md](apple-silicon.md) |

## One container

Extraction jobs run one at a time (`COURT_REPLAY_GPU_WORKERS`, default 1).
Downloads and court calibration run two at a time (`COURT_REPLAY_WORKERS`).
Job history is kept in `data/jobs.json`, so it survives a restart. Jobs that
were running when the server stopped are marked "Interrupted by a server
restart"; start them again from the UI.

Live overlay sessions share one detector per model size. A worker thread
collects frames from every open stream for up to `COURT_REPLAY_BATCH_WAIT_MS`
(default 8 ms) or `COURT_REPLAY_BATCH` frames (default 8), and runs them in one
forward pass. Extraction jobs feed the same detector, so a live stream and an
extraction share the model instead of loading it twice.

To use an NVIDIA GPU in this shape, build the `gpu` target and pass the GPU in:

```bash
docker build --target gpu -t court-replay:gpu .
docker run --gpus all -p 8000:8000 -v $PWD/data:/data court-replay:gpu
```

## Queue + CPU workers (`compose.queue.yml`)

This adds Valkey (a BSD-licensed Redis fork) and `worker` containers running
`court-replay worker`. The web server only queues jobs (RQ, on two queues:
`gpu` for extraction, `default` for downloads and calibration) and serves the
UI. Job records live in Valkey, so a web-server restart loses nothing and
workers can be added or removed while jobs wait. Workers mount the same
`./data` folder as the web server.

## GPU (`compose.gpu.yml`)

- **`inference`**: built from the `gpu` target (CUDA PyTorch). It runs
  `court-replay inference --device cuda` on port 7000, holds the detector
  once, and batches frames from every caller: live streams in the web server
  and extraction jobs in every worker. It uses FP16 autocast on CUDA; set
  `COURT_REPLAY_FP16=0` to turn it off.
- **`court-replay`** (web) and **`worker`**: the small `lite` image with
  `COURT_REPLAY_INFERENCE=http://inference:7000`. They decode video, track,
  calibrate and compute stats on CPU, and send JPEG frames to `inference`.
- **`valkey`**: the job queue.

The host needs the NVIDIA driver and the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/).
The default `TORCH_INDEX` is CUDA 12.4 wheels; for another CUDA version set
`TORCH_INDEX=https://download.pytorch.org/whl/cu126` (or similar) before
building. With several GPUs, run one `inference` service per GPU
(`--device cuda:1`, and so on) and point different workers at each one.

Rough sizing: one worker per two or three CPU cores (decoding, tracking and
calibration are CPU work), and `COURT_REPLAY_BATCH` of 16 or more on a modern
GPU. Watch `court_replay_detector_mean_batch` and
`court_replay_queue_depth` (below): if batches stay at 1, the GPU is idle and
more workers will help; if the queue grows while batches are full, add a GPU.

The GPU path has been tested here with a stand-in detector, including batching
across clients over HTTP. It has not been benchmarked on a real GPU yet, so no
throughput figures are published.

## Settings

| Variable | Default | |
| --- | --- | --- |
| `COURT_REPLAY_DATA` | `/data` in Docker | clips, videos, `jobs.json` |
| `COURT_REPLAY_REDIS` | unset | broker URL, e.g. `redis://valkey:6379/0`; unset means in-process jobs |
| `COURT_REPLAY_INFERENCE` | unset | inference service URL, e.g. `http://inference:7000`; unset means a local detector |
| `COURT_REPLAY_DEVICE` | `auto` | `cuda`, `cuda:1`, `mps` or `cpu` for a local detector |
| `COURT_REPLAY_FP16` | `auto` | half precision on CUDA; `1` also tries it on Apple GPUs (`mps`); `0` turns it off |
| `COURT_REPLAY_BATCH` | 8 | largest detector batch |
| `COURT_REPLAY_DISPLAY_FPS` | 30 | most frames per second a server-read live stream sends to the browser |
| `COURT_REPLAY_LIVE_CALIBRATORS` | 2 | background threads for live court searches (shared by all sessions) |
| `COURT_REPLAY_BATCH_WAIT_MS` | 8 | how long to wait to fill a batch |
| `COURT_REPLAY_GPU_WORKERS` | 1 | extraction jobs at once (in-process queue) |
| `COURT_REPLAY_WORKERS` | 2 | downloads and calibrations at once (in-process queue) |
| `COURT_REPLAY_JOB_TIMEOUT` | 21600 | seconds before RQ stops a job |

## Jobs API

| Method | Path | |
| --- | --- | --- |
| `GET` | `/api/jobs?kind=&state=&active=` | jobs, newest first; queued jobs carry `position` (1 = next) |
| `GET` | `/api/jobs/{id}` | one job: `state` (`queued`, `running`, `done`, `error`, `cancelled`), `progress`, `message`, and kind-specific fields (`clip_id`, `video_id`, `result`) |
| `DELETE` | `/api/jobs/{id}` | cancel: a queued job stops at once, a running one at its next progress report |
| `GET` | `/api/capabilities` | `compute`: queue backend, local or remote inference, device and GPUs |
| `GET` | `/api/metrics` | Prometheus text, described below |

## Metrics

`/api/metrics` on the web server, and `/metrics` on the inference service:

- `court_replay_jobs{kind,state}`, `court_replay_queue_depth{pool}`,
  `court_replay_job_seconds{kind,stat}`, `court_replay_workers` (RQ),
  `court_replay_queue_backend{backend}`;
- `court_replay_detector_*{model}` (`court_replay_inference_*` on the
  service): `batches`, `frames`, `busy_s`, `queue`, `mean_batch`,
  `forward_ms_p50` and `forward_ms_p95`;
- `court_replay_live_sessions`, `court_replay_live_fps{session}` and
  `court_replay_live_proc_ms{session}`.
