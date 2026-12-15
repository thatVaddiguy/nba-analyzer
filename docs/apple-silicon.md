# Apple Silicon Macs (M1 and later)

The detector (RF-DETR on PyTorch) runs on an M-series Mac's GPU through
Metal (PyTorch's `mps` device). Everything else (court calibration, tracking,
the web app) runs on the CPU, as it does everywhere.

Docker on macOS runs Linux in a virtual machine, and containers can't reach
the Mac's GPU. So on a Mac the detector runs natively and the app either
runs natively too or stays in Docker and sends frames to it.

## App in Docker, detector on the GPU (recommended)

```bash
scripts/mac-inference.sh                                              # terminal 1
docker compose -f docker-compose.yml -f compose.mac.yml up --build    # terminal 2
```

`scripts/mac-inference.sh` does this:

1. The first time, it makes `.venv-mac` (with `uv` if installed, otherwise
   `python3 -m venv`) and installs the app with PyTorch from PyPI. PyTorch's
   macOS wheels include Metal support.
2. It checks that PyTorch can use the GPU (`court-replay device --device mps`)
   and times 24 frames (`DETECTOR_CHECK=0` skips that). If Metal isn't usable
   (macOS older than 12.3), it falls back to the CPU and says so.
3. It serves the detector on `127.0.0.1:7000` (`HOST` and `PORT` change that).
   Model weights are cached in `data/weights`.

`compose.mac.yml` runs the small `lite` image and points it at
`http://host.docker.internal:7000`. Live overlays and extraction jobs batch
their frames into that one detector. Open <http://localhost:8000>; the live
overlay's side panel shows **Detector: Apple M… (Metal) (inference service)**.

Docker Desktop and OrbStack resolve `host.docker.internal` by themselves.
For Colima, the override maps it to the host gateway. If the container can't
reach a detector bound to `127.0.0.1`, start it with
`HOST=0.0.0.0 scripts/mac-inference.sh`. That also exposes it to your
network, so do it only on a network you trust.

## Everything native

```bash
python3 -m venv .venv-mac && source .venv-mac/bin/activate
pip install torch torchvision          # PyPI wheels include Metal (MPS)
pip install -e ".[extract]"
court-replay device --bench 24         # should say "device": "mps"
court-replay serve                     # http://127.0.0.1:8000
```

`auto` picks CUDA, then Metal, then the CPU, so nothing else needs setting.
`COURT_REPLAY_DEVICE=cpu` forces the CPU.

## Settings

| Variable | Default on a Mac | |
| --- | --- | --- |
| `COURT_REPLAY_DEVICE` | `auto` (→ `mps`) | `mps` or `cpu` |
| `COURT_REPLAY_FP16` | off on Metal | `1` tries half precision (autocast on `mps`, PyTorch 2.5 or later); it falls back to full precision if the model or PyTorch can't |
| `COURT_REPLAY_BATCH` | 8 | frames per forward pass; 4–8 suits most M-series chips |
| `PYTORCH_ENABLE_MPS_FALLBACK` | `1` (set by the app) | runs the few operations Metal lacks on the CPU instead of failing |

## Notes

- Memory is shared between the CPU and GPU. The `nano` and `small` detectors
  fit comfortably on any M-series Mac. Use `medium` or `base` on 16 GB or
  more.
- The first run downloads the model weights. The first batch is slow while
  Metal compiles its kernels, so the speed check warms up before timing.
- The CUDA image (`compose.gpu.yml`) is for NVIDIA GPUs on Linux and won't
  run on a Mac. The default `full` image does build on a Mac (arm64), but
  inside Docker it uses the CPU only.
