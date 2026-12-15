# syntax=docker/dockerfile:1
#
# Three targets:
#   full (default) – adds CPU PyTorch + RF-DETR so you can extract tracking from
#                    broadcast footage and run the live overlay.
#   gpu            – the same with CUDA PyTorch, for NVIDIA GPUs (run with
#                    --gpus all, or the compose.gpu.yml file). Large: several GB.
#   lite           – replay viewer, demo games, SportVU/CSV import and stats.
#                    With COURT_REPLAY_INFERENCE pointing at a gpu container it
#                    can also extract footage and run the live overlay.
#
#   docker build -t court-replay .                 # full
#   docker build --target gpu -t court-replay:gpu .
#   docker build --target lite -t court-replay .   # lite

FROM python:3.12-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    COURT_REPLAY_DATA=/data
WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install ".[queue]"
RUN useradd --create-home --uid 1000 app && mkdir -p /data && chown app /data
VOLUME ["/data"]
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=4)" || exit 1
CMD ["court-replay", "serve", "--host", "0.0.0.0", "--port", "8000"]

FROM base AS lite
USER app

FROM base AS gpu
# CUDA wheels bring their own CUDA runtime; the host needs only the NVIDIA
# driver and the NVIDIA Container Toolkit.
ARG TORCH_INDEX=https://download.pytorch.org/whl/cu124
RUN pip install --index-url "$TORCH_INDEX" torch torchvision \
 && pip install ".[extract]"
ENV COURT_REPLAY_WEIGHTS=/opt/weights
RUN mkdir -p /opt/weights \
 && (python -c "from court_replay.extract.detect import RFDetrDetector; RFDetrDetector('nano', device='cpu')._load()" \
     || echo "detector weights will be downloaded on first use") \
 && chown -R app /opt/weights
USER app

FROM base AS full
# CPU wheels keep the image a fraction of the CUDA size (see the gpu target).
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
RUN pip install --index-url "$TORCH_INDEX" torch torchvision \
 && pip install ".[extract]"
# Fetch the default detector weights at build time so the container works
# offline. If this download fails the build carries on and they are fetched on
# first use instead.
ENV COURT_REPLAY_WEIGHTS=/opt/weights
RUN mkdir -p /opt/weights \
 && (python -c "from court_replay.extract.detect import RFDetrDetector; RFDetrDetector('nano')._load()" \
     || echo "detector weights will be downloaded on first use") \
 && chown -R app /opt/weights
USER app
