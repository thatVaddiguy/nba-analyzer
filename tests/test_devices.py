"""Device selection: NVIDIA CUDA, Apple Silicon (MPS) and CPU, without a GPU here.

PyTorch is replaced by a small fake so these run anywhere.
"""

import json
import sys
import threading
import types
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import pytest

from court_replay import _apple_defaults
from court_replay.extract import detect


def fake_torch(cuda=False, mps=False, calls=None):
    torch = types.ModuleType("torch")
    torch.__version__ = "2.6.0"
    torch.float16 = "float16"
    torch.cuda = types.SimpleNamespace(
        is_available=lambda: cuda, device_count=lambda: 1,
        get_device_properties=lambda i: types.SimpleNamespace(name="NVIDIA L4", total_memory=24 * 2**30))
    torch.backends = types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: mps))

    @contextmanager
    def autocast(device_type, dtype=None):
        (calls if calls is not None else []).append((device_type, dtype))
        yield

    torch.autocast = autocast
    return torch


@pytest.fixture
def torch_with(monkeypatch):
    monkeypatch.delenv("COURT_REPLAY_DEVICE", raising=False)
    monkeypatch.delenv("COURT_REPLAY_FP16", raising=False)

    def install(**kw):
        t = fake_torch(**kw)
        monkeypatch.setitem(sys.modules, "torch", t)
        return t

    return install


@pytest.mark.parametrize("cuda,mps,want", [(True, True, "cuda"), (False, True, "mps"), (False, False, "cpu")])
def test_auto_prefers_cuda_then_apple_gpu_then_cpu(torch_with, cuda, mps, want):
    torch_with(cuda=cuda, mps=mps)
    assert detect.select_device("auto") == want


def test_device_env_overrides_auto(torch_with, monkeypatch):
    torch_with(cuda=False, mps=True)
    monkeypatch.setenv("COURT_REPLAY_DEVICE", "cpu")
    assert detect.select_device("auto") == "cpu"
    assert detect.select_device("mps") == "mps"


@pytest.mark.parametrize("cuda,mps,flag,want", [
    (True, False, None, True),    # CUDA: half precision by default
    (False, True, None, False),   # Apple GPU: full precision unless asked
    (False, True, "1", True),
    (True, False, "0", False),
    (False, False, "1", False),   # never on the CPU
])
def test_half_precision_choice(torch_with, monkeypatch, cuda, mps, flag, want):
    torch_with(cuda=cuda, mps=mps)
    if flag is not None:
        monkeypatch.setenv("COURT_REPLAY_FP16", flag)
    assert detect.RFDetrDetector()._use_fp16() is want


def test_half_precision_autocasts_on_the_apple_gpu(torch_with, monkeypatch):
    calls = []
    torch_with(mps=True, calls=calls)
    monkeypatch.setenv("COURT_REPLAY_FP16", "1")
    det = detect.RFDetrDetector()
    det._model = types.SimpleNamespace(predict=lambda images, threshold: ["ok"] * len(images))
    assert det._predict([np.zeros((4, 4, 3), np.uint8)], 0.3) == ["ok"]
    assert calls == [("mps", "float16")]


def test_falls_back_to_full_precision_when_autocast_fails(torch_with, monkeypatch):
    t = torch_with(mps=True)
    monkeypatch.setenv("COURT_REPLAY_FP16", "1")

    def broken(device_type, dtype=None):
        raise RuntimeError("autocast not supported on mps")

    t.autocast = broken
    det = detect.RFDetrDetector()
    det._model = types.SimpleNamespace(predict=lambda images, threshold: ["full"])
    assert det._predict([np.zeros((4, 4, 3), np.uint8)], 0.3) == ["full"]
    assert det._fp16 is False


def test_device_info_names_the_apple_chip(torch_with, monkeypatch):
    from court_replay.inference import service

    torch_with(mps=True)
    monkeypatch.setattr(service, "_apple_chip", lambda: {"index": 0, "name": "Apple M3 Max (Metal)",
                                                         "unified_memory": True, "memory_gb": 64.0})
    info = service.device_info()
    assert info["device"] == "mps"
    assert info["gpus"][0]["name"] == "Apple M3 Max (Metal)"


def test_mps_cpu_fallback_is_set_on_macos_only():
    env = {}
    _apple_defaults("linux", env)
    assert env == {}
    _apple_defaults("darwin", env)
    assert env == {"PYTORCH_ENABLE_MPS_FALLBACK": "1"}
    env = {"PYTORCH_ENABLE_MPS_FALLBACK": "0"}
    _apple_defaults("darwin", env)
    assert env["PYTORCH_ENABLE_MPS_FALLBACK"] == "0"  # the user's choice wins


def test_capabilities_report_the_inference_services_device(monkeypatch):
    """compose.mac.yml: the app in Docker, the detector natively on the Mac's GPU."""
    from fastapi.testclient import TestClient

    from court_replay import server

    class Health(BaseHTTPRequestHandler):
        def do_GET(self):
            body = json.dumps({"ok": True, "device": "mps", "torch": "2.6.0",
                               "gpus": [{"index": 0, "name": "Apple M2 Pro (Metal)"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    httpd = HTTPServer(("127.0.0.1", 0), Health)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        monkeypatch.setenv("COURT_REPLAY_INFERENCE", f"http://127.0.0.1:{httpd.server_port}")
        compute = TestClient(server.create_app()).get("/api/capabilities").json()["compute"]
    finally:
        httpd.shutdown()
    assert compute["inference"] == "remote"
    assert compute["device"] == "mps"
    assert compute["gpus"][0]["name"] == "Apple M2 Pro (Metal)"


def test_device_command(torch_with, capsys):
    from court_replay.cli import main

    torch_with(mps=True)
    assert main(["device"]) == 0
    assert json.loads(capsys.readouterr().out)["device"] == "mps"
