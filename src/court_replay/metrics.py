"""Prometheus text format for /api/metrics (written by hand: no extra dependency)."""

from __future__ import annotations


def _label(v) -> str:
    return str(v).replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ")


def _metric(name: str, kind: str, help_: str, samples) -> list[str]:
    lines = [f"# HELP {name} {help_}\n", f"# TYPE {name} {kind}\n"]
    for labels, value in samples:
        tag = ",".join(f'{k}="{_label(v)}"' for k, v in labels.items())
        lines.append(f"{name}{{{tag}}} {value}\n" if tag else f"{name} {value}\n")
    return lines


def job_lines(stats: dict) -> list[str]:
    out = _metric("court_replay_jobs", "gauge", "Jobs in the history by kind and state.",
                  [({"kind": k, "state": s}, n) for (k, s), n in sorted(stats["by_state"].items())])
    out += _metric("court_replay_queue_depth", "gauge", "Jobs waiting to start, by pool.",
                   [({"pool": p}, stats["queued_by_pool"].get(p, 0)) for p in ("gpu", "default")])
    samples = []
    for kind, durs in sorted(stats["durations"].items()):
        samples += [({"kind": kind, "stat": "count"}, len(durs)), ({"kind": kind, "stat": "sum"}, round(sum(durs), 3))]
    out += _metric("court_replay_job_seconds", "gauge", "Run time of finished jobs (count and sum), by kind.", samples)
    if stats.get("workers") is not None:
        out += _metric("court_replay_workers", "gauge", "RQ workers connected to the broker.", [({}, stats["workers"])])
    out += _metric("court_replay_queue_backend", "gauge", "Job queue backend in use.", [({"backend": stats["backend"]}, 1)])
    return out


def detector_lines(stats: dict, prefix: str = "court_replay_detector") -> list[str]:
    out = []
    for key, help_, kind in (
        ("batches", "Forward passes run.", "counter"),
        ("frames", "Frames detected.", "counter"),
        ("busy_s", "Seconds spent in forward passes.", "counter"),
        ("queue", "Frames waiting for a batch.", "gauge"),
        ("mean_batch", "Mean batch size over the last 200 passes.", "gauge"),
        ("forward_ms_p50", "Median forward-pass time (ms), last 200 passes.", "gauge"),
        ("forward_ms_p95", "95th percentile forward-pass time (ms), last 200 passes.", "gauge"),
    ):
        out += _metric(f"{prefix}_{key}", kind, help_, [({"model": m}, s[key]) for m, s in sorted(stats.items())])
    return out


def live_lines(sessions: list[dict]) -> list[str]:
    out = _metric("court_replay_live_sessions", "gauge", "Open live overlay sessions.", [({}, len(sessions))])
    out += _metric("court_replay_live_fps", "gauge", "Frames processed per second, per live session.",
                   [({"session": s["id"]}, s["fps"]) for s in sessions])
    out += _metric("court_replay_live_proc_ms", "gauge", "Server time per frame (ms), per live session.",
                   [({"session": s["id"]}, s["proc_ms"]) for s in sessions])
    return out
