"""Command line: demo, import, stats, serve, extract, worker, inference."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .tracking import Clip, data_dir


def _serve(host: str, port: int, open_clip: str | None = None) -> None:
    import uvicorn

    print(f"court-replay on http://{host}:{port}" + (f"/#/clip/{open_clip}" if open_clip else ""), file=sys.stderr)
    uvicorn.run("court_replay.server:app", host=host, port=port, log_level="info")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="court-replay", description="Interactive basketball replays from tracking data or footage.")
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("demo", help="write the synthetic demo clip (and optionally serve it)")
    d.add_argument("--seconds", type=float, default=120)
    d.add_argument("--seed", type=int, default=0)
    d.add_argument("-o", "--out", type=Path)
    d.add_argument("--serve", action="store_true")
    d.add_argument("--host", default="127.0.0.1")
    d.add_argument("--port", type=int, default=8000)

    i = sub.add_parser("import", help="convert tracking data to a clip")
    i.add_argument("kind", choices=["sportvu", "csv"])
    i.add_argument("path", type=Path)
    i.add_argument("-o", "--out", type=Path)
    i.add_argument("--period", type=int)
    i.add_argument("--start", type=float, default=0.0)
    i.add_argument("--end", type=float, default=120.0)
    i.add_argument("--fps", type=float, default=25.0)
    i.add_argument("--units", choices=["ft", "m"], default="ft")
    i.add_argument("--origin", choices=["center", "corner"], default="center")

    s = sub.add_parser("stats", help="print team and player totals as JSON")
    s.add_argument("clip", type=Path)

    v = sub.add_parser("serve", help="run the web viewer")
    v.add_argument("--host", default="127.0.0.1")
    v.add_argument("--port", type=int, default=8000)

    e = sub.add_parser("extract", help="footage + calibration.json (or --auto-calibrate) -> clip (needs the extract extra)")
    e.add_argument("video", type=Path)
    e.add_argument("--calibration", type=Path, help="keyframes from the calibration page")
    e.add_argument("--auto-calibrate", action="store_true",
                   help="find the court automatically (at the start, after cuts, every few seconds)")
    e.add_argument("-o", "--out", type=Path, required=True)
    e.add_argument("--start", type=float, default=0.0)
    e.add_argument("--end", type=float)
    e.add_argument("--stride", type=int, default=1)
    e.add_argument("--detector", default="nano")
    e.add_argument("--home-name", default="Home")
    e.add_argument("--away-name", default="Away")
    e.add_argument("--home-attacks", choices=["left", "right"])

    w = sub.add_parser("worker", help="run queued jobs from the broker in COURT_REPLAY_REDIS (needs the queue extra)")
    w.add_argument("--queues", default="gpu,default", help="comma-separated RQ queues, in priority order")
    w.add_argument("--redis", help="broker URL (default: $COURT_REPLAY_REDIS)")
    w.add_argument("--burst", action="store_true", help="exit once the queues are empty")

    inf = sub.add_parser("inference", help="serve the detector to other processes, batching their frames")
    inf.add_argument("--host", default="0.0.0.0")
    inf.add_argument("--port", type=int, default=7000)
    inf.add_argument("--device", default="auto", help="auto, cuda, cuda:1, mps or cpu")
    inf.add_argument("--batch", type=int, help="largest batch (default: $COURT_REPLAY_BATCH or 8)")
    inf.add_argument("--wait-ms", type=float, help="how long to wait to fill a batch (default 8)")

    dv = sub.add_parser("device", help="show the device the detector will use (CUDA, Apple MPS or CPU)")
    dv.add_argument("--device", default="auto", help="auto, cuda, cuda:1, mps or cpu")
    dv.add_argument("--bench", type=int, default=0, metavar="N",
                    help="also time N frames through the detector (needs the extract extra)")
    dv.add_argument("--detector", default="nano")

    bc = sub.add_parser("bench-calib", help="auto-calibration against hand-labelled broadcast stills (error in feet)")
    bc.add_argument("--data", type=Path, help="ground-truth folder (default: tests/data/calib_gt)")
    bc.add_argument("--camera", help="known camera position x,y,z in court feet (search pan, tilt and zoom only)")
    bc.add_argument("--thorough", action="store_true", help="also optimise every search seed (slower)")
    bc.add_argument("--frames", nargs="*", help="only these stills")
    bc.add_argument("--json", action="store_true", help="print the results as JSON")

    args = p.parse_args(argv)
    clips = data_dir() / "clips"
    if args.cmd == "demo":
        from .synthetic import synthetic_clip

        clip_id = f"demo-seed{args.seed}-{int(args.seconds)}s"
        out = args.out or clips / clip_id
        synthetic_clip(args.seconds, seed=args.seed).save(out)
        print(f"wrote {out}", file=sys.stderr)
        if args.serve:
            _serve(args.host, args.port, out.name)
    elif args.cmd == "import":
        from .importers import import_csv, import_sportvu

        if args.kind == "sportvu":
            clip = import_sportvu(args.path, args.period, args.start, args.end)
        else:
            clip = import_csv(args.path, args.fps, args.units, args.origin)
        out = args.out or clips / args.path.stem.replace(".", "-")
        clip.save(out)
        print(f"wrote {out} ({clip.meta.n_frames} frames)", file=sys.stderr)
    elif args.cmd == "stats":
        from .stats import summary

        print(json.dumps(summary(Clip.load(args.clip)), indent=2))
    elif args.cmd == "serve":
        _serve(args.host, args.port)
    elif args.cmd == "extract":
        from .extract.calibration import Calibration
        from .extract.pipeline import ExtractOptions, extract

        if args.calibration is None and not args.auto_calibrate:
            p.error("extract needs --calibration or --auto-calibrate")
        cal = Calibration.from_json(json.loads(args.calibration.read_text())) if args.calibration else None
        opts = ExtractOptions(args.start, args.end, args.stride, args.home_name, args.away_name, args.detector,
                              args.home_attacks, auto_calibrate=args.auto_calibrate)
        extract(args.video, cal, args.out, opts, lambda f, m: print(f"{f:5.0%} {m}", file=sys.stderr))
        print(f"wrote {args.out}", file=sys.stderr)
    elif args.cmd == "worker":
        import os

        url = args.redis or os.environ.get("COURT_REPLAY_REDIS")
        if not url:
            p.error("worker needs --redis or COURT_REPLAY_REDIS (e.g. redis://valkey:6379/0)")
        os.environ["COURT_REPLAY_REDIS"] = url
        try:
            from rq import Queue, Worker
        except ImportError:
            p.error("the worker needs RQ: pip install 'court-replay[queue]'")
        from .jobs.queue import redis_connection

        conn = redis_connection(url)
        queues = [Queue(name.strip(), connection=conn) for name in args.queues.split(",") if name.strip()]
        print(f"worker on {', '.join(q.name for q in queues)}", file=sys.stderr)
        Worker(queues, connection=conn).work(burst=args.burst)
    elif args.cmd == "bench-calib":
        from .extract import bench

        kw = {"thorough": True} if args.thorough else {}
        if args.camera:
            kw["camera"] = tuple(float(c) for c in args.camera.split(","))
        res = bench.run(bench.auto(**kw), args.data or bench.DEFAULT_DATA, args.frames,
                        lambda i, n, name: print(f"[{i + 1}/{n}] {name}", file=sys.stderr))
        print(json.dumps(res.as_dict(), indent=2) if args.json else bench.format_summary(res))
    elif args.cmd == "device":
        from .inference.service import device_info

        info = device_info(args.device)
        print(json.dumps(info, indent=1))
        if info["device"] is None:
            print("PyTorch is not installed: detection is unavailable (see the extract extra).", file=sys.stderr)
            return 1
        if args.bench:
            print(json.dumps(_bench(args.detector, args.device, args.bench)))
    elif args.cmd == "inference":
        import uvicorn

        from .inference.service import create_inference_app, device_info

        print(f"inference on {device_info(args.device)}", file=sys.stderr)
        uvicorn.run(create_inference_app(args.device, args.batch, args.wait_ms), host=args.host, port=args.port,
                    log_level="warning")
    return 0


def _bench(size: str, device: str, n: int) -> dict:
    """Frames per second of the detector on 1280x720 frames (after a warm-up)."""
    import time

    import numpy as np

    from .extract.detect import RFDetrDetector, select_device

    det = RFDetrDetector(size=size, device=device)
    image = np.random.default_rng(0).integers(0, 255, (720, 1280, 3), dtype=np.uint8)
    det.detect([(0, image)] * det.batch)  # loads the model and warms the GPU up
    t = time.perf_counter()
    det.detect([(i, image) for i in range(n)])
    dt = time.perf_counter() - t
    return {"device": select_device(device), "detector": size, "frames": n, "fps": round(n / dt, 1),
            "fp16": det._use_fp16()}


if __name__ == "__main__":
    raise SystemExit(main())
