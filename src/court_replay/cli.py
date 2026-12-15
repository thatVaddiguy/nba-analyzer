"""Command line: demo, import, stats, serve, extract."""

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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
