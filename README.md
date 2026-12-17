# court-replay

Turn basketball broadcast footage, live video, or open tracking data into an
interactive replay with live stats. It runs in a Docker container and serves a
web app with no build step.

It is a basketball take on the idea behind football's *pitch-replay*: player
and ball positions in court coordinates feed a 2D/3D replay viewer that works
out possession, passes, shots and box scores as the clip plays.

```
footage ─┐                          ┌─ 2D / 3D replay, trails, heat, spacing, pass lanes
live ────┼─► tracking (court feet) ─┼─ box score, shot chart, plays, player and team panels
SportVU ─┤                          └─ live overlay drawn on the video itself
CSV ─────┘
```

## Quick start (Docker)

```bash
docker compose up --build          # http://localhost:8000
```

That builds the **full** image (CPU PyTorch + the RF-DETR detector), so you can
extract footage and use the live overlay. For the viewer, demo games and the
importers alone, build the much smaller **lite** image:

```bash
COURT_REPLAY_TARGET=lite docker compose up --build
# or: docker build --target lite -t court-replay:lite . && docker run -p 8000:8000 -v $PWD/data:/data court-replay:lite
```

Clips and uploaded videos are kept in `./data`. Set `COURT_REPLAY_PORT` to use
another port.

### Scaling out and GPUs
For an NVIDIA GPU, an Apple Silicon Mac, or to run jobs on separate workers,
use one of the compose override files:

```bash
# Durable job queue (Valkey) and CPU workers
docker compose -f docker-compose.yml -f compose.queue.yml up --build --scale worker=3
# One GPU inference service shared by every live stream and worker (NVIDIA, Linux)
docker compose -f docker-compose.yml -f compose.gpu.yml up --build --scale worker=4
# Apple Silicon (M1 and later): the detector runs natively on the Mac's GPU
scripts/mac-inference.sh                                              # terminal 1
docker compose -f docker-compose.yml -f compose.mac.yml up --build    # terminal 2
```

Containers on macOS can't reach the Mac's GPU, so on a Mac the detector runs
outside Docker and the app sends it frames. See
[docs/apple-silicon.md](docs/apple-silicon.md), which also covers running
everything natively. `court-replay device --bench 24` shows which device the
detector uses (CUDA, Metal or CPU) and how fast it is.

Detection is batched: frames from every live stream and extraction job going
to the same model share forward passes. Jobs show their place in line and can
be cancelled, and job history survives restarts. `/api/metrics` serves
Prometheus metrics. Details, settings and sizing are in
[docs/deploy.md](docs/deploy.md).

Open the app and press **Generate demo game**: it creates a simulated 5-on-5
game, so you can try everything without any data.

## Without Docker

```bash
pip install -e ".[dev]"            # viewer, importers, stats
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu   # Linux/Windows CPU
# On a Mac: pip install torch torchvision   (PyPI wheels use the Apple GPU)
pip install -e ".[extract]"        # footage extraction and live overlay
court-replay demo --serve          # writes a demo clip and opens the viewer on :8000
pytest
```

## What you can do

### Replay viewer
- **2D and 3D** views: press `V` to switch, drag to pan or orbit, scroll to zoom
  (3D shows ball height and shot arcs).
- **Layers**: trails, player labels (name, number or speed), space control
  (Voronoi), heat maps per team or player, team spacing hulls, pass lanes,
  defensive matchups, follow-ball camera, on-court HUD. Choose from three court
  themes.
- **Timeline** shaded by possession and marked with shots, passes, turnovers and
  rebounds. Click to seek, shift-drag to loop a section, and use `[` and `]` to
  jump between plays.
- **Side panel**: sortable box score, play-by-play list (filter it and click to
  jump), shot chart with made/missed and twos/threes, player cards (speed graph,
  distance, heat map; editable name, number, position and team), and a team
  comparison (possession, passing, spacing, distance, top speed). Team names and
  colours can be edited too.
- **Tools**: draw on the court (`D`), measure distances (`M`), export a PNG,
  record a WebM of the view, download the tracking as CSV.
- **Video sync**: clips extracted from footage play the source video next to the
  replay, with detection boxes drawn on top.

Press `?` in the viewer for the full list of shortcuts:

| Key | Action | Key | Action |
| --- | --- | --- | --- |
| Space | play / pause | V | 2D ↔ 3D |
| ← → | seek 5 s (Shift: 1 s) | , . | step one frame |
| ↑ ↓, 1–8 | playback speed | [ ] | previous / next play |
| T | trails | L | cycle labels |
| C | space control | H | cycle heat map |
| S | spacing hulls | P | pass lanes |
| G | matchups | F | follow the ball |
| I | HUD | N | next player (when one is selected) |
| D / M | draw / measure | X | clear drawings |
| R | restart (or loop start) | Esc | deselect |

### Data sources
1. **Demo game**: a simulated game with dribbles, passes, steals, shot arcs,
   rebounds and a clock, plus ground truth that the tests check stats against.
2. **NBA SportVU** (2015–16 open tracking logs, `.json` or `.7z`): pick a period
   and time range. Duplicate moments are dropped, and gaps become cuts.
3. **CSV**: columns `frame` (or `t`), `track_id`, `role`, `x`, `y`, and optionally
   `z`, `observed`, `confidence`, `name`, `number`, in feet or
   metres, from the court's centre or a corner. See
   [docs/tracking-format.md](docs/tracking-format.md).
4. **Broadcast footage** (full image): upload a video, then click 4 or more
   court landmarks on one or more keyframes. Rims count too (they sit 10 ft up,
   so they're kept out of the floor homography and used for shots). Then run
   extraction. The pipeline:
   - follows the camera by chaining optical-flow homographies between your
     keyframes, with people masked out;
   - finds people and the ball with RF-DETR (Apache-2.0, COCO weights);
   - tracks players on the court plane with Hungarian matching and a motion
     model, filling short gaps;
   - splits teams by clustering shirt colours (CIELAB 2-means); striped,
     low-chroma shirts become referees;
   - places the ball on the ground under its holder, at the rim, or
     interpolated, and marks each point as observed or estimated.

### YouTube links
Paste a YouTube link into the **Videos** panel on the library page. The server
downloads the video (picture only, up to 720p) and keeps it in `data/videos`
until you delete it with 🗑. Clips you extracted from it are kept. Each stored
video has two actions:

- **● Overlay**: plays it in real time with the tracking overlay and live stats.
  When you press Calibrate, playback pauses on that frame, so the landmarks you
  click line up exactly.
- **⌖ Full replay**: calibrate and extract it into a replay with a box score,
  shot chart and the rest.

Right after a download or upload, the server looks for the court in frames
sampled every 4 seconds (see [Automatic court calibration](#automatic-court-calibration)),
so the video is usually ready to analyse without clicking anything. The panel
shows "court found (score)" or "not calibrated".

On the Live page, **▶ YouTube** can also stream a link without saving it, which
is the only option for a live broadcast. Uploaded files are listed in the same
panel.

YouTube sometimes asks servers to "sign in to confirm you're not a bot",
especially cloud machines; a home connection usually works. If it happens,
export your browser's YouTube cookies to `data/cookies.txt` (Netscape format)
and set `COURT_REPLAY_YTDLP_COOKIES=/data/cookies.txt`. Videos longer than 240
minutes are refused; change the limit with `COURT_REPLAY_YOUTUBE_MAX_MINUTES`.
Downloading is against YouTube's terms unless you own the video or have
permission, so use footage you have the rights to.

### Automatic court calibration
The court lines are found without clicks, and nothing assumes a team's
colours: every frame learns its own floor.

1. **Floor.** The smooth parts of the picture are grouped by colour, and the
   biggest group low in the frame is taken as the bare floor (colour groups
   only a shade apart, which lighting makes of one wooden floor, count as one). The crowd is
   recognised by its texture (strong edges pointing every way), not its colour.
2. **Paint and lines.** Areas painted a different colour from the floor (lane,
   apron, centre circle) give their borders; light or dark thin lines on the
   floor are found too. Players and referees are masked out.
3. **Camera.** A painted four-sided area is tried as either lane, which pins
   the camera down at once. Otherwise the camera is searched for: on a real
   floor first from a standard NBA main-camera position (centre line, about
   110 ft back from the near sideline, 40 ft up), searching only pan, tilt and
   zoom; then over every pose (position too). Once a video's shots have given
   a few fits, its own camera position is worked out from them (one position
   explains them all) and used instead. The best poses are refined against
   the lines.
4. **Score.** Each fit is scored by F1 (projected court lines that land on
   lines, and lines the court explains), counting only the visible floor, and
   by how much of the floor falls on the court. A fit is kept at 0.38 or more
   when a floor was found, 0.45 or more otherwise, and only with the camera on
   the near sideline. Close-ups, crowd shots and graphics give no fit rather
   than a wrong one.

A frame takes about 0.5 s on CPU when a lane is found and 2–3 s when the
search has to run.

**Benchmark.** `tests/data/calib_gt` holds 12 stills from the four broadcast
test clips (both baskets, wide and tight zooms) with the court lines labelled
by hand, snapped to the image edges and intersected. These labels are good to
about 0.2–1 ft (lens distortion bends the widest views). `court-replay
bench-calib` scores auto-calibration against them: the share of stills
found, and the error in feet over the floor the camera sees. With no person
boxes and no prior (the hardest case):

| | found | median error | worst 90th percentile |
| --- | --- | --- | --- |
| before | 4 of 12 | 0.62 ft | 6.0 ft |
| now | 11 of 12 | 0.49 ft | 4.1 ft |

Most of the gain comes from searching from the main-camera position. That
position was measured on these same stills, so the next arena's footage may
do less well; the search allows about 20 ft either way. During
extraction, camera motion carries a fit along between keyframes, so a clip
needs only some frames to be found. The tests also run
real frames with their colours turned (purple paint to green, gold floor to
blue) and expect the same fit.

#### Highlight videos: camera shots

Highlight reels cut between the wide game camera, close-ups, replays, the
bench and the crowd, and a fit is lost at every cut. So after a download or
upload the video is first split into **camera shots**:

1. **Cuts** are found by comparing colour histograms of consecutive frames
   (a cut scores 0.5 or more; ordinary panning about 0.08).
2. **Each shot is sorted** by how much of the picture is court floor:
   a wide game shot shows 15–72% floor, while a close-up on the floor fills
   75% or more and a crowd or bench shot has almost none.
3. **Each wide shot is calibrated** by trying a frame every 0.5 s until the
   court is found. Once three shots are calibrated, the main camera's position
   is worked out from them (`camera` in `shots.json`), and every other shot
   searches only where that camera points and its zoom; shots tried before it
   was known get a second look at the end. When a detector service is running
   (`COURT_REPLAY_INFERENCE`, or `COURT_REPLAY_SHOT_BOXES=1`), players are
   masked out of each try too. The camera motion then carries the fit back to the shot's
   first frame, so the shot is covered from start to end.
4. The result is saved as `shots.json`, and one or two keyframes per wide shot
   go into `calibration.json`.

Then everything uses it:

- **Live overlay** plays only the wide shots (close-ups and replays are
  skipped), and each one starts already calibrated, with no search and no
  wrong fit carried over a cut.
- **Extraction** skips detection on the other shots. Their frames stay in the
  clip as empty frames, so the replay stays in step with the video.
- **Save wide shots as a new video** (`POST /api/videos/{id}/wide_cut`) writes a
  video with only the wide shots, back to back, already calibrated.

On the four real highlight clips, 22 of 23 wide shots were calibrated (20
before the camera position was used) and every close-up was spotted.

Sorting runs in the background and in parallel: the video is read once for
its cuts, and each shot is sorted as soon as it ends, by worker processes
(`COURT_REPLAY_SHOT_WORKERS`, default: the cores but one, at most 8). The
shot list is saved as it grows, so a long video can be watched straight away:
the overlay skips the close-ups already found, the part not sorted yet plays
as it is (hatched on the seek bar), and new shots are picked up as they come.
A 30 s clip takes about 45 s with 3 workers (75 s with one); more cores make
it proportionally faster. Videos downloaded before this existed show **Find
camera shots** on the overlay's playback bar and in the Videos menu.
`GET /api/videos/{id}/shots` lists the shots.

Where it runs:

- **After every download and upload**: the shot analysis above. `POST
  /api/videos/{id}/autocalibrate` re-runs it; with `{"every_s": 4}` it samples
  frames every 4 s instead, which is the old behaviour.
- **On the calibration page**: **✨ Find court here** fits the current frame,
  and **✨ Whole video** samples the whole video. Auto keyframes show dashed
  lines and a ✨. Moving any point turns the keyframe into a manual one.
  Clicked keyframes always win over automatic ones.
- **During extraction** (the "Find the court automatically" box, on by
  default): the court is re-found at the start, after every camera cut, and
  every 8 seconds, so cuts to another angle no longer break tracking.
- **In the live overlay** (**✨ Auto court**, on by default): the same happens
  at the start and after cuts, with a re-check every 5 s. The search runs in
  the background, so the picture never waits for it. A hand calibration wins
  until the camera cuts away.

Frames with no lane in view and few clean lines are often left without a
fit; a manual keyframe fills the gap, which is what the Calibrate tools are
for.

### Live overlay on real-time footage
Open **● Live overlay** and choose a source:

- **Camera**: a webcam or capture card (a broadcast feed through HDMI).
- **Screen / tab**: share a browser tab or window that shows a game stream.
- **Video file**: played in real time, as if live.
- **YouTube** / **Stored video**: a YouTube link (downloaded and kept, or
  streamed) or a video already stored on the server, played in real time.
- **Stream URL**: the server reads `rtsp://`, `rtmp://`, `http(s)://` (HLS),
  `udp://` or `srt://` itself.

The court is found automatically (**✨ Auto court**). To place it by hand, press
**Calibrate**: the frame freezes so you can click four or more landmarks.
Then the overlay follows the camera as it pans and draws on the video:

- floor rings and boxes in team colours;
- labels for speed, distance and tracker ID;
- trails, spacing hulls and pass lanes;
- a radar minimap;
- the court lines, off by default (turn them on under **Layers** to check
  the calibration).

The side panel shows possession, passes, turnovers, spacing, the players in
view and timings (overlay fps, server ms/frame, round trip).

**Slower playback** (the **1×** button on the playback bar, or **S**: 1×, ½×,
¼×) gives the analysis more time per frame on stored videos, files and
YouTube videos: at ½× a CPU detector gets through about twice as many of the
video's frames, so tracking is denser and fast pans lose the court less often.
The stats stay in video time. It doesn't make the court search itself more
accurate (the frames are the same ones), and live broadcasts can't be slowed. **Record** keeps
the tracking (10 Hz), and **Save clip** opens it in the full replay viewer.

How it works: the browser sends JPEG frames over a WebSocket, scaled down to
960 px wide. It sends the next frame only once a result comes back, so a slow
detector drops frames rather than falling behind. On CPU the nano model runs at
a few frames per second; with a GPU it is close to real time, and several
streams share one batched detector. The protocol is in
[docs/live.md](docs/live.md).

## Command line

```bash
court-replay demo --seconds 120 --seed 3 -o data/clips/demo
court-replay import sportvu 0021500495.7z --period 2 --start 300 --end 420 -o data/clips/q2
court-replay import csv tracks.csv --fps 25 --units m --origin corner -o data/clips/mine
court-replay extract game.mp4 --calibration cal.json -o data/clips/game --start 60 --end 90 --detector small
court-replay extract game.mp4 --auto-calibrate -o data/clips/game   # no clicks
court-replay stats data/clips/q2
court-replay bench-calib                                       # auto-calibration vs hand-labelled stills
court-replay serve --host 0.0.0.0 --port 8000
court-replay worker --redis redis://localhost:6379/0           # run queued jobs
court-replay inference --device cuda --batch 16 --port 7000   # shared GPU detector
court-replay device --bench 24                                # CUDA, Apple GPU (mps) or CPU? how fast?
```

## How the stats work (and what they are not)

All stats come from positions alone, with no play-by-play feed:

- **Ownership**: the nearest player within 3 ft of a ball that is low (≤ 8 ft)
  and slow (≤ 30 ft/s). Hysteresis keeps it from flickering between players
  close together.
- **Passes**: ownership changes between team-mates. **Turnovers/steals**:
  ownership changes between teams with no shot in between.
- **Shots**: a free ball that reaches a rim (within 2.2 ft, 8.5–14 ft up). It
  counts as made if it drops through 10 ft at the rim. Threes come from where
  the shooter last touched the ball.
- **Rebounds**, **assists** (a made shot within 4 s of catching a team-mate's
  pass), **shot contest** (nearest defender at release),
  **possession**, **distance**, **speed** (smoothed, with tracking glitches
  removed) and **spacing** (convex-hull area).

On the demo game, the test suite checks these against the simulator's ground
truth: shots match exactly, and passes are within a few. On real footage they
are only as good as the tracking. The broadcast camera shows only part of the
court, players hide each other, and the ball is often hidden, so treat
extracted and live stats as estimates. Clips record which points were seen and
which were filled in.

## Project layout

```
src/court_replay/
  tracking.py      clip format (match.json + frames.parquet + clock.parquet)
  stats.py         ownership, events, box score, spacing
  synthetic.py     5-on-5 simulator for the demo game and tests
  importers.py     SportVU and CSV
  live.py          real-time session: tracking, team split, running stats
  youtube.py       YouTube links through yt-dlp: resolve a stream, or download and keep
  server.py        FastAPI: REST API, WebSocket /ws/live, static web app
  jobs/            job queue: in-process threads or RQ workers on Valkey; job history
  inference/       batched detector, inference service and its HTTP client
  metrics.py       Prometheus text for /api/metrics
  extract/         calibration, homography, camera motion, detector, tracker, teams, pipeline
  web/             vanilla JS + Canvas viewer (no build step)
tests/             unit and end-to-end tests (synthetic broadcast video with known truth)
```

## Roadmap: toward a terminal for NBA analytics

The goal is a Bloomberg-style terminal for basketball: every game, live and
historical, with tracking, video and stats in one keyboard-driven workspace.
Each feature below has its own branch, cut from `main`, and a step-by-step
plan in [docs/roadmap](docs/roadmap/README.md).

| Area | Feature | Branch |
| --- | --- | --- |
| Tracking | ✅ Automatic court calibration (no clicking landmarks; handles camera cuts). Merged into `main` | `feature/auto-calibration` |
| Tracking | Player identification: jersey-number OCR, rosters, re-identification | `feature/player-identification` |
| Tracking | 3D ball tracking: ball detector + flight physics, release angle, arc | `feature/ball-3d-tracking` |
| Tracking | Pose estimation: shooting form, jump height, fatigue signals | `feature/pose-estimation` |
| Tracking | Multi-camera fusion | `feature/multi-camera-fusion` |
| Data | Play-by-play sync: official events, scores and names aligned to tracking | `feature/play-by-play-sync` |
| Data | Live game feed: scoreboard ticker and streaming play-by-play for every game | `feature/live-game-feed` |
| Data | Data warehouse: games, players, seasons, events in DuckDB/Parquet, plus backfill | `feature/data-warehouse` |
| Analytics | Shot quality (expected points) and shot-making over expectation | `feature/shot-quality-model` |
| Analytics | Play-type classifier: pick-and-roll, iso, post-up, handoff, transition | `feature/play-type-classifier` |
| Analytics | Defensive analytics: matchups, switches, help, contests, rim protection | `feature/defensive-analytics` |
| Analytics | Lineup analytics: stints, on/off, net rating | `feature/lineup-analytics` |
| Analytics | Live win probability and leverage | `feature/win-probability` |
| Analytics | Similarity search: "plays like this", "players like this" | `feature/similarity-search` |
| Analytics | Projections, with optional comparison to market lines | `feature/projections-and-props` |
| Terminal | Terminal workspace: command line with function codes, docked panels, watchlists | `feature/terminal-workspace` |
| Terminal | Clip search: query a video library into playlists | `feature/clip-search` |
| Terminal | Alerts: streaks, runs, lineup changes, fatigue, foul trouble | `feature/alerts` |
| Terminal | Natural-language questions answered over the data, with sources | `feature/natural-language-query` |
| Terminal | Scouting and game reports (HTML/PDF) | `feature/scouting-reports` |
| Platform | Collaboration: accounts, shared annotations, playlists, roles | `feature/collaboration` |
| Platform | Public API, Python SDK and Excel/Sheets export | `feature/public-api-sdk` |
| Platform | ✅ GPU scaling: batched inference, multi-stream live, job workers. Merged into `main` (not yet benchmarked on a real GPU) | `feature/gpu-scaling` |

## Notes

- The server is meant for your own machine or LAN. It has no authentication,
  and the stream-URL and YouTube features make the server open the URLs it is
  given. Put it
  behind a reverse proxy with authentication before exposing it more widely.
- Use footage and tracking data you have the rights to use.
- The full image downloads RF-DETR weights during the build; if that fails,
  they download the first time they are needed.

## Licence

MIT, see [LICENSE](LICENSE). RF-DETR is Apache-2.0; the NBA SportVU logs belong
to their owners and are not included.
