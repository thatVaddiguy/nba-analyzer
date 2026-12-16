# Live overlay protocol

The live page talks to `ws://<host>/ws/live`. If the server has no detector
(the lite image), it sends one `{"type": "error"}` message and closes.

## Client → server

**Binary message**: one JPEG frame. The browser sends frames 960 px wide and
waits for the result before sending the next one (stop-and-wait), so a slow
detector drops frames rather than queueing them. Binary frames are ignored
while the server is reading a stream itself.

**Text messages** (JSON):

| `type` | Fields | Effect |
| --- | --- | --- |
| `calibrate` | `points: {landmark: [u, v]}`, `width`, `height` | fit the court homography in the pixel space of a `width`×`height` frame; resets camera motion and the tracker |
| `record` | `on: bool` | start or stop keeping tracking (10 Hz) for a clip |
| `reset` | | zero the running stats |
| `save` | `title` | write the recording as a clip; replies `{"type": "saved", "id"}` |
| `stream` | `url` or `video_id`, `every`, `wide_only` | the server reads the source itself, in real time (it drops frames when it falls behind), processing every `every`-th frame. `url` is a YouTube link or an `rtsp`/`rtmp`/`http(s)`/`udp`/`srt` URL; `video_id` is a stored video. With `wide_only` (default true) and a stored video whose shots were analysed, only wide shots are played |
| `seek` | `t` (seconds) | jump to a time in a stored video or a downloaded/finite stream. Paused, the frame there is sent and analysed and the stream stays paused. A time inside a skipped shot lands on the next wide shot |
| `speed` | `speed` (0.1–1) | play a server-read stored video or finite stream slower, giving the detector more time per frame; replies `{"type": "speed", "speed"}`. Kept for the next `stream` on this connection; live sources always play at 1 |
| `seek_hint` | `t` | sent while a seek slider is dragged; the server ignores it |
| `pause` | | pause a server-read stream; the server re-sends the frame it stopped on, then `paused` |
| `resume` | | resume; after a `calibrate`, the frame it paused on is processed again first, as the anchor for camera tracking |
| `stop_stream` | | stop reading the stream |
| `autocalibrate` | `on: bool` | find the court automatically at the start, after camera cuts and every 5 s; replies `{"type": "autocalibrate", "on"}`. A `calibrate` by hand wins until the camera cuts away |

Landmark names are the keys of `LANDMARKS` in
`src/court_replay/extract/court_model.py`, e.g. `left_far_corner`,
`right_ft_near`, `far_midcourt` or `left_rim` (rims are 10 ft up and are used
only to find shots). At least four floor points are needed, and they must not
all lie on one line.

## Server → client

| `type` | Payload |
| --- | --- |
| `result` | one per processed frame, see below. `H`, `rims` and `calib` are left out while no court is in view (`calibrated` false) |
| `calibrated` | `ok`, `error_ft` (leave-one-out error; null with fewer than 5 points) |
| `recording`, `reset`, `saved`, `ended`, `paused` | acknowledgements |
| `status` | `detail`: progress text, e.g. while a YouTube link is looked up |
| `stream_info` | `title`, `is_live`, `source` (`youtube` or `local`) for a server-read stream |
| `position` | `t`, `duration` (null when unknown or live), `seekable`, `paused`: about four times a second, and at once after a pause, resume or seek |
| `shot` | `kind`, `start`, `end` (seconds): a new wide shot began; its first `result` has `recalibrated.after == "shot"` |
| `shots` | `complete`, `sorted_until`, `shots: [{start, end, kind}]` (seconds): the stored video's camera shots, at the start and again whenever the list grows while it is being sorted. `kind` is `wide`, `close`, `short`, `unknown` or `pending` |
| `error` | `detail` |

In stream mode the server sends the picture as binary JPEG messages at the
source's frame rate (at most `COURT_REPLAY_DISPLAY_FPS`, default 30), whatever
the detector manages. Each time the detector is free it takes the newest
frame, and its `result` follows when it is ready, so the overlay can trail the
picture by one detector pass. A slow detector lowers the overlay's update
rate, never the video's. The camera motion is followed on every frame
read (at most 30 a second, about 7 ms each on CPU), not only on the frames
the detector gets, so fast pans keep the court; only a whip pan too fast to
match frame to frame drops it until the court is found again.

Court searches (`autocalibrate`) run in background threads
(`COURT_REPLAY_LIVE_CALIBRATORS`, default 2, shared by all sessions) and take
0.5–5 s of CPU. Frames keep flowing with the camera-tracked fit meanwhile. A
fit found on an earlier frame is moved to the current one with the camera
motion since, and dropped if the camera cut in between.

### result

```json
{
  "type": "result", "t": 12.4, "frame": 310, "calibrated": true,
  "H": [[...], [...], [...]],
  "rims": {"left_rim": [u, v]},
  "players": [{"id": 4, "box": [x1, y1, x2, y2], "x": -12.1, "y": 3.4,
               "team": "home", "speed_mph": 9.2, "dist_ft": 140}],
  "ball": {"box": [x1, y1, x2, y2], "x": 1.0, "y": 2.0, "holder": 4},
  "owner": 4,
  "stats": {"possession": {"home": 0.55, "away": 0.45},
            "passes": {"home": 12, "away": 9}, "turnovers": {"home": 1, "away": 2},
            "spacing": {"home": 410, "away": 380},
            "fastest": [{"id": 6, "team": "away", "speed": 14.2}],
            "on_court": {"home": 5, "away": 5}},
  "team_colours": {"home": "#E8E4E3", "away": "#D93B26"},
  "proc_ms": 41.2
}
```

- `H` maps court feet to image pixels for this frame, following the camera.
- `rims` gives the image position of each rim landmark you clicked.
- `ball` may also carry `z` and `at_rim: true` near a rim; it is `null` when
  the ball is not found.
- `spacing` is the area of each team's convex hull, in square feet.
  `fastest` lists the top three current speeds, in mph.
- `lost: true` appears when camera tracking failed: recalibrate. With
  `autocalibrate` on, players aren't placed until the court is found again.
- `calib`: `{"source": "auto" | "manual", "score"}`, present once calibrated.
- `recalibrated`: `{"source": "auto", "score", "error_px", "after": "start" | "cut" | "check" | "shot"}` ("shot": the calibration saved for a new wide shot was applied)
  on a frame where the court was found automatically.


Team labels come from shirt-colour clustering. They settle after a few seconds
and are kept stable between updates (clusters are matched to the previous
labels). Pixel coordinates are in the frame that was sent. If the frame size
changes, the calibration is rescaled.

## Stored videos

| Method | Path | |
| --- | --- | --- |
| `POST` | `/api/videos/youtube` `{"url"}` | start a download; returns a job (`kind: "youtube"`) |
| `GET` | `/api/jobs?kind=youtube&active=true` | downloads in progress or just finished; a finished job has `video_id` |
| `GET` | `/api/videos` | stored videos, newest first, with `size_bytes`, `source`, `source_url`, `calibrated` |
| `DELETE` | `/api/videos/{id}` | remove a stored video (extracted clips keep their own copy) |
| `POST` | `/api/videos/{id}/autocalibrate` `{"every_s", "start", "end"}` | find the court in sampled frames; returns a job (`kind: "autocalibrate"`, `result: {found, tried, keyframes, score}`). Uploads start one by themselves; YouTube jobs calibrate after downloading |
| `POST` | `/api/videos/{id}/autocalibrate/{frame}` | find the court in one frame; returns a keyframe, or 422 when no court is found |

`GET /api/videos` also gives `keyframes`, `auto_keyframes` and
`calibration_score`. In `calibration.json`, an automatic keyframe has
`"source": "auto"`, `score`, `homography` (court feet → image pixels, 3×3) and
`rims`, alongside the usual `points`. Hand-clicked keyframes have no `source`,
or `"source": "manual"`.
