# Clip format

A clip is a folder:

| File | Contents |
| --- | --- |
| `match.json` | metadata: fps, teams, players, source, title |
| `frames.parquet` | one row per tracked object per frame |
| `clock.parquet` | optional: period, game clock, shot clock, cuts |
| `boxes.parquet` | optional: detection boxes (clips extracted from footage) |
| `video.*` | optional: source footage, for the synced video pane |

## Coordinates

Feet, with the origin at the centre of the court. `+x` points to the right
basket (rims at `x = ±41.75`), `+y` toward the near (bottom) sideline, and `z`
is up (the rim is at `z = 10`). The court spans `x ∈ [-47, 47]` and
`y ∈ [-25, 25]`.

## frames.parquet

| Column | Type | Meaning |
| --- | --- | --- |
| `frame` | int | frame index from 0 |
| `t` | float | seconds, `frame / fps` |
| `track_id` | int | `0` is the ball |
| `role` | str | `home`, `away`, `referee`, `ball` or `unknown` |
| `x`, `y`, `z` | float | position in feet (`z` may be NaN for people) |
| `observed` | bool | `false` when filled in (interpolated or carried) |
| `confidence` | float | 0–1 |

## clock.parquet

`frame, period, game_clock, shot_clock, cut`. A row with `cut = true` starts a
new segment (a camera cut or a gap in the data). Speeds and distances are not
counted across cuts.

## match.json

```json
{
  "format_version": 1,
  "fps": 25,
  "n_frames": 3000,
  "title": "AWY @ HOM",
  "source": "sportvu",
  "home": {"name": "Home Hawks", "colour": "#1d6fd8", "abbreviation": "HOM"},
  "away": {"name": "Away Comets", "colour": "#d8452b", "abbreviation": "AWY"},
  "home_attacks": "right",
  "players": [{"track_id": 1, "team": "home", "name": "", "number": "7", "position": "G"}],
  "source_video": "video.mp4",
  "video_start_s": 12.0
}
```

## CSV import

Required columns: `frame` (or `t`), `track_id`, `role`, `x`, `y`. Optional:
`z`, `observed`, `confidence`, `name`, `number`. Choose `--units ft|m` and
`--origin center|corner`. With `corner`, `(0, 0)` is the far-left corner and
`y` increases toward the near sideline.
