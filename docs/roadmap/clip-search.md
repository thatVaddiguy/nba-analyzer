# Clip search

Video is where conclusions get checked, and today finding a moment means opening
a clip and scrubbing its timeline or Plays list. Clip search indexes every event
and possession in every clip (through the warehouse) and turns a query such as
"corner threes off a pick-and-roll in Q4" into a playlist of synced video and
replay segments. Clips extracted from footage already play their source video
next to the replay (`buildVideoPane` in `replay.js`), so each hit can show both.
In the terminal this is the news/search function: type a query, get a list,
step through it with the keyboard.

**Branch:** feature/clip-search · **Size:** M · **Depends on:** data-warehouse, play-type-classifier (optional: similarity-search, natural-language-query, play-by-play-sync)

## User stories

1. As a coach, I type "Curry corner 3 after PnR Q4" and get a playlist of every matching shot across my clips, each starting 4 s before the shot.
2. As an analyst, I refine with facets (team, player, play type, result, quarter, shot clock, contest distance, xP) and the count updates instantly.
3. As a video coordinator, I save the playlist, reorder it, add notes, and export it (JSON, CSV of timestamps, or a concatenated MP4 where footage exists).
4. As a viewer, I step through results with `J`/`K` and each plays in the replay viewer with the video pane synced.

## Design

### Query model (`src/court_replay/search/query.py`)
- Structured `SearchQuery`: `entity` (`shot|pass|turnover|rebound|possession|screen|switch|...`), filters (`team`, `player` person_id or name, `play_type`, `result`, `three`, `zone` (`corner3|above_break3|mid|paint|rim`), `period`, `game_clock` range, `shot_clock` range, `contest_ft` range, `xp` range, `date`/`season`, `clip_source`, `has_video`), `context` (`after: "pnr"` within N s, `lineup` contains players), `sort`, `pre_s`/`post_s` padding.
- Compiled to SQL over warehouse tables (`events`, `possessions`, `actions`, `shot_xp`, `clips`, `pbp`) via the `warehouse/query.py` allow-listed builder.
- **Text parser** (`search/parse.py`): a deterministic grammar for common phrases (player names from `players`/`clip_tracks`, team abbreviations, "Q4"/"4th", "corner 3", "PnR"/"pick and roll", "made/missed", "last 2 minutes", "contested", "transition"), returning a `SearchQuery` plus unparsed tokens. When natural-language-query is enabled, unparsed queries can fall back to the LLM provider, which must return a `SearchQuery` JSON (validated), never raw SQL.

### Playlists
- Warehouse tables: `playlists(playlist_id, title, owner?, created_at, query_json)`, `playlist_items(playlist_id, pos, clip_id, start_frame, end_frame, label, note)`.
- Items reference clips by id and frame window; the video offset is derived from `match.json` (`video_start_s`, fps, `stride.txt` written by `pipeline.extract` when stride ≠ 1).
- Export: JSON; CSV (`clip_id, video_file, start_s, end_s, label`); optional MP4 concatenation with `ffmpeg` (subprocess; ffmpeg licence is LGPL/GPL depending on build; we only invoke the binary) in a background job.

### API
- `POST /api/search` body `{"q": "text", "query": {...structured...}, "limit": 200}` → `{query (normalised), unparsed, total, facets: {player: [...], play_type: [...], period: [...]}, items: [{clip_id, start_frame, end_frame, label, event, has_video, thumb}]}`.
- `GET /api/search/suggest?prefix=` → player/team/play-type completions.
- `POST /api/playlists`, `GET /api/playlists`, `GET/PATCH/DELETE /api/playlists/{id}`, `POST /api/playlists/{id}/export` body `{"format": "json|csv|mp4"}` (job for mp4).
- `GET /api/clips/{id}/thumb/{frame}.jpg`: a court snapshot rendered server-side is heavy; instead use the video frame (`extract.video.read_frame_jpeg`) when footage exists, else the client draws a mini court (as `miniCourt` in `app.js`).

### UI
- Search bar in the top bar of every page (`app.js` header) with suggestions; `/` focuses it.
- New `#/search?q=` page (`web/js/search.js`): facet sidebar, result list with mini court/video thumbs, **Play all**.
- Playlist mode in `replay.js`: `openReplay(root, clipId, {playlist, index})` keeps a playlist bar under the timeline; `J`/`K` next/previous (currently unbound in `onKey`), auto-advance at `end_frame`, `S.loop` set to the item window; the video pane seeks accordingly.
- Shared playlist panel reused by similarity-search results.

## Implementation steps

1. `SearchQuery` dataclass + JSON schema; SQL compilation through the warehouse query layer; zone definitions shared with shot-quality features.
2. Text parser with a test table of phrases → queries; name lookup from the warehouse.
3. `/api/search` with facets (GROUP BY counts on the filtered set) and `/api/search/suggest`.
4. Playlist tables, CRUD endpoints, JSON/CSV export.
5. `search.js` page and global search bar.
6. Playlist mode in `replay.js` (`J`/`K`, auto-advance, loop window, video sync), cross-clip navigation through `location.hash` (`#/clip/{id}?pl={playlist}&i={n}`; extend `app.js` `route()` to parse query params).
7. MP4 export job via ffmpeg when available (`capabilities` reports `ffmpeg`).
8. Optional LLM fallback parser hook (only if natural-language-query is installed), with schema validation.
9. Docs: `docs/search.md` with the query grammar.

## Testing

- Parser table tests: ≥ 50 phrasings map to expected `SearchQuery` (exact match).
- On ingested synthetic clips (seeds 0–9, with `plays=True`): query results equal a brute-force filter over `analyse()` events (set equality) for 20 randomly generated structured queries.
- Facet counts sum to `total`.
- Playlist navigation: an end-to-end test drives `/api/search`, creates a playlist, exports CSV, and checks timestamps map to correct video seconds given `video_start_s` and stride.
- Latency: search over 1M events **< 300 ms** p95.
- Stride handling: for a clip extracted with `stride = 2`, a playlist item at frame 100 maps to video second `video_start_s + 200 / video_fps`.
- LLM fallback (when enabled, with `FakeProvider`): an invalid `SearchQuery` JSON from the model is rejected and the user sees the deterministic parse instead.
- Deleting a clip removes its playlist items or marks them missing; playlists never point at a nonexistent frame window silently.

## Risks and open questions

- Search quality depends on upstream labels (play types, zones, identification). Show the reason for each match and let users correct labels upstream.
- Exported MP4s contain broadcast footage; users need rights to cut and share it. Exports stay local; sharing goes through collaboration with its permissions.
- Footage clips without game clock cannot be filtered by quarter or game clock until synced with PBP; mark those filters as partial.
- ffmpeg availability varies; the lite image does not include it today (only OpenCV); add it to the full image or make MP4 export optional.

## Done when

- [ ] Text and structured search return correct, faceted results across all clips.
- [ ] Playlists can be saved, reordered, exported, and played back with synced video.
- [ ] Parser and brute-force equivalence tests pass.
- [ ] Global search bar and `J`/`K` navigation work.
