# Player identification

Clips extracted from footage or recorded live have anonymous tracks: `pipeline.extract`
writes `PlayerMeta(track_id, role, "", "", "")` and `LiveSession.to_clip` does the
same, and a track ends whenever the tracker loses someone or the camera cuts
(`track_people` resets on every break). Player identification reads jersey numbers,
looks them up in a team roster, and stitches track fragments of the same person
across occlusions and cuts. Real names on tracks are the key that joins tracking to
everything else in the terminal: box scores per real player, play-by-play,
warehouse history, scouting and search all need "this track is player X".

**Branch:** feature/player-identification · **Size:** L · **Depends on:** none (works better with auto-calibration and play-by-play-sync rosters)

## User stories

1. As an analyst, after extraction the box score shows "S. Curry #30" instead of "#17", without editing every player card.
2. As an analyst, one player keeps one identity for the whole clip even after camera cuts, so distance and touches are not split over five tracks.
3. As a coach, I can load a roster (CSV or from a play-by-play feed) for both teams before extraction.
4. As a reviewer, I see the confidence of each identification and can correct it in the player card; my correction propagates to all fragments of that identity.

## Design

### Data model
- `match.json`: new optional `rosters: {"home": [{"number": "30", "name": "...", "position": "G", "person_id": "..."}], "away": [...]}` stored on `MatchMeta` (new dataclass `RosterEntry`). `PlayerMeta` gains optional `person_id: str = ""` and `id_confidence: float | None = None`. Older clips load unchanged (defaults), so `FORMAT_VERSION` stays 1 with a tolerant loader.
- New optional clip file `identities.parquet`: `track_id, identity_id, team, number, person_id, confidence, source` where `source ∈ {"ocr", "reid", "manual", "roster"}`. The frames table is rewritten so that `track_id` is the stitched identity, and the original fragment id is kept in a new optional frames column `fragment_id` (validated as int when present; `FRAME_COLUMNS` stays the required set).
- New optional `jersey.parquet` (debug/audit): `frame, fragment_id, number, prob`.

### New modules
- `src/court_replay/extract/jersey.py`: `crop_back_and_front(image, box)` (upper-torso crop, same geometry as `teams.torso_colour`), `NumberReader` protocol with `read(crops) -> list[(text, prob)]`; implementations `PaddleNumberReader` / `ParseqNumberReader` (optional extra `ident`), and `FakeNumberReader` for tests. Results are filtered to 0–99 strings and aggregated per fragment with a log-probability vote.
- `src/court_replay/extract/reid.py`: appearance embeddings per fragment (`ReidModel` protocol; an OSNet-style model via `torchreid`, plus a colour-histogram fallback using the CIELAB stats `torso_colour` already computes). Stitching solves an assignment between fragments that end and fragments that start: cost = appearance distance + court-space motion gap (from `tracker._Track` prediction) + team mismatch + number conflict; at most 5 per team on court at once.
- `src/court_replay/extract/identify.py`: `identify(clip_dir, rosters, reader, reid) -> identities` combining number votes, roster lookup (number + team → name/person_id) and stitching; also used by live.
- `src/court_replay/rosters.py`: load roster CSV (`team,number,name,position,person_id`) and, once play-by-play-sync lands, rosters from the feed.

### Pipeline and live
- `pipeline.extract`: in pass 1, store crops (or embeddings and OCR results directly, to avoid keeping images) for every `colour_rows` sample; after `clean_tracks`, run `identify` and relabel; `ExtractOptions` gains `rosters_path`, `identify: bool`.
- `LiveSession`: run OCR on a rotating subset of players every N frames (`ident_every=5`), keep per-track votes, expose `name`/`number` in `result.players[]` and persist into `to_clip`.

### API
- `PUT /api/clips/{id}/rosters` body `{"home": [...], "away": [...]}`; `POST /api/clips/{id}/identify` → job, re-runs identification on a clip with `boxes.parquet` and source video.
- `PATCH /api/clips/{id}` already edits players; add `{"players": [{"track_id": 5, "merge_into": 3}]}` to merge identities and `{"track_id": 5, "split_at_frame": 812}` to split.
- `/ws/live`: client `{"type": "rosters", "home": [...], "away": [...]}`; `result.players[]` gains `number`, `name`, `id_conf`.

### UI
- `replay.js` `playerPanel`: identity confidence badge, **Merge with…** and **Split here** actions; `boxPanel` shows a warning dot on low-confidence rows.
- Footage dialog in `app.js` and the extract form in `calibrate.js`: roster upload. `live.js`: names on labels when known.

### Libraries (licences)
- PaddleOCR (Apache-2.0) or PARSeq (Apache-2.0, code; check weight provenance); EasyOCR (Apache-2.0) as a simpler fallback. `torchreid` (MIT); OSNet weights pretrained on Market-1501/MSMT17: these datasets have research-only terms, and DukeMTMC was withdrawn: flag. Jersey-number datasets such as SoccerNet jersey (research terms, NDA) are not usable commercially: flag.

## Implementation steps

1. Extend `PlayerMeta`/`MatchMeta` in `tracking.py` with `person_id`, `id_confidence`, `rosters`; tolerant `from_json`; tests in `test_tracking.py` for old and new `match.json`.
2. Add optional `fragment_id` frames column handling in `_validate_frames`.
3. `rosters.py`: CSV loader + validation (unique numbers per team).
4. `jersey.py`: crop geometry, digit-string filtering, per-fragment vote; `FakeNumberReader`.
5. Render numbers in `tests/broadcast.py` (`cv2.putText` on the shirt using numbers from `synthetic.py` `numbers`), with random occlusion and blur.
6. `reid.py`: colour-histogram embedding first; stitching assignment with `scipy.optimize.linear_sum_assignment`; on-court cap of 5 per team.
7. `identify.py`: combine votes, roster lookup, stitching, confidence; write `identities.parquet` and rewrite frames with stitched ids.
8. Hook into `pipeline.extract` (crops sampled with the existing `torso_colour` cadence) and add `ExtractOptions.rosters_path`/`identify`.
9. Real OCR backend behind the `ident` extra (`pyproject.toml`), loaded lazily like `RFDetrDetector._load`.
10. Live: per-track vote state in `LiveSession`, roster WS message, names in results and `to_clip`.
11. Server endpoints (`rosters`, `identify`, merge/split in `patch_clip`), cache invalidation in `_cache`.
12. UI changes in `replay.js`, `calibrate.js`, `live.js`; README section.

## Testing

- Synthetic broadcast with drawn numbers and `FakeNumberReader` that returns the truth with configurable noise (20 % wrong digits, 40 % unreadable): track-level number accuracy **≥ 95 %**, and no two on-court tracks of one team share an identity.
- Stitching: render with a cut (`cut_at`) and forced occlusions; after identification the number of distinct identities per true player is **1 for ≥ 90 % of players**, and ID switches (MOTA-style count) fall by ≥ 70 % versus raw fragments.
- Merge/split API round-trips and box score recomputation (`analyse`) give per-player totals equal to the sum of fragments.
- Real OCR backend: a small, licensed, hand-labelled crop set (not in CI) with target top-1 accuracy ≥ 85 % on readable crops.

## Risks and open questions

- Numbers are visible only in a minority of broadcast frames (players face sideways, motion blur, low resolution at 960 px live). Expect identification to be slow to converge live; show "unknown" honestly.
- Duplicate numbers are not possible within a team, but alternate/retro uniforms and two-way players change numbers between games; rosters must be per game.
- Re-ID across cuts between very different camera angles is weak with appearance alone; teammates in identical kits look alike, so numbers dominate.
- Face recognition is deliberately out of scope: it is biometric data with legal restrictions (e.g. GDPR special category, Illinois BIPA). Jersey numbers plus rosters avoid it.
- Model weights trained on research-only datasets (Market-1501, SoccerNet) may not be usable commercially; check every checkpoint.
- Roster sources (official feeds) have their own terms; see play-by-play-sync.

## Done when

- [ ] Extracted synthetic clips carry correct names and numbers from a roster with ≥ 95 % track accuracy.
- [ ] Fragments across a cut are stitched to one identity in tests.
- [ ] Users can upload rosters and merge/split identities in the viewer.
- [ ] Live overlay shows names once identified; saved live clips keep them.
