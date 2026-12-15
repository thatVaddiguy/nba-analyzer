# Similarity search

Analysts constantly ask "show me more like this": possessions that look like
this after-timeout set, players who move like this wing. Court-replay has the
raw material (court-space trajectories in `frames.parquet`, events, possessions)
but no way to compare across clips. This feature builds vector embeddings for
possessions and players, indexes them, and answers "find plays like this one"
and "players like this one" in milliseconds, with an explanation of why two
items are similar. In the terminal it is the relative-value screen: pick an
instrument, see its nearest neighbours, and pivot to their clips.

**Branch:** feature/similarity-search · **Size:** L · **Depends on:** data-warehouse, play-type-classifier

## User stories

1. As an analyst, I right-click a possession in the Plays/Possessions tab and choose **Find similar**; I get a ranked list of possessions from other clips with similarity scores, and can play them back to back.
2. As a scout, I open a player and see the ten most similar players by role and movement profile, with the features that make them similar.
3. As an analyst, I can sketch a play (drag five dots and a ball path on the court) and search for possessions that match the sketch.
4. As a model owner, I can rebuild indices after new clips are ingested, incrementally.

## Design

### Possession representation (`src/court_replay/similarity/possession.py`)
- Normalise to the **attack frame** (offence attacks +x, as `synthetic.py` SPOTS use): mirror x (and y for left/right symmetry as an option), time-resample each possession's half-court phase to 64 steps.
- **Role alignment**: players are unordered; assign the five offensive players to canonical role slots (ball handler at start, then by average position: corners, wings, dunker, top) with the Hungarian algorithm against role templates, a known technique from the sports-tracking literature. Defenders are ordered by inferred matchup (defensive-analytics) or by nearest-offensive role.
- Hand-crafted vector (v1): role-ordered positions sampled at 8 time points (5×2×8 offense + ball), event sequence bag (pass/screen/drive/shot counts, play-type one-hot), shot location, spacing summary, tempo. Standardised; ~150 dims.
- Learned vector (v2, optional): a small trajectory encoder (1D-CNN or transformer over role-ordered tracks) trained contrastively with augmentations (time warp, mirroring, jitter, dropped frames) in PyTorch (BSD-3). Trained on users' ingested possessions plus synthetic plays.
- Re-ranking: top-k candidates from the vector index re-scored with dynamic time warping on role-aligned trajectories (numpy DTW implementation) for precise ordering and an explanation ("same ball path, roller dives 0.6 s later").

### Player representation (`similarity/player.py`)
- Per season (or per clip set): tracking profile (avg/top speed, distance per minute, sprint share from `analyse()` box), location heat map (2 ft grid from `ClipModel.heat` logic ported to Python, PCA-compressed to 16 dims), touch time, passes per touch, shot zone distribution and xP (shot-quality), play-type usage (play-type-classifier), defensive metrics (defensive-analytics when present), official per-36 box stats when synced.
- Standardised feature blocks with user-adjustable block weights ("movement", "shooting", "playmaking", "defence"); cosine similarity.

### Index (`similarity/index.py`)
- `hnswlib` (Apache-2.0) HNSW index per entity type and embedding version, stored at `data_dir()/indices/<kind>/<version>/`; an exact NumPy brute-force fallback below 50k vectors (no dependency). FAISS (MIT) is an alternative for very large corpora.
- Embeddings persisted in the warehouse table `embeddings(kind, key, version, vector BLOB/FLOAT[])` so the index can be rebuilt; incremental add on `ingest_clip`.

### API
- `POST /api/similar/possessions` body `{"clip_id": "...", "poss_idx": 12, "k": 20, "filters": {"team": ..., "season": ..., "play_type": ...}}` → `[{clip_id, poss_idx, score, start_frame, end_frame, explanation}]`.
- `POST /api/similar/sketch` body `{"tracks": {"ball": [[x,y,t]...], "o1": [...], ...}, "k": 20}`.
- `GET /api/similar/players/{person_id}?season=&k=10&weights=movement:1,shooting:2` → neighbours with per-block contributions.
- `POST /api/similar/rebuild` (job).

### UI
- `replay.js`: **Find similar** in possession rows and on the timeline context menu; results open a playlist panel (shared with clip-search) that plays each match in the viewer (loads clip, seeks to `start_frame`, sets `S.loop`).
- `playerPanel`: **Similar players** list with block-contribution bars.
- Sketch mode: a new tool in the court toolbar (`setTool('sketch')`) reusing the draw tool's pointer handling in `replay.js`, producing role tracks.

## Implementation steps

1. Attack-frame normalisation and half-court resampling utilities (shared with play-type-classifier's segmentation).
2. Role alignment with templates + `linear_sum_assignment`; tests on permuted synthetic possessions.
3. Hand-crafted possession vectors; warehouse `embeddings` table and ingest hook.
4. Brute-force search + DTW re-ranking with explanations.
5. `hnswlib` index build/load/incremental add, behind an optional extra `similarity`.
6. Player feature blocks and similarity with weights.
7. API endpoints and rebuild job.
8. UI: Find similar, playlist panel, similar players, sketch tool.
9. Optional contrastive encoder training script and v2 embeddings, evaluated against v1.
10. Docs: `docs/similarity.md`.

## Testing

- Synthetic with play-type-classifier's scripted plays (`plays=True`): for each possession, precision@10 of same-play-type neighbours **≥ 0.8** (v1) and the mirrored copy of a possession is its top-1 neighbour (mirroring invariance).
- Role-alignment invariance: permuting track ids does not change the vector.
- Noise robustness: 0.5 ft jitter and 10 % dropped frames keep precision@10 within 0.05.
- Player similarity: synthetic players generated from a few archetypes (by spots and behaviours) cluster by archetype (nearest neighbour same archetype ≥ 90 %).
- Index parity: HNSW top-10 recall vs brute force ≥ 0.95.

## Risks and open questions

- Similarity is only as good as role alignment and tracking coverage; footage possessions with missing players need masking (ignore unobserved slots in distances).
- "Similar" is subjective; expose block weights and explanations rather than a single opaque score.
- Learned encoders need lots of possessions; small users may only ever use v1.
- hnswlib maintenance has slowed at times; keep the brute-force fallback and the index behind an interface.

## Done when

- [ ] Possession and player similarity work across all ingested clips with explanations.
- [ ] Results play back as playlists in the viewer; sketch search works.
- [ ] Synthetic precision and invariance tests pass.
- [ ] Indices update incrementally on ingest.
