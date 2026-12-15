# Scouting reports

Everything in court-replay is interactive today; the only exports are a court
PNG, a WebM of the view and a tracking CSV (`replay.js` top bar, `/api/clips/{id}/export.csv`).
Coaching staffs still live on printed and PDF scouting packets. This feature
generates scouting reports (opponent team, player) and game reports (post-game
recap) as HTML and PDF with charts, tendencies, key numbers and an LLM-written
summary that cites the numbers it uses. In the terminal it is `RPT <GO>`: the
bridge from analysis to the people who act on it.

**Branch:** feature/scouting-reports · **Size:** M · **Depends on:** data-warehouse, shot-quality-model, play-type-classifier, natural-language-query (LLM provider; optional)

## User stories

1. As an assistant coach, I generate a two-page opponent report: four factors, play-type frequency/PPP, top lineups, shot chart with xP, and player one-liners.
2. As an analyst, I generate a player report: shot profile by zone vs expectation, play types as handler/roller/spot-up, defensive matchups, tracking (speed, distance) trends, recent games.
3. As a staff member, I get a post-game report automatically after a game finishes in the live feed.
4. As a reviewer, the LLM summary only states numbers present in the report's data, each traceable; I can edit the summary before exporting.

## Design

### Report model (`src/court_replay/reports/`)
- `spec.py`: `ReportSpec(kind: "team"|"player"|"game", subject_id, season, date_range, opponent?, sections: [str], include_llm_summary: bool)`.
- `sections.py`: each section is a function `build(spec, wh) -> SectionData` returning tables and chart specs from warehouse queries (no free-form SQL): `overview`, `four_factors`, `shot_profile` (zones, xP vs actual), `play_types`, `lineups` (lineup-analytics), `defense` (defensive-analytics), `tracking` (speed/distance/spacing), `key_players`, `recent_games`, `clips` (top possessions with links, from clip-search).
- `charts.py`: render charts to SVG server-side with matplotlib (matplotlib licence, BSD-style) using the same court geometry constants as `tracking.py` (`RIM_X`, `THREE_RADIUS`, …) for half-court shot charts; colours from team metadata.
- `render.py`: Jinja2 (BSD-3) templates in `src/court_replay/reports/templates/` → standalone HTML (inline SVG and CSS); PDF via WeasyPrint (BSD-3; needs system Pango libraries, so optional and only in the full image) with a print stylesheet; Chromium headless printing as an alternative if WeasyPrint is unavailable (flag the extra dependency).
- `summary.py`: builds a compact JSON "fact sheet" from the section data (each fact with an id) and asks the LLM provider from natural-language-query (`LLMProvider`, default model `claude-opus-5-5`) for a 150–250-word summary in which every number references a fact id; the server checks each number against the fact sheet and rejects or flags unsupported numbers. No tools are needed (single call). When NLQ is not configured, a templated summary is used.
- Storage: `data_dir()/reports/<report_id>/{spec.json, data.json, report.html, report.pdf}`; warehouse table `reports(report_id, kind, subject_id, created_at, spec_json, status)`.

### API
- `POST /api/reports` body `ReportSpec` → job id; `GET /api/reports/{id}` (status, links); `GET /api/reports/{id}/report.html|report.pdf`; `PATCH /api/reports/{id}` body `{"summary": "..."}` (edited summary, re-renders); `GET /api/reports?subject=`.
- Scheduled: `POST /api/reports/schedules` body `{"spec": ..., "trigger": "game_final", "team_id": ...}`; the live feed hub fires `game_final` events.
- CLI: `court-replay report team GSW --season 2015-16 -o gsw.pdf`.

### UI
- `web/js/reports.js` panel (terminal code `RPT`): form (kind, subject via `/api/resolve`, season/date range, sections checkboxes, LLM summary toggle), preview in an `<iframe>` of the HTML, summary editor, download PDF.
- "Report" buttons on player and team panels (`playerPanel`, `teamsPanel` in `replay.js` and terminal panels).

## Implementation steps

1. `ReportSpec` and the section registry; `overview` and `shot_profile` first, from warehouse queries.
2. matplotlib SVG charts: half-court shot chart (hexbin and made/missed), bar charts, lineup table styling.
3. Jinja2 templates and print CSS; standalone HTML export.
4. PDF rendering with WeasyPrint as an optional extra `reports`, Dockerfile `full` target installs the system libraries.
5. Remaining sections (play types, lineups, defence, tracking, recent games, clips) as their features land; sections whose data is missing are skipped with a note.
6. Fact sheet + LLM summary with number validation; templated fallback.
7. Jobs, storage, API endpoints, CLI.
8. Schedules on `game_final` from live-game-feed.
9. UI panel and buttons.
10. Docs: `docs/reports.md`.

## Testing

- Golden tests: build a report from a synthetic warehouse (fixed seeds) and compare `data.json` to a stored golden file; HTML renders and contains every section heading.
- PDF smoke test when WeasyPrint is installed (skip otherwise); page count ≤ configured maximum.
- Summary validator: with `FakeProvider` returning a summary containing an unsupported number, the report is flagged; with only supported numbers, it passes.
- Numbers in tables equal warehouse aggregates (shared queries with the API endpoints).
- Missing-data behaviour: on a warehouse without play types or defence tables, the report still renders, skipped sections say why, and no section raises.
- Shot chart geometry: a shot at `(RIM_X - 23.75, 0)` is drawn exactly on the arc in the SVG (pixel check against the same constants used by `stats.is_three`).
- Schedule test with the replay provider: a `game_final` event creates exactly one report job per schedule.
- Escaping: player names and edited summaries containing HTML are escaped in the template (Jinja2 autoescape on).

## Risks and open questions

- WeasyPrint needs native libraries (Pango, HarfBuzz); this grows the Docker image; keep it optional and offer HTML-only.
- LLM summaries can still mislead through emphasis even with correct numbers; keep them editable and clearly labelled as generated.
- Reports may contain licensed league data and footage stills; distribution outside the team may breach data terms.
- Scouting reports about identifiable players are personal data in some jurisdictions; keep sharing within roles (collaboration).

## Done when

- [ ] Team, player and game reports export to HTML and (optionally) PDF with charts.
- [ ] LLM summaries cite facts and are validated; templated fallback works offline.
- [ ] Reports can be scheduled after games finish.
- [ ] Golden and validator tests pass.
