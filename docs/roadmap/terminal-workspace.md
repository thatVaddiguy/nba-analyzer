# Terminal workspace

The web app is a set of single-purpose pages chosen by `app.js`'s hash router:
the library (`#/`), one replay (`#/clip/{id}`), calibration and the live overlay.
The replay page is a fixed layout (court, scorebug, timeline, one side panel with
tabs Box/Plays/Shot chart/Player/Teams) built inside one large closure in
`replay.js`. The terminal workspace turns the app into a Bloomberg-style,
keyboard-first, multi-panel desk: a command line with mnemonic function codes
(`CURRY <GO> SHOT`), dockable panels, saved layouts, watchlists and linked panels
that follow the same player, team or game. This is the shell that makes all the
other features feel like one product rather than separate pages.

**Branch:** feature/terminal-workspace · **Size:** XL · **Depends on:** none (panels light up as other features land; best after data-warehouse)

## User stories

1. As a power user, I type `CURRY <GO> SHOT` (Enter as `<GO>`) and a shot-chart panel opens for Stephen Curry; `GSW <GO> LINE` opens Warriors lineups.
2. As an analyst, I arrange panels (replay court, box score, PBP, shot chart, ticker) in a grid, resize and tab them, and save the layout as "Game night"; it is restored on reload.
3. As an analyst, panels in the same link group (colour-coded) follow one selection: clicking a player in the box score updates the shot chart, player card and similar-players panels in that group.
4. As a user, I keep watchlists of players, teams and games, with live values (points tonight, WP, alerts) in a list panel.
5. As a keyboard user, I never need the mouse: `Ctrl+K` command line, `Alt+arrows` move focus between panels, `F1` help for the focused function.

## Design

### Architecture (vanilla ES modules, no build step)
- `web/js/terminal/workspace.js`: layout model = tree of `{type: "row"|"col", sizes: [..], children}` and `{type: "stack", panels: [panelId...], active}`; drag handles to resize; tab drag to move panels between stacks; pure DOM + CSS grid/flex, no framework. (Golden Layout is MIT and ES-module friendly, but a ~400-line own implementation keeps the no-dependency, no-build approach.)
- `web/js/terminal/registry.js`: `registerPanel(code, {title, create(container, ctx) -> {update(ctx), dispose(), state()}})`. Each function code maps to a panel factory.
- `web/js/terminal/bus.js`: pub/sub with link groups (`red`, `blue`, `green`, `amber`, `none`); messages `{type: "select", entity: {kind: "player"|"team"|"game"|"clip"|"lineup"|"possession", id}, from}` and `{type: "seek", clip_id, frame}`.
- `web/js/terminal/command.js`: command-line parser: `<SECURITY> [<GO>] <FUNCTION> [args]` or `<FUNCTION> <GO>`; security resolution via `GET /api/resolve?q=` (players, teams, games, clips, saved lineups) with an ambiguity menu; history (↑/↓), autocomplete, `HELP <GO>`.
- `web/js/terminal/store.js`: layouts and watchlists in `localStorage` (`cr.ws.*`); synced to the server when collaboration lands (`/api/workspaces`).
- Route `#/terminal` (and `#/terminal/{layoutName}`) added to `app.js` `route()`; existing routes keep working.

### Refactor of existing views into panels
- Split `replay.js` into reusable components without changing behaviour: `replay/court-panel.js` (canvas + `render.js`), `replay/timeline.js`, `replay/scorebug.js`, `panels/box.js`, `panels/plays.js`, `panels/shots.js`, `panels/player.js`, `panels/teams.js`, all driven by a shared `ClipModel` (`model.js`) and a small playback clock object (`{t, playing, speed, loop}`) instead of the closure's `S`. `openReplay` becomes a fixed layout composed from these panels, so `#/clip/{id}` is unchanged for users.
- `live.js` side panel and ticker (live-game-feed) become panels too.

### Function codes (initial set; each feature registers its own)
| Code | Panel | Security |
| --- | --- | --- |
| `DES` | profile card (bio, season line) | player/team |
| `RPLY` | replay court + timeline | clip/game/possession |
| `BOX` | box score | clip/game |
| `PBP` | play-by-play stream | clip/game |
| `SHOT` | shot chart (xP colouring when available) | player/team/clip |
| `TICK` | live scoreboard/ticker | none |
| `GAME` | live game page | game |
| `LIVE` | video overlay | none |
| `LINE`, `PT`, `DEF`, `SQ`, `WP`, `SIM`, `SRCH`, `SQL`, `ASK`, `ALRT`, `RPT`, `PROJ` | added by the corresponding features | varies |
| `W` | watchlist | none |

### Server support
- `GET /api/resolve?q=CURRY&limit=10` → `[{kind, id, label, sub}]` from warehouse `players`, `teams`, `games`, `clips` (falls back to clip titles and track names when no warehouse).
- `GET /api/functions` → list of registered function codes with descriptions (server-side registry in `src/court_replay/terminal.py`, so help and the API share one source).
- `GET/PUT/DELETE /api/workspaces/{name}` (JSON layout) — local file store under `data_dir()/workspaces/` until collaboration adds users.
- `GET/PUT /api/watchlists/{name}` → `{items: [{kind, id}]}`; values come from existing endpoints (warehouse, `/ws/feed`).

### Visual design
- Dark, dense theme (`style.css` additions under `.terminal`): monospace numerics, amber function keys, panel headers with function code, security and link-group swatch. Respect `prefers-reduced-motion`; keep contrast ≥ 4.5:1.

## Implementation steps

1. Extract a playback clock and `ClipModel` loading helper from `replay.js`; no behaviour change (manual check plus a small Playwright smoke test, see Testing).
2. Split `replay.js` panels (box, plays, shots, player, teams), scorebug and timeline into modules; `openReplay` recomposes them.
3. `workspace.js` layout tree with resize, tabs, drag-to-dock, maximise (`Alt+Enter`), close.
4. `registry.js` and `bus.js` with link groups; wire existing panels to publish/consume `select` and `seek`.
5. `command.js` parser, autocomplete, history; `/api/resolve` and `/api/functions` on the server.
6. `#/terminal` route; default layouts ("Replay desk", "Game night", "Scouting").
7. Layout persistence (localStorage + `/api/workspaces`).
8. Watchlist panel and `/api/watchlists`.
9. Keyboard map: global (`Ctrl+K`, `Alt+arrows`, `Esc` returns to command line) and per-panel scopes; existing replay shortcuts only fire in the focused court panel (today `onKey` listens on `document`).
10. Help system: `F1` and `HELP <GO>` from `/api/functions`.
11. Docs: `docs/terminal.md` (function codes, keys, layouts).

## Testing

- Parser unit tests (run in Node without a browser, since modules are plain ES): `CURRY <GO> SHOT`, `SHOT <GO>`, `GSW LINE`, ambiguous names, unknown codes.
- Layout model tests: serialise → deserialise round-trip; resizing keeps sizes summing to 1; closing the last panel of a stack collapses it.
- Browser smoke tests with Playwright (Apache-2.0; dev-only): open `#/terminal`, run a command, check a panel appears; open `#/clip/demo...` and check the refactored replay still plays, seeks and switches tabs (guards against regressions from the refactor).
- Server tests: `/api/resolve`, `/api/functions`, workspace CRUD.
- Performance: 6 panels with one replay at 60 fps on a mid laptop; bus messages handled < 2 ms.

## Risks and open questions

- Refactoring the 1,000-line `replay.js` closure is the biggest risk; do it first, behind no feature flag, with smoke tests, and keep `#/clip/{id}` identical.
- No build step means no TypeScript and no bundler; keep modules small, use JSDoc types and lean on browser-native features (CSS grid, `<dialog>`, `ResizeObserver`).
- Keyboard conflicts between panels and the browser (e.g. `Ctrl+K` in some browsers focuses search): make bindings configurable.
- "Bloomberg" is a trademark; use the style, not the name, logo or exact colour scheme in the product.

## Done when

- [ ] `#/terminal` offers a docking multi-panel workspace with a command line and mnemonic functions.
- [ ] Existing replay views work as panels and the old `#/clip/{id}` page is unchanged for users.
- [ ] Layouts and watchlists persist; link groups sync selections.
- [ ] Parser, layout and smoke tests pass.
