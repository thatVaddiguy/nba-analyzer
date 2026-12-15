# Collaboration

Court-replay is single-user: the README says the server "has no authentication"
and is meant for your own machine or LAN; drawings made with the draw tool
(`D` in `replay.js`, `S.drawings`) vanish on reload; there are no comments or
shared playlists. A staff of coaches and analysts needs accounts, roles,
shared annotations and telestration on clips, playlists and comments. This
feature adds them, and with them the security baseline the rest of the
terminal (alerts with webhooks, public API keys, NLQ costs, live stream URLs)
needs before the server can be exposed beyond localhost.

**Branch:** feature/collaboration · **Size:** XL · **Depends on:** none (integrates with clip-search playlists and terminal-workspace layouts when present)

## User stories

1. As an admin, I create accounts for my staff with roles: admin, coach, analyst, viewer.
2. As a coach, I draw on the court or the video at a moment of a clip (arrows, circles, freehand), add a note, and my analysts see it at the same frame.
3. As an analyst, I comment on a possession, mention a colleague, and they get a notification.
4. As a coach, I share a playlist with my players (viewer role) who can watch but not edit or see private notes.
5. As an admin, I know that without logging in nobody can upload video, start extraction or open stream URLs.

## Design

### Auth (`src/court_replay/auth/`)
- App database: SQLite (public domain) at `data_dir()/app.db` via the standard library `sqlite3` (WAL mode), with migrations like the warehouse. Tables: `users(id, email, name, password_hash, role, created_at, disabled)`, `sessions(id_hash, user_id, created_at, expires_at, ip, ua)`, `teams_orgs(id, name)` (single org in v1), `audit_log(ts, user_id, action, target, detail)`.
- Passwords hashed with Argon2id (`argon2-cffi`, MIT). Sessions: random 256-bit token in an `HttpOnly; Secure; SameSite=Lax` cookie, stored hashed; CSRF protection with a double-submit token header for state-changing requests. Optional OIDC login (Authlib, BSD-3) for organisations with an identity provider.
- Mode switch `COURT_REPLAY_AUTH=off|on` (default `off` for localhost to keep today's quick start; `on` required when binding to a non-loopback address — `cli.py` `serve` warns/refuses otherwise).
- FastAPI dependency `current_user(required_role)` applied to every route in `server.py`; the WebSocket `/ws/live` checks the session cookie at accept. Role matrix: viewer (read clips shared with them, playlists, annotations), analyst (+ import, extract, annotate, comment, search, NLQ), coach (+ share, manage playlists), admin (+ users, webhooks, stream URLs, settings).

### Annotations and telestration
- `annotations(id, clip_id, frame_start, frame_end, author_id, visibility: private|team|shared, kind: court|video, shapes_json, note, created_at, updated_at)`.
- `shapes_json`: a list of shapes in **court feet** for court annotations (`{"type": "arrow"|"line"|"circle"|"freehand"|"text"|"player_ring", "points": [[x,y],...], "colour", "width", "track_id?"}`), so they render in 2D and 3D via `court.js` `View.project`; video annotations in normalised image coordinates of the source video (0–1) for the video pane. `player_ring` follows a track over the frame range.
- The existing draw tool (`setTool('draw')`, `drawDrawings` in `render.js`) becomes the editor; shapes get saved instead of discarded.

### Comments, playlists, sharing
- `comments(id, target_kind: clip|annotation|possession|playlist, target_id, frame?, author_id, body_md, mentions_json, created_at, edited_at, resolved)`; Markdown rendered safely (escape HTML; a small allow-list renderer in `util.js`).
- Playlists from clip-search gain `owner_id`, `visibility`, `shares(playlist_id, user_id|role, permission)`.
- Notifications: `notifications(id, user_id, kind, payload_json, read_at)`; delivered over a WebSocket `/ws/notify` and listed in a bell menu.
- Real-time co-viewing (optional v2): `/ws/clips/{id}/presence` broadcasting cursors, current frame and new annotations to others on the same clip.

### API
- `POST /api/auth/login`, `POST /api/auth/logout`, `GET /api/auth/me`, `POST /api/users` (admin), `PATCH /api/users/{id}`, `POST /api/auth/password`.
- `GET/POST /api/clips/{id}/annotations`, `PATCH/DELETE /api/annotations/{id}`.
- `GET/POST /api/comments?target_kind=&target_id=`, `PATCH/DELETE /api/comments/{id}`.
- `POST /api/playlists/{id}/share`, `GET /api/notifications`, `POST /api/notifications/read`.
- Existing endpoints unchanged in shape; they gain auth and, for clips, an `owner_id`/visibility check (clips get `owner` and `visibility` in a sidecar `access.json`, not in `match.json`, to keep the clip format pure).

### UI
- Login page (`web/js/login.js`) and user menu in the top bar; `util.js` `api()` handles 401 by redirecting to login.
- `replay.js`: annotations list in a new **Notes** tab; timeline markers for annotations and comments; draw tool with colour/width and "Save as annotation"; comment threads on possessions.
- Admin page `#/admin` for users and roles.

## Implementation steps

1. `app.db` with migrations; users, sessions, audit log.
2. Password hashing, login/logout/me endpoints, session cookies, CSRF.
3. `current_user` dependency applied across `server.py`, including `/ws/live` and the stream-URL message (admin only when auth is on); `serve` refuses non-loopback binds without auth unless `--insecure`.
4. Clip access sidecar and checks in `_clip_dir`; list endpoints filter by visibility.
5. Annotation model and endpoints; `render.js` draws saved shapes; `replay.js` draw tool saves them.
6. Comments with mentions; notifications and `/ws/notify`.
7. Playlist ownership and sharing (with clip-search tables).
8. UI: login, user menu, Notes tab, timeline markers, admin page.
9. Optional OIDC; optional presence WebSocket.
10. Security review: headers (CSP compatible with the no-build app, `X-Frame-Options`), rate-limited login, account lockout.
11. Docs: `docs/security.md` and README update of the "Notes" section.

## Testing

- Auth tests with `TestClient`: every route returns 401 without a session when auth is on (a test enumerates `app.routes`), and role matrix allow/deny per route.
- CSRF: state-changing requests without the token fail.
- Annotations round-trip in court feet; a shape drawn in 2D renders at the same court position in 3D (projection test in Node for `court.js`).
- Visibility: viewer cannot read private annotations or unshared clips; comments with HTML are escaped.
- Existing test suite runs with auth off unchanged.

## Risks and open questions

- Adding auth to every route is easy to get subtly wrong; the route-enumeration test is essential, including WebSockets and static files that may embed data.
- Annotations and comments about players can be sensitive (performance, health remarks); access logging and retention settings are needed; GDPR-style export/delete per user.
- Sharing footage with players or the public may breach broadcast rights; sharing stays within the organisation by default.
- SQLite is fine for a team; a hosted multi-tenant service would need Postgres and tenancy boundaries (out of scope).

## Done when

- [ ] Accounts, roles and sessions protect every route when auth is on; the server refuses insecure public binds.
- [ ] Annotations/telestration persist in court and video coordinates and render for others.
- [ ] Comments with mentions and notifications; playlists can be shared by role.
- [ ] Route-enumeration security tests pass.
