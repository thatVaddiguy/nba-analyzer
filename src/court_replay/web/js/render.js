// Draws one frame of the replay onto a 2D canvas context.

import { COURT, THEMES, drawCourt, drawHoops, pathWorld } from './court.js';
import { convexHull, mph, pointSegmentDistance, polygonArea } from './model.js';
import { hexToRgb, lighten, rgba, textOn } from './util.js';

const OPEN = '#2ecc71';
const TIGHT = '#f1c40f';
const COVERED = '#e74c3c';

export function teamColour(model, team) {
  return team === 'home' ? model.info.home.colour : team === 'away' ? model.info.away.colour : '#9aa4b1';
}

/** Gather the interpolated state of every track at fractional frame ft. */
export function snapshot(model, ft) {
  const f = Math.min(model.F - 1, Math.max(0, Math.floor(ft)));
  const items = [];
  for (let k = 0; k < model.T; k++) {
    const p = model.at(ft, k);
    if (p) items.push({ k, ...p, role: model.role(k) });
  }
  const owner = model.ownerIndex(f);
  const poss = model.possession[f] === 1 ? 'home' : model.possession[f] === 2 ? 'away' : null;
  return { f, ft, items, owner, poss, ball: items.find((i) => i.k === model.ball) || null };
}

export function render(ctx, view, model, S, snap) {
  const theme = THEMES[S.theme] || THEMES.hardwood;
  view.setup();
  ctx.save();
  ctx.clearRect(0, 0, view.w, view.h);
  ctx.fillStyle = theme.apron;
  ctx.fillRect(0, 0, view.w, view.h);
  drawCourt(ctx, view, theme);

  const L = S.layers;
  if (L.heat !== 'off') drawHeat(ctx, view, model, S);
  if (L.control) drawControl(ctx, view, model, snap);
  if (L.hull) drawHulls(ctx, view, model, snap);
  if (L.trails) drawTrails(ctx, view, model, S, snap);
  drawDrawings(ctx, view, S);
  if (view.mode === '3d') drawHoops(ctx, view, theme, false);
  else drawHoops(ctx, view, theme);
  if (L.guards) drawGuards(ctx, view, model, snap);
  if (L.lanes) drawLanes(ctx, view, model, snap);
  if (L.shots) drawShotFx(ctx, view, model, snap, theme);
  drawBallTrail(ctx, view, model, snap);
  drawBodies(ctx, view, model, S, snap, theme);
  if (view.mode === '3d') drawHoops(ctx, view, theme, true);
  drawMeasure(ctx, view, S);
  ctx.restore();
}

// ---------------------------------------------------------------- layers
function drawHeat(ctx, view, model, S) {
  const key = `${S.layers.heat}|${S.selected}|${S.loop ? S.loop.join('-') : 'all'}`;
  if (S._heatKey !== key) {
    let ks;
    if (S.layers.heat === 'player' && S.selected !== null) ks = [S.selected];
    else if (S.layers.heat === 'away') ks = model.away;
    else if (S.layers.heat === 'ball') ks = model.ball >= 0 ? [model.ball] : [];
    else ks = model.home;
    const [a, b] = S.loop || [0, model.F];
    S._heat = model.heat(ks, a, b);
    S._heatKey = key;
  }
  const { grid, nx, ny, cell, max } = S._heat;
  if (!max) return;
  const base = S.layers.heat === 'away' ? model.info.away.colour : S.layers.heat === 'home' ? model.info.home.colour : '#ff8c1a';
  if (view.mode === '2d') {
    const [r, g, b] = hexToRgb(base);
    const img = new ImageData(nx, ny);
    for (let i = 0; i < nx * ny; i++) {
      const v = grid[i] / max;
      img.data.set([r, g, b, v < 0.04 ? 0 : Math.round(255 * Math.min(0.78, 0.08 + v * 0.72))], i * 4);
    }
    blit(ctx, view, img, true);
    return;
  }
  for (let j = 0; j < ny; j++) {
    for (let i = 0; i < nx; i++) {
      const v = grid[j * nx + i] / max;
      if (v < 0.04) continue;
      const x0 = -47 + i * cell;
      const y0 = -25 + j * cell;
      ctx.fillStyle = rgba(base, Math.min(0.75, 0.08 + v * 0.7));
      pathWorld(ctx, view, [[x0, y0], [x0 + cell, y0], [x0 + cell, y0 + cell], [x0, y0 + cell]], 0, true);
      ctx.fill();
    }
  }
}

function drawControl(ctx, view, model, snap) {
  const players = snap.items.filter((i) => i.observed && (i.role === 'home' || i.role === 'away'));
  const home = players.filter((p) => p.role === 'home').length;
  const away = players.filter((p) => p.role === 'away').length;
  if (home < 3 || away < 3) return;
  const flat = view.mode === '2d';
  const cell = flat ? 0.5 : 1;
  const nx = Math.round(94 / cell); const ny = Math.round(50 / cell);
  const owner = new Int8Array(nx * ny);
  let hCells = 0; let total = 0;
  for (let j = 0; j < ny; j++) {
    const cy = -25 + (j + 0.5) * cell;
    for (let i = 0; i < nx; i++) {
      const cx = -47 + (i + 0.5) * cell;
      let best = Infinity; let second = Infinity; let who = null;
      for (const p of players) {
        const d = (p.x - cx) ** 2 + (p.y - cy) ** 2;
        if (d < best) { second = best; best = d; who = p.role; } else if (d < second) second = d;
      }
      if (Math.abs(best - second) < 1e-9) continue;
      total++;
      if (who === 'home') hCells++;
      owner[j * nx + i] = who === 'home' ? 1 : 2;
    }
  }
  snap.control = total ? hCells / total : null;
  const hc = hexToRgb(model.info.home.colour);
  const ac = hexToRgb(model.info.away.colour);
  if (flat) {
    const img = new ImageData(nx, ny);
    for (let i = 0; i < nx * ny; i++) {
      if (!owner[i]) continue;
      img.data.set([...(owner[i] === 1 ? hc : ac), 56], i * 4);
    }
    blit(ctx, view, img, false);
    return;
  }
  // 3D: one quad per run of same-owner cells along x.
  ctx.globalAlpha = 0.22;
  for (let j = 0; j < ny; j++) {
    let i = 0;
    while (i < nx) {
      const o = owner[j * nx + i];
      let e = i;
      while (e + 1 < nx && owner[j * nx + e + 1] === o) e++;
      if (o) {
        const x0 = -47 + i * cell; const x1 = -47 + (e + 1) * cell;
        const y0 = -25 + j * cell; const y1 = y0 + cell + 0.03;
        ctx.fillStyle = o === 1 ? model.info.home.colour : model.info.away.colour;
        pathWorld(ctx, view, [[x0, y0], [x1, y0], [x1, y1], [x0, y1]], 0, true);
        ctx.fill();
      }
      i = e + 1;
    }
  }
  ctx.globalAlpha = 1;
}

function drawHulls(ctx, view, model, snap) {
  snap.spacing = {};
  for (const team of ['home', 'away']) {
    if (snap.poss && snap.poss !== team) continue;
    const pts = snap.items.filter((i) => i.observed && i.role === team).map((i) => [i.x, i.y]);
    if (pts.length < 3) continue;
    const hull = convexHull(pts);
    const area = polygonArea(hull);
    snap.spacing[team] = area;
    const c = teamColour(model, team);
    ctx.fillStyle = rgba(c, 0.13);
    ctx.strokeStyle = rgba(c, 0.85);
    ctx.lineWidth = 2;
    ctx.setLineDash([6, 5]);
    pathWorld(ctx, view, hull, 0, true);
    ctx.fill();
    ctx.stroke();
    ctx.setLineDash([]);
    const cx = hull.reduce((s, p) => s + p[0], 0) / hull.length;
    const cy = hull.reduce((s, p) => s + p[1], 0) / hull.length;
    const q = view.project(cx, cy, 0);
    if (q) pill(ctx, q[0], q[1], `${Math.round(area)} ft²`, rgba(c, 0.9), '#fff', 11);
  }
}

function drawTrails(ctx, view, model, S, snap) {
  const span = Math.round(model.fps * (S.trailSeconds || 2));
  const f = snap.f;
  for (const it of snap.items) {
    if (it.k === model.ball || (it.role !== 'home' && it.role !== 'away')) continue;
    if (S.selected !== null && S.selected !== it.k && S.layers.trails === 'selected') continue;
    const c = teamColour(model, it.role);
    let prev = null;
    for (let g = Math.max(0, f - span); g <= f; g += 2) {
      if (model.flag(g, it.k) !== 1 || model.cuts.has(g)) { prev = null; continue; }
      const cur = [model.x(g, it.k), model.y(g, it.k)];
      if (prev) {
        const age = (f - g) / span;
        ctx.strokeStyle = rgba(c, 0.75 * (1 - age));
        ctx.lineWidth = Math.max(1.5, (view.mode === '3d' ? 3 : view.s * 0.45) * (1 - age * 0.6));
        pathWorld(ctx, view, [prev, cur]);
        ctx.stroke();
      }
      prev = cur;
    }
  }
}

function drawBallTrail(ctx, view, model, snap) {
  if (!snap.ball || snap.owner >= 0) return;
  const span = Math.round(model.fps * 1.2);
  const pts = [];
  for (let g = Math.max(0, snap.f - span); g <= snap.f; g++) {
    if (model.flag(g, model.ball) !== 1 || model.cuts.has(g)) { pts.length = 0; continue; }
    const z = model.z(g, model.ball);
    pts.push([model.x(g, model.ball), model.y(g, model.ball), Number.isFinite(z) ? z : 0]);
  }
  if (pts.length < 2) return;
  ctx.strokeStyle = 'rgba(255,140,26,0.75)';
  ctx.lineWidth = 2.5;
  ctx.setLineDash([2, 4]);
  pathWorld(ctx, view, pts);
  ctx.stroke();
  ctx.setLineDash([]);
}

function drawGuards(ctx, view, model, snap) {
  const off = snap.poss;
  if (!off) return;
  const def = off === 'home' ? 'away' : 'home';
  const offense = snap.items.filter((i) => i.observed && i.role === off);
  const defense = snap.items.filter((i) => i.observed && i.role === def);
  for (const o of offense) {
    let best = null; let bd = Infinity;
    for (const d of defense) {
      const dd = Math.hypot(d.x - o.x, d.y - o.y);
      if (dd < bd) { bd = dd; best = d; }
    }
    if (!best) continue;
    const col = bd >= 6 ? OPEN : bd >= 3 ? TIGHT : COVERED;
    ctx.strokeStyle = col;
    ctx.lineWidth = 1.8;
    ctx.setLineDash([4, 4]);
    pathWorld(ctx, view, [[o.x, o.y], [best.x, best.y]]);
    ctx.stroke();
    ctx.setLineDash([]);
    const q = view.project((o.x + best.x) / 2, (o.y + best.y) / 2, 0);
    if (q) pill(ctx, q[0], q[1], bd.toFixed(1), 'rgba(15,20,30,0.75)', col, 10);
  }
}

function drawLanes(ctx, view, model, snap) {
  if (snap.owner < 0) return;
  const handler = snap.items.find((i) => i.k === snap.owner);
  if (!handler) return;
  const team = handler.role;
  const def = team === 'home' ? 'away' : 'home';
  const defenders = snap.items.filter((i) => i.observed && i.role === def);
  const mates = snap.items.filter((i) => i.observed && i.role === team && i.k !== handler.k);
  for (const m of mates) {
    let open = Infinity;
    for (const d of defenders) open = Math.min(open, pointSegmentDistance([d.x, d.y], [handler.x, handler.y], [m.x, m.y]));
    const col = open >= 6 ? OPEN : open >= 3 ? TIGHT : COVERED;
    ctx.strokeStyle = rgba(col === OPEN ? '#2ecc71' : col === TIGHT ? '#f1c40f' : '#e74c3c', 0.85);
    ctx.lineWidth = open >= 6 ? 3 : 2;
    pathWorld(ctx, view, [[handler.x, handler.y], [m.x, m.y]]);
    ctx.stroke();
    // Arrow head.
    const a = view.project(m.x, m.y, 0);
    const b = view.project(handler.x, handler.y, 0);
    if (a && b) {
      const ang = Math.atan2(a[1] - b[1], a[0] - b[0]);
      const r = Math.max(9, (view.mode === '3d' ? a[3] : view.s) * 1.5);
      const tip = [a[0] - Math.cos(ang) * r, a[1] - Math.sin(ang) * r];
      ctx.fillStyle = ctx.strokeStyle;
      ctx.beginPath();
      ctx.moveTo(tip[0], tip[1]);
      ctx.lineTo(tip[0] - Math.cos(ang - 0.4) * 9, tip[1] - Math.sin(ang - 0.4) * 9);
      ctx.lineTo(tip[0] - Math.cos(ang + 0.4) * 9, tip[1] - Math.sin(ang + 0.4) * 9);
      ctx.fill();
    }
  }
}

function drawShotFx(ctx, view, model, snap, theme) {
  const f = snap.f;
  for (const e of model.events) {
    if (e.type !== 'shot') continue;
    const after = f - e.end_frame;
    if (f < e.frame || after > model.fps * 1.6) continue;
    const c = teamColour(model, e.team);
    const rim = [e.side * COURT.rimX, 0];
    // Release spot + dashed line to the rim.
    ctx.strokeStyle = rgba(c, 0.8);
    ctx.lineWidth = 1.5;
    ctx.setLineDash([3, 4]);
    pathWorld(ctx, view, [[e.x, e.y], rim]);
    ctx.stroke();
    ctx.setLineDash([]);
    const q = view.project(e.x, e.y, 0);
    if (q) {
      ctx.strokeStyle = c;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(q[0], q[1], Math.max(8, q[3] * 2.2), 0, 2 * Math.PI);
      ctx.stroke();
      const contest = e.contest ? ` · D ${e.contest.distance} ft` : '';
      pill(ctx, q[0], q[1] - Math.max(18, q[3] * 3.5), `${e.three ? '3PT' : '2PT'} · ${e.distance} ft${contest}`, 'rgba(10,14,22,0.85)', '#fff', 11);
    }
    if (after >= 0) {
      const r = view.project(rim[0], rim[1], view.mode === '3d' ? 13 : 0);
      if (r) {
        const made = e.result === 'made';
        const unknown = !e.result;
        const label = unknown ? 'SHOT' : made ? `MAKE +${e.points}` : 'MISS';
        const col = unknown ? '#8899aa' : made ? '#2ecc71' : '#e74c3c';
        const pop = Math.min(1, after / (model.fps * 0.25));
        ctx.globalAlpha = Math.max(0, 1 - Math.max(0, after - model.fps) / (model.fps * 0.6));
        pill(ctx, r[0], r[1] - 22 * pop, label, col, '#fff', 13 + 3 * pop, true);
        ctx.globalAlpha = 1;
      }
    }
  }
}

function drawBodies(ctx, view, model, S, snap, theme) {
  const items = snap.items.slice();
  if (view.mode === '3d') {
    for (const it of items) { const q = view.project(it.x, it.y, 0); it.depth = q ? q[2] : -1; }
    items.sort((a, b) => b.depth - a.depth);
  } else {
    items.sort((a, b) => (a.k === model.ball) - (b.k === model.ball));
  }
  snap.screen = [];
  for (const it of items) {
    if (it.k === model.ball) { drawBall(ctx, view, it, theme); continue; }
    drawPlayer(ctx, view, model, S, snap, it);
  }
}

function drawPlayer(ctx, view, model, S, snap, it) {
  const team = it.role;
  const c = teamColour(model, team);
  const isRef = team !== 'home' && team !== 'away';
  const t = model.tracks[it.k];
  const selected = S.selected === it.k;
  const handler = snap.owner === it.k;
  const dim = S.selected !== null && !selected && S.focus;
  ctx.globalAlpha = (it.observed ? 1 : 0.45) * (dim ? 0.35 : 1);
  let head;
  if (view.mode === '3d') {
    const foot = view.project(it.x, it.y, 0);
    head = view.project(it.x, it.y, isRef ? 5.6 : 6.4);
    if (!foot || !head) { ctx.globalAlpha = 1; return; }
    ctx.fillStyle = 'rgba(0,0,0,0.28)';
    pathWorld(ctx, view, circle(it.x, it.y, 1.3), 0, true);
    ctx.fill();
    ctx.strokeStyle = isRef ? '#2b2f36' : c;
    ctx.lineCap = 'round';
    ctx.lineWidth = Math.max(3, foot[3] * 1.5);
    ctx.beginPath();
    ctx.moveTo(foot[0], foot[1]);
    ctx.lineTo(head[0], head[1]);
    ctx.stroke();
    const r = Math.max(6, head[3] * 1.05);
    disc(ctx, head[0], head[1], r, isRef ? '#d9dde3' : c, it.observed, isRef ? '' : t.number || '', selected, handler);
    snap.screen.push({ k: it.k, x: head[0], y: head[1], r: Math.max(r, 10), fx: foot[0], fy: foot[1] });
    head = [head[0], head[1], r];
  } else {
    const q = view.project(it.x, it.y, 0);
    const r = Math.max(6, view.s * (isRef ? 0.95 : 1.3));
    if (isRef) {
      disc(ctx, q[0], q[1], r, '#d9dde3', it.observed, '', selected, false, true);
    } else {
      disc(ctx, q[0], q[1], r, c, it.observed, t.number || '', selected, handler);
    }
    snap.screen.push({ k: it.k, x: q[0], y: q[1], r: Math.max(r, 10) });
    head = [q[0], q[1], r];
  }
  // External label.
  const mode = S.layers.labels;
  if (!isRef && mode !== 'off' && it.observed) {
    let text = null; let col = '#fff';
    if (mode === 'name') text = model.shortName(it.k);
    else if (mode === 'speed' && Number.isFinite(it.speed)) {
      const v = mph(it.speed);
      text = `${v.toFixed(0)} mph`;
      col = v >= 15 ? '#ffb347' : '#bfe9ff';
    } else if (mode === 'dist') text = `${Math.round(model.dist(snap.f, it.k))} ft`;
    if (text) pill(ctx, head[0], head[1] + head[2] + 10, text, 'rgba(10,14,22,0.78)', col, 10);
  }
  ctx.globalAlpha = 1;
}

function disc(ctx, x, y, r, colour, observed, number, selected, handler, ref = false) {
  if (selected) {
    const pulse = 1 + 0.12 * Math.sin(performance.now() / 180);
    ctx.strokeStyle = '#ffe14d';
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.arc(x, y, r * 1.55 * pulse, 0, 2 * Math.PI);
    ctx.stroke();
  }
  if (handler) {
    ctx.fillStyle = 'rgba(255,140,26,0.35)';
    ctx.beginPath();
    ctx.arc(x, y, r * 1.7, 0, 2 * Math.PI);
    ctx.fill();
  }
  ctx.beginPath();
  ctx.arc(x, y, r, 0, 2 * Math.PI);
  if (observed) {
    const g = ctx.createRadialGradient(x - r * 0.35, y - r * 0.35, r * 0.1, x, y, r);
    g.addColorStop(0, lighten(colour, 0.35));
    g.addColorStop(1, colour);
    ctx.fillStyle = g;
    ctx.fill();
    ctx.strokeStyle = 'rgba(255,255,255,0.9)';
    ctx.lineWidth = 1.5;
    ctx.stroke();
  } else {
    ctx.setLineDash([3, 3]);
    ctx.strokeStyle = colour;
    ctx.lineWidth = 2;
    ctx.stroke();
    ctx.setLineDash([]);
  }
  if (ref) {
    ctx.save();
    ctx.clip();
    ctx.strokeStyle = '#222';
    ctx.lineWidth = r * 0.35;
    for (let i = -2; i <= 2; i++) {
      ctx.beginPath();
      ctx.moveTo(x + i * r * 0.7, y - r);
      ctx.lineTo(x + i * r * 0.7, y + r);
      ctx.stroke();
    }
    ctx.restore();
  }
  if (number && observed) {
    ctx.fillStyle = textOn(colour.startsWith('#') ? colour : '#888888');
    ctx.font = `700 ${Math.round(r * 1.05)}px Inter, system-ui, sans-serif`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(number, x, y + 0.5);
  }
}

function drawBall(ctx, view, it, theme) {
  const z = Number.isFinite(it.z) ? it.z : 0;
  const shadow = view.project(it.x, it.y, 0);
  const q = view.project(it.x, it.y, z);
  if (!q || !shadow) return;
  const base = view.mode === '3d' ? q[3] : view.s;
  ctx.fillStyle = 'rgba(0,0,0,0.3)';
  ctx.beginPath();
  ctx.ellipse(shadow[0], shadow[1], Math.max(3, base * (0.6 + z * 0.03)), Math.max(2, base * (0.35 + z * 0.02)), 0, 0, 2 * Math.PI);
  ctx.fill();
  const r = Math.max(4.5, base * (view.mode === '3d' ? 0.62 : 0.72) * (1 + (view.mode === '2d' ? z / 30 : 0)));
  const g = ctx.createRadialGradient(q[0] - r * 0.3, q[1] - r * 0.3, r * 0.1, q[0], q[1], r);
  g.addColorStop(0, '#ffc07a');
  g.addColorStop(1, '#e8630a');
  ctx.fillStyle = g;
  ctx.globalAlpha = it.observed ? 1 : 0.5;
  ctx.beginPath();
  ctx.arc(q[0], q[1], r, 0, 2 * Math.PI);
  ctx.fill();
  ctx.strokeStyle = 'rgba(60,20,0,0.8)';
  ctx.lineWidth = 1;
  ctx.stroke();
  ctx.beginPath();
  ctx.moveTo(q[0] - r, q[1]);
  ctx.lineTo(q[0] + r, q[1]);
  ctx.moveTo(q[0], q[1] - r);
  ctx.lineTo(q[0], q[1] + r);
  ctx.stroke();
  ctx.globalAlpha = 1;
  if (z > 8.5) pill(ctx, q[0] + r + 18, q[1] - r, `${z.toFixed(1)} ft`, 'rgba(232,99,10,0.9)', '#fff', 10);
}

function drawDrawings(ctx, view, S) {
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  for (const d of S.drawings) {
    if (d.pts.length < 2) continue;
    ctx.strokeStyle = d.colour || '#ffe14d';
    ctx.lineWidth = 4;
    pathWorld(ctx, view, d.pts);
    ctx.stroke();
    if (d.arrow) {
      const a = view.project(...d.pts[d.pts.length - 1], 0);
      const b = view.project(...d.pts[Math.max(0, d.pts.length - 4)], 0);
      if (a && b) {
        const ang = Math.atan2(a[1] - b[1], a[0] - b[0]);
        ctx.fillStyle = ctx.strokeStyle;
        ctx.beginPath();
        ctx.moveTo(a[0] + Math.cos(ang) * 6, a[1] + Math.sin(ang) * 6);
        ctx.lineTo(a[0] - Math.cos(ang - 0.5) * 14, a[1] - Math.sin(ang - 0.5) * 14);
        ctx.lineTo(a[0] - Math.cos(ang + 0.5) * 14, a[1] - Math.sin(ang + 0.5) * 14);
        ctx.fill();
      }
    }
  }
}

function drawMeasure(ctx, view, S) {
  const m = S.measure;
  if (!m || !m.b) return;
  ctx.strokeStyle = '#7df9ff';
  ctx.lineWidth = 2;
  ctx.setLineDash([8, 4]);
  pathWorld(ctx, view, [m.a, m.b]);
  ctx.stroke();
  ctx.setLineDash([]);
  for (const p of [m.a, m.b]) {
    const q = view.project(p[0], p[1], 0);
    if (!q) continue;
    ctx.fillStyle = '#7df9ff';
    ctx.beginPath();
    ctx.arc(q[0], q[1], 4, 0, 2 * Math.PI);
    ctx.fill();
  }
  const q = view.project((m.a[0] + m.b[0]) / 2, (m.a[1] + m.b[1]) / 2, 0);
  const d = Math.hypot(m.b[0] - m.a[0], m.b[1] - m.a[1]);
  if (q) pill(ctx, q[0], q[1] - 14, `${d.toFixed(1)} ft · ${(d * 0.3048).toFixed(1)} m`, 'rgba(10,20,30,0.9)', '#7df9ff', 12);
}

// --------------------------------------------------------------- helpers
const _blit = document.createElement('canvas');
function blit(ctx, view, img, smooth) {
  // Stretch a court-sized texture over the court rectangle (2D view only).
  _blit.width = img.width; _blit.height = img.height;
  _blit.getContext('2d').putImageData(img, 0, 0);
  const a = view.project(-47, -25, 0);
  const b = view.project(47, 25, 0);
  ctx.save();
  ctx.imageSmoothingEnabled = smooth;
  ctx.drawImage(_blit, a[0], a[1], b[0] - a[0], b[1] - a[1]);
  ctx.restore();
}

function circle(x, y, r, n = 18) {
  const pts = [];
  for (let i = 0; i < n; i++) {
    const a = (i / n) * 2 * Math.PI;
    pts.push([x + r * Math.cos(a), y + r * Math.sin(a)]);
  }
  return pts;
}

export function pill(ctx, x, y, text, bg, fg, size = 11, bold = false) {
  ctx.font = `${bold ? 800 : 600} ${size}px Inter, system-ui, sans-serif`;
  const w = ctx.measureText(text).width + size * 0.9;
  const h = size * 1.6;
  ctx.fillStyle = bg;
  roundRect(ctx, x - w / 2, y - h / 2, w, h, h / 2);
  ctx.fill();
  ctx.fillStyle = fg;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(text, x, y + 0.5);
}

function roundRect(ctx, x, y, w, h, r) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r);
  ctx.closePath();
}

/** Live numbers for the HUD at this snapshot. */
export function liveStats(model, snap) {
  const out = {};
  const off = snap.poss;
  if (snap.owner >= 0) {
    const h = snap.items.find((i) => i.k === snap.owner);
    if (h) {
      out.handler = model.label(snap.owner);
      out.handlerSpeed = Number.isFinite(h.speed) ? mph(h.speed) : null;
      const defs = snap.items.filter((i) => i.observed && i.role && i.role !== h.role && (i.role === 'home' || i.role === 'away'));
      let bd = Infinity;
      for (const d of defs) bd = Math.min(bd, Math.hypot(d.x - h.x, d.y - h.y));
      out.handlerSpace = Number.isFinite(bd) ? bd : null;
      out.rimDist = Math.min(Math.hypot(h.x - COURT.rimX, h.y), Math.hypot(h.x + COURT.rimX, h.y));
    }
  }
  if (off) {
    const pts = snap.items.filter((i) => i.observed && i.role === off).map((i) => [i.x, i.y]);
    if (pts.length >= 3) out.spacing = polygonArea(convexHull(pts));
    const side = snap.ball ? Math.sign(snap.ball.x) || 1 : 1;
    const inPaint = (i) => Math.abs(i.y) <= 8 && side * i.x >= COURT.ftX && side * i.x <= COURT.halfL;
    out.paint = snap.items.filter((i) => i.observed && (i.role === 'home' || i.role === 'away') && inPaint(i)).length;
  }
  if (snap.ball && Number.isFinite(snap.ball.z)) out.ballZ = snap.ball.z;
  return out;
}
