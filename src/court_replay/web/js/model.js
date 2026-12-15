// Clip data in the browser: packed positions + server analysis + derived arrays.

const FTS_TO_MPH = 3600 / 5280;
export const mph = (fts) => fts * FTS_TO_MPH;

export class ClipModel {
  constructor(info, buffer) {
    this.info = info;
    this.F = info.n_frames;
    this.T = info.n_tracks;
    this.fps = info.fps;
    this.data = new Float32Array(buffer);
    this.tracks = info.tracks;
    this.byId = new Map(this.tracks.map((t) => [t.track_id, t]));
    this.ball = this.tracks.findIndex((t) => t.role === 'ball');
    this.home = this.tracks.filter((t) => t.role === 'home').map((t) => t.index);
    this.away = this.tracks.filter((t) => t.role === 'away').map((t) => t.index);
    this.refs = this.tracks.filter((t) => t.role === 'referee' || t.role === 'unknown').map((t) => t.index);
    this.cuts = new Set(info.continuity || []);
    this.events = info.events || [];
    this.box = new Map((info.box || []).map((b) => [b.track_id, b]));
    this.owner = info.owner || [];
    this.possession = info.possession || [];
    this.derive();
  }

  get duration() { return this.F / this.fps; }

  x(f, k) { return this.data[(f * this.T + k) * 5]; }
  y(f, k) { return this.data[(f * this.T + k) * 5 + 1]; }
  z(f, k) { return this.data[(f * this.T + k) * 5 + 2]; }
  flag(f, k) { return this.data[(f * this.T + k) * 5 + 3]; }
  speed(f, k) { return this.data[(f * this.T + k) * 5 + 4]; }

  /** Interpolated state of track k at fractional frame ft. */
  at(ft, k) {
    const f = Math.min(this.F - 1, Math.max(0, Math.floor(ft)));
    const g = Math.min(this.F - 1, f + 1);
    const a = ft - f;
    const fl = this.flag(f, k);
    if (!fl) return null;
    let x = this.x(f, k);
    let y = this.y(f, k);
    let z = this.z(f, k);
    if (a > 0 && g !== f && this.flag(g, k) && !this.cuts.has(g)) {
      x += (this.x(g, k) - x) * a;
      y += (this.y(g, k) - y) * a;
      const zg = this.z(g, k);
      if (Number.isFinite(z) && Number.isFinite(zg)) z += (zg - z) * a;
    }
    return { x, y, z, observed: fl === 1, speed: this.speed(f, k) };
  }

  role(k) { return this.tracks[k].role; }
  teamOf(k) { const r = this.tracks[k].role; return r === 'home' || r === 'away' ? r : null; }

  label(k) {
    const t = this.tracks[k];
    if (t.name) return t.name;
    return t.number ? `#${t.number}` : `#${t.track_id}`;
  }

  shortName(k) {
    const t = this.tracks[k];
    if (!t.name) return t.number ? `#${t.number}` : `${t.track_id}`;
    const parts = t.name.split(' ');
    return parts.length > 1 ? parts[parts.length - 1] : t.name;
  }

  ownerIndex(f) {
    const id = this.owner[f];
    if (id === undefined || id < 0) return -1;
    const t = this.byId.get(id);
    return t ? t.index : -1;
  }

  derive() {
    const F = this.F;
    // Running score / passes / possession share, indexed by frame.
    this.score = { home: new Int16Array(F), away: new Int16Array(F) };
    this.passes = { home: new Int16Array(F), away: new Int16Array(F) };
    this.possCount = { home: new Int32Array(F), away: new Int32Array(F) };
    const addAt = (arr, frame, v) => { if (frame < F) arr[Math.max(0, frame)] += v; };
    for (const e of this.events) {
      if (e.type === 'shot' && e.result === 'made') addAt(this.score[e.team], e.end_frame, e.points);
      if (e.type === 'pass') addAt(this.passes[e.team], e.end_frame, 1);
    }
    for (let f = 0; f < F; f++) {
      const p = this.possession[f];
      if (p === 1) this.possCount.home[f] = 1;
      if (p === 2) this.possCount.away[f] = 1;
    }
    for (const team of ['home', 'away']) {
      for (const arr of [this.score[team], this.passes[team], this.possCount[team]]) {
        for (let f = 1; f < F; f++) arr[f] += arr[f - 1];
      }
    }
    // Cumulative distance per track (ft), mirroring the server's rules.
    this.cumDist = new Float32Array(F * this.T);
    for (let k = 0; k < this.T; k++) {
      let acc = 0;
      for (let f = 1; f < F; f++) {
        if (!this.cuts.has(f) && this.flag(f, k) === 1 && this.flag(f - 1, k) === 1 && k !== this.ball) {
          const d = Math.hypot(this.x(f, k) - this.x(f - 1, k), this.y(f, k) - this.y(f - 1, k));
          if (d * this.fps <= 32) acc += d;
        }
        this.cumDist[f * this.T + k] = acc;
      }
    }
  }

  dist(f, k) { return this.cumDist[f * this.T + k]; }

  /** Heat grid (2 ft cells) of observed positions for tracks in `ks` over [a, b). */
  heat(ks, a = 0, b = this.F, cell = 2) {
    const nx = Math.ceil(94 / cell);
    const ny = Math.ceil(50 / cell);
    const grid = new Float32Array(nx * ny);
    let max = 0;
    for (let f = a; f < b; f++) {
      for (const k of ks) {
        if (this.flag(f, k) !== 1) continue;
        const i = Math.floor((this.x(f, k) + 47) / cell);
        const j = Math.floor((this.y(f, k) + 25) / cell);
        if (i < 0 || j < 0 || i >= nx || j >= ny) continue;
        const v = ++grid[j * nx + i];
        if (v > max) max = v;
      }
    }
    // Light 3x3 blur so the map reads as a surface.
    const out = new Float32Array(nx * ny);
    let omax = 0;
    for (let j = 0; j < ny; j++) {
      for (let i = 0; i < nx; i++) {
        let s = 0; let w = 0;
        for (let dj = -1; dj <= 1; dj++) {
          for (let di = -1; di <= 1; di++) {
            const ii = i + di; const jj = j + dj;
            if (ii < 0 || jj < 0 || ii >= nx || jj >= ny) continue;
            const ww = di === 0 && dj === 0 ? 4 : di === 0 || dj === 0 ? 2 : 1;
            s += grid[jj * nx + ii] * ww; w += ww;
          }
        }
        out[j * nx + i] = s / w;
        if (out[j * nx + i] > omax) omax = out[j * nx + i];
      }
    }
    return { grid: out, nx, ny, cell, max: omax };
  }

  /** Speed series (mph) for a track over the whole clip, NaN where unknown. */
  speedSeries(k) {
    const out = new Float32Array(this.F);
    for (let f = 0; f < this.F; f++) out[f] = mph(this.speed(f, k));
    return out;
  }

  clockAt(f) {
    const c = this.info.clock;
    if (!c) return null;
    return { period: c.period[f], game: c.game_clock[f], shot: c.shot_clock[f] };
  }
}

// --------------------------------------------------------------- geometry
export function convexHull(points) {
  if (points.length < 3) return points.slice();
  const pts = points.slice().sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const cross = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const lower = [];
  for (const p of pts) {
    while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], p) <= 0) lower.pop();
    lower.push(p);
  }
  const upper = [];
  for (let i = pts.length - 1; i >= 0; i--) {
    const p = pts[i];
    while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], p) <= 0) upper.pop();
    upper.push(p);
  }
  return lower.slice(0, -1).concat(upper.slice(0, -1));
}

export function polygonArea(poly) {
  let a = 0;
  for (let i = 0; i < poly.length; i++) {
    const [x1, y1] = poly[i];
    const [x2, y2] = poly[(i + 1) % poly.length];
    a += x1 * y2 - x2 * y1;
  }
  return Math.abs(a) / 2;
}

export function pointSegmentDistance(p, a, b) {
  const dx = b[0] - a[0];
  const dy = b[1] - a[1];
  const L = dx * dx + dy * dy;
  let t = L ? ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / L : 0;
  t = Math.max(0, Math.min(1, t));
  return Math.hypot(p[0] - (a[0] + t * dx), p[1] - (a[1] + t * dy));
}
