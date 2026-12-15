// Court geometry (feet, centre origin, +x right, +y near sideline, z up)
// and a camera that renders the court top-down (2D) or in perspective (3D).

export const COURT = {
  halfL: 47, halfW: 25, rimX: 41.75, rimZ: 10, rimR: 0.75,
  three: 23.75, cornerY: 22, laneW: 16, ftX: 28, backboardX: 43,
};
export const breakX = COURT.rimX - Math.sqrt(COURT.three ** 2 - COURT.cornerY ** 2); // ~32.8

const arc = (cx, cy, r, a0, a1, n = 40) => {
  const pts = [];
  for (let i = 0; i <= n; i++) {
    const a = a0 + (a1 - a0) * (i / n);
    pts.push([cx + r * Math.cos(a), cy + r * Math.sin(a)]);
  }
  return pts;
};

/** Court line polylines: [{pts:[[x,y],...], dashed?, closed?}] on the floor. */
export function courtLines() {
  const { halfL: L, halfW: W, rimX, laneW, ftX } = COURT;
  const lines = [];
  lines.push({ pts: [[-L, -W], [L, -W], [L, W], [-L, W]], closed: true, width: 2 });
  lines.push({ pts: [[0, -W], [0, W]] });
  lines.push({ pts: arc(0, 0, 6, 0, 2 * Math.PI, 64), closed: true });
  lines.push({ pts: arc(0, 0, 2, 0, 2 * Math.PI, 32), closed: true });
  for (const s of [-1, 1]) {
    const bx = s * L;
    const fx = s * ftX;
    lines.push({ pts: [[bx, -laneW / 2], [fx, -laneW / 2], [fx, laneW / 2], [bx, laneW / 2]] });
    // Free-throw circle: solid half away from the basket, dashed half inside the lane.
    const out = s > 0 ? [Math.PI / 2, 1.5 * Math.PI] : [-Math.PI / 2, Math.PI / 2];
    lines.push({ pts: arc(fx, 0, 6, out[0], out[1]) });
    lines.push({ pts: arc(fx, 0, 6, out[0] + Math.PI, out[1] + Math.PI), dashed: true });
    // Three-point line.
    const a = Math.asin(COURT.cornerY / COURT.three);
    const pts = [[bx, -COURT.cornerY], [s * breakX, -COURT.cornerY]];
    const start = s > 0 ? Math.PI + a : -a;
    const end = s > 0 ? Math.PI - a : a;
    arc(s * rimX, 0, COURT.three, start, end, 60).forEach((p) => pts.push(p));
    pts.push([s * breakX, COURT.cornerY], [bx, COURT.cornerY]);
    lines.push({ pts });
    // Restricted area.
    const ra = s > 0 ? [Math.PI / 2, 1.5 * Math.PI] : [-Math.PI / 2, Math.PI / 2];
    lines.push({ pts: arc(s * rimX, 0, 4, ra[0], ra[1], 30) });
    // Lane hash marks.
    for (const d of [7, 8, 11, 14]) {
      const x = s * (L - d);
      lines.push({ pts: [[x, -laneW / 2], [x, -laneW / 2 - 0.7]] });
      lines.push({ pts: [[x, laneW / 2], [x, laneW / 2 + 0.7]] });
    }
  }
  return lines;
}

export function paintPolys() {
  const { halfL: L, laneW, ftX } = COURT;
  return [-1, 1].map((s) => [[s * L, -laneW / 2], [s * ftX, -laneW / 2], [s * ftX, laneW / 2], [s * L, laneW / 2]]);
}

export function threeArea(s) {
  // Polygon of the two-point area on side s (for subtle shading).
  const a = Math.asin(COURT.cornerY / COURT.three);
  const pts = [[s * COURT.halfL, -COURT.cornerY], [s * breakX, -COURT.cornerY]];
  const start = s > 0 ? Math.PI + a : -a;
  const end = s > 0 ? Math.PI - a : a;
  arc(s * COURT.rimX, 0, COURT.three, start, end, 60).forEach((p) => pts.push(p));
  pts.push([s * breakX, COURT.cornerY], [s * COURT.halfL, COURT.cornerY]);
  return pts;
}

export function isThree(x, y, side) {
  const ax = side * x;
  if (ax >= breakX) return Math.abs(y) > COURT.cornerY;
  return Math.hypot(COURT.rimX - ax, y) > COURT.three;
}

// ----------------------------------------------------------------- camera
export class View {
  constructor() {
    this.mode = '2d';
    this.zoom = 1;
    this.panX = 0;
    this.panY = 0;
    this.yaw = 0; // radians, 0 = from the near sideline
    this.pitch = 0.62;
    this.dist = 80;
    this.fov = 0.75;
    this.target = [0, 0, 0];
    this.w = 800;
    this.h = 450;
    this.dpr = 1;
    this.version = 0;
  }

  resize(w, h, dpr) {
    this.w = w; this.h = h; this.dpr = dpr; this.version++;
  }

  reset() {
    this.zoom = 1; this.panX = 0; this.panY = 0; this.yaw = 0; this.pitch = 0.62; this.dist = 80;
    this.target = [0, 0, 0]; this.version++;
  }

  baseScale() {
    return Math.min(this.w / (COURT.halfL * 2 + 10), this.h / (COURT.halfW * 2 + 8));
  }

  setup() {
    if (this.mode === '3d') {
      const [tx, ty, tz] = this.target;
      const cp = Math.cos(this.pitch);
      this.cam = [
        tx + this.dist * cp * Math.sin(this.yaw),
        ty + this.dist * cp * Math.cos(this.yaw),
        tz + this.dist * Math.sin(this.pitch),
      ];
      const f = norm(sub(this.target, this.cam));
      const r = norm(cross([0, 0, 1], f));
      const u = cross(f, r);
      this.basis = { f, r, u };
      this.focal = (this.h / 2) / Math.tan(this.fov / 2);
    } else {
      this.s = this.baseScale() * this.zoom;
    }
  }

  /** World (x, y, z) -> [sx, sy, depth, pixelsPerFoot] in CSS pixels, or null. */
  project(x, y, z = 0) {
    if (this.mode === '3d') {
      const d = [x - this.cam[0], y - this.cam[1], z - this.cam[2]];
      const { f, r, u } = this.basis;
      const zc = dot(d, f);
      if (zc < 1) return null;
      const k = (this.focal * this.zoom) / zc;
      return [this.w / 2 + dot(d, r) * k + this.panX, this.h / 2 - dot(d, u) * k + this.panY, zc, k];
    }
    const s = this.s;
    const [tx, ty] = this.target;
    // In 2D the height lifts a point slightly up the screen so arcs read.
    return [this.w / 2 + (x - tx) * s + this.panX, this.h / 2 + (y - ty) * s - z * s * 0.35 + this.panY, 0, s];
  }

  /** Screen -> floor point (z = 0), or null if the ray misses the floor. */
  unproject(sx, sy) {
    if (this.mode === '3d') {
      const { f, r, u } = this.basis;
      const k = this.focal * this.zoom;
      const xr = (sx - this.w / 2 - this.panX) / k;
      const yr = -(sy - this.h / 2 - this.panY) / k;
      const dir = [f[0] + r[0] * xr + u[0] * yr, f[1] + r[1] * xr + u[1] * yr, f[2] + r[2] * xr + u[2] * yr];
      if (dir[2] >= -1e-6) return null;
      const t = -this.cam[2] / dir[2];
      return [this.cam[0] + dir[0] * t, this.cam[1] + dir[1] * t];
    }
    const [tx, ty] = this.target;
    return [(sx - this.w / 2 - this.panX) / this.s + tx, (sy - this.h / 2 - this.panY) / this.s + ty];
  }

  zoomAt(sx, sy, factor) {
    const nz = Math.min(8, Math.max(0.4, this.zoom * factor));
    const f = nz / this.zoom;
    this.panX = sx - this.w / 2 - (sx - this.w / 2 - this.panX) * f;
    this.panY = sy - this.h / 2 - (sy - this.h / 2 - this.panY) * f;
    this.zoom = nz;
    this.version++;
  }
}

const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const norm = (a) => { const n = Math.hypot(...a) || 1; return [a[0] / n, a[1] / n, a[2] / n]; };

// ----------------------------------------------------------- drawing helpers
export function pathWorld(ctx, view, pts, z = 0, closed = false) {
  // Subdivide long segments so perspective lines stay straight/curved correctly.
  let started = false;
  ctx.beginPath();
  const all = closed ? [...pts, pts[0]] : pts;
  for (let i = 0; i < all.length; i++) {
    const p = all[i];
    const pz = p.length > 2 ? p[2] : z;
    const prev = i > 0 ? all[i - 1] : null;
    const steps = view.mode === '3d' && prev ? Math.max(1, Math.ceil(Math.hypot(p[0] - prev[0], p[1] - prev[1]) / 6)) : 1;
    for (let k = prev ? 1 : 0; k <= steps; k++) {
      const t = prev ? k / steps : 1;
      const x = prev ? prev[0] + (p[0] - prev[0]) * t : p[0];
      const y = prev ? prev[1] + (p[1] - prev[1]) * t : p[1];
      const q = view.project(x, y, pz);
      if (!q) { started = false; continue; }
      if (!started) { ctx.moveTo(q[0], q[1]); started = true; } else ctx.lineTo(q[0], q[1]);
    }
  }
  if (closed) ctx.closePath();
}

export function drawCourt(ctx, view, theme) {
  const { halfL: L, halfW: W } = COURT;
  // Apron + floor.
  ctx.fillStyle = theme.apron;
  pathWorld(ctx, view, [[-L - 5, -W - 4], [L + 5, -W - 4], [L + 5, W + 4], [-L - 5, W + 4]], 0, true);
  ctx.fill();
  const g = ctx.createLinearGradient(0, 0, view.w, view.h);
  g.addColorStop(0, theme.floorA);
  g.addColorStop(1, theme.floorB);
  ctx.fillStyle = g;
  pathWorld(ctx, view, [[-L, -W], [L, -W], [L, W], [-L, W]], 0, true);
  ctx.fill();
  // Subtle board stripes.
  if (theme.boards) {
    ctx.strokeStyle = theme.boards;
    ctx.lineWidth = 1;
    for (let y = -W + 2.5; y < W; y += 2.5) {
      pathWorld(ctx, view, [[-L, y], [L, y]]);
      ctx.stroke();
    }
  }
  ctx.fillStyle = theme.paint;
  for (const poly of paintPolys()) { pathWorld(ctx, view, poly, 0, true); ctx.fill(); }
  ctx.fillStyle = theme.centre;
  pathWorld(ctx, view, arc(0, 0, 6, 0, 2 * Math.PI, 48), 0, true);
  ctx.fill();
  ctx.strokeStyle = theme.line;
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  const lw = Math.max(1, view.mode === '3d' ? 1.4 : view.s * 0.17);
  for (const line of courtLines()) {
    ctx.lineWidth = lw * (line.width || 1);
    ctx.setLineDash(line.dashed ? [lw * 3, lw * 3] : []);
    pathWorld(ctx, view, line.pts, 0, !!line.closed);
    ctx.stroke();
  }
  ctx.setLineDash([]);
}

export function drawHoops(ctx, view, theme, front) {
  // Backboards + rims, drawn after floor layers.  In 3D, `front` selects the
  // hoops nearer than the court centre so depth looks right.
  for (const s of [-1, 1]) {
    if (view.mode === '3d') {
      const near = view.project(s * COURT.rimX, 0, 10);
      if (!near) continue;
      const centre = view.project(0, 0, 10);
      const isFront = centre && near[2] < centre[2];
      if (front !== undefined && isFront !== front) continue;
      const bx = s * COURT.backboardX;
      ctx.fillStyle = 'rgba(255,255,255,0.28)';
      ctx.strokeStyle = 'rgba(255,255,255,0.9)';
      ctx.lineWidth = 1.5;
      pathWorld(ctx, view, [[bx, -3, 9], [bx, 3, 9], [bx, 3, 12.5], [bx, -3, 12.5]], 0, true);
      ctx.fill(); ctx.stroke();
      ctx.strokeStyle = 'rgba(80,80,80,0.9)';
      ctx.lineWidth = 3;
      pathWorld(ctx, view, [[s * (COURT.halfL + 4), 0, 0], [s * (COURT.halfL + 4), 0, 11], [bx, 0, 11]]);
      ctx.stroke();
      ctx.strokeStyle = theme.rim;
      ctx.lineWidth = 2.5;
      pathWorld(ctx, view, arc(s * COURT.rimX, 0, COURT.rimR, 0, 2 * Math.PI, 20).map((p) => [p[0], p[1], 10]), 0, true);
      ctx.stroke();
      // Net.
      ctx.strokeStyle = 'rgba(255,255,255,0.55)';
      ctx.lineWidth = 1;
      for (let k = 0; k < 8; k++) {
        const a = (k / 8) * 2 * Math.PI;
        pathWorld(ctx, view, [
          [s * COURT.rimX + COURT.rimR * Math.cos(a), COURT.rimR * Math.sin(a), 10],
          [s * COURT.rimX + 0.45 * Math.cos(a + 0.4), 0.45 * Math.sin(a + 0.4), 8.4],
        ]);
        ctx.stroke();
      }
    } else if (front === undefined || front === true) {
      const bx = s * COURT.backboardX;
      ctx.strokeStyle = theme.backboard;
      ctx.lineWidth = Math.max(2, view.s * 0.35);
      pathWorld(ctx, view, [[bx, -3], [bx, 3]]);
      ctx.stroke();
      ctx.strokeStyle = theme.rim;
      ctx.lineWidth = Math.max(1.5, view.s * 0.22);
      pathWorld(ctx, view, arc(s * COURT.rimX, 0, COURT.rimR, 0, 2 * Math.PI, 20), 0, true);
      ctx.stroke();
    }
  }
}

export const THEMES = {
  hardwood: {
    apron: '#1d2b3a', floorA: '#d9a066', floorB: '#c98b4f', boards: 'rgba(120,70,30,0.10)',
    paint: 'rgba(40,70,110,0.35)', centre: 'rgba(40,70,110,0.25)', line: 'rgba(255,255,255,0.92)',
    rim: '#ff6b1a', backboard: 'rgba(255,255,255,0.95)', text: '#111', dark: false,
  },
  night: {
    apron: '#0b1018', floorA: '#18212e', floorB: '#121a25', boards: null,
    paint: 'rgba(90,130,200,0.12)', centre: 'rgba(90,130,200,0.08)', line: 'rgba(200,215,235,0.55)',
    rim: '#ff7a2f', backboard: 'rgba(220,230,245,0.8)', text: '#fff', dark: true,
  },
  chalk: {
    apron: '#e8ecf1', floorA: '#ffffff', floorB: '#f4f6f9', boards: null,
    paint: 'rgba(30,60,120,0.06)', centre: 'rgba(30,60,120,0.04)', line: 'rgba(30,40,60,0.65)',
    rim: '#e4572e', backboard: '#334', text: '#111', dark: false,
  },
};
