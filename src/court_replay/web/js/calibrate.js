// Footage calibration: click court landmarks on video frames, preview the
// fitted court over the picture, then launch extraction and watch progress.

import { courtLines } from './court.js';
import { api, brand, el, fmtDuration, fmtTime, icon, menu, toast } from './util.js';

// ------------------------------------------------------------ homography
function normaliser(pts) {
  const cx = pts.reduce((s, p) => s + p[0], 0) / pts.length;
  const cy = pts.reduce((s, p) => s + p[1], 0) / pts.length;
  const d = pts.reduce((s, p) => s + Math.hypot(p[0] - cx, p[1] - cy), 0) / pts.length || 1;
  const s = Math.SQRT2 / d;
  return [[s, 0, -s * cx], [0, s, -s * cy], [0, 0, 1]];
}
const mul = (A, B) => A.map((r) => B[0].map((_, j) => r.reduce((s, v, k) => s + v * B[k][j], 0)));
export function inv3(m) {
  const [a, b, c] = m[0]; const [d, e, f] = m[1]; const [g, h, i] = m[2];
  const A = e * i - f * h; const B = -(d * i - f * g); const C = d * h - e * g;
  const det = a * A + b * B + c * C;
  if (Math.abs(det) < 1e-14) return null;
  return [[A / det, -(b * i - c * h) / det, (b * f - c * e) / det], [B / det, (a * i - c * g) / det, -(a * f - c * d) / det], [C / det, -(a * h - b * g) / det, (a * e - b * d) / det]];
}
export function applyH(H, [x, y]) {
  const w = H[2][0] * x + H[2][1] * y + H[2][2];
  return [(H[0][0] * x + H[0][1] * y + H[0][2]) / w, (H[1][0] * x + H[1][1] * y + H[1][2]) / w, w];
}
function solve(A, b) {
  const n = b.length;
  const M = A.map((r, i) => [...r, b[i]]);
  for (let c = 0; c < n; c++) {
    let p = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    if (Math.abs(M[p][c]) < 1e-12) return null;
    [M[c], M[p]] = [M[p], M[c]];
    for (let r = 0; r < n; r++) {
      if (r === c) continue;
      const f = M[r][c] / M[c][c];
      for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k];
    }
  }
  return M.map((r, i) => r[n] / r[i]);
}
/** Least-squares homography src -> dst (h33 = 1), Hartley-normalised. */
export function fitHomography(src, dst) {
  if (src.length < 4) return null;
  const Ts = normaliser(src); const Td = normaliser(dst);
  const a = src.map((p) => applyH(Ts, p)); const b = dst.map((p) => applyH(Td, p));
  const AtA = Array.from({ length: 8 }, () => new Array(8).fill(0));
  const Atb = new Array(8).fill(0);
  for (let i = 0; i < a.length; i++) {
    const [x, y] = a[i]; const [u, v] = b[i];
    const rows = [[x, y, 1, 0, 0, 0, -u * x, -u * y, u], [0, 0, 0, x, y, 1, -v * x, -v * y, v]];
    for (const r of rows) {
      for (let j = 0; j < 8; j++) {
        Atb[j] += r[j] * r[8];
        for (let k = 0; k < 8; k++) AtA[j][k] += r[j] * r[k];
      }
    }
  }
  const h = solve(AtA, Atb);
  if (!h) return null;
  const Hn = [[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], 1]];
  const Tdi = inv3(Td);
  if (!Tdi) return null;
  const H = mul(mul(Tdi, Hn), Ts);
  return H.map((r) => r.map((v) => v / H[2][2]));
}

// ------------------------------------------------------- landmark picker
const GROUPS = [['mid', 'Midcourt'], ['left', 'Left end'], ['right', 'Right end']];
const groupOf = (l) => (l.x === 0 ? 'mid' : l.x < 0 ? 'left' : 'right');

/**
 * Landmarks as a grouped list (Midcourt / Left end / Right end). `placed(name)`
 * says whether a landmark has a point; `openGroups` (a Set, kept by the
 * caller) remembers which groups are expanded; the active one always is.
 */
export function landmarkPicker(landmarks, { active, placed, onPick, openGroups, order = null }) {
  const names = order || landmarks.map((l) => l.name);
  const byName = new Map(landmarks.map((l) => [l.name, l]));
  const activeGroup = byName.get(active) ? groupOf(byName.get(active)) : null;
  return el('div', { class: 'lm-list' }, GROUPS.map(([g, title]) => {
    const items = names.map((n) => byName.get(n)).filter((l) => l && groupOf(l) === g);
    if (!items.length) return null;
    const done = items.filter((l) => placed(l.name)).length;
    const det = el('details', { class: 'lm-group', open: openGroups.has(g) || g === activeGroup },
      el('summary', {}, icon('chevron-right', { class: 'lm-caret' }), el('span', {}, title),
        el('span', { class: `lm-count ${done ? 'some' : ''}` }, `${done}/${items.length}`)),
      el('div', { class: 'lm-rows' }, items.map((l) => el('button', {
        type: 'button', class: `lm ${l.name === active ? 'on' : ''} ${placed(l.name) ? 'placed' : ''} ${l.z ? 'rim' : ''}`,
        title: l.label, onclick: () => onPick(l.name),
      }, el('span', { class: 'lm-dot' }), el('span', { class: 'lm-label' }, l.label.replace(/^(Left|Right) /, '').replace(/^./, (c) => c.toUpperCase())),
      l.z ? el('span', { class: 'badge muted' }, 'optional') : null))));
    det.addEventListener('toggle', () => { if (det.open) openGroups.add(g); else openGroups.delete(g); });
    return det;
  }));
}

// ------------------------------------------------------------------ page
export async function openCalibrate(root, vid) {
  let info; let landmarks;
  try {
    [info, landmarks] = await Promise.all([api(`/api/videos/${vid}`), api('/api/landmarks')]);
  } catch (err) {
    root.replaceChildren(el('div', { class: 'empty' }, err.message, el('p', {}, el('a', { href: '#/' }, '← Library'))));
    return () => {};
  }
  const caps = await api('/api/capabilities').catch(() => ({ extract: false }));
  const LM = new Map(landmarks.map((l) => [l.name, l]));
  const floorNames = landmarks.filter((l) => l.z === 0).map((l) => l.name);
  const order = [...floorNames, ...landmarks.filter((l) => l.z !== 0).map((l) => l.name)];
  // Keyframes keep what the automatic calibration found (its homography and
  // score) until a point is edited by hand, which makes them manual.
  function loadKeyframes(cal) {
    return (cal?.keyframes || []).map((k) => ({ frame: k.frame, points: { ...k.points }, source: k.source || 'manual',
      score: k.score ?? null, homography: k.homography || null, rims: k.rims || null }));
  }
  const toManual = (k) => { if (k && k.source === 'auto') { k.source = 'manual'; k.homography = null; k.score = null; } };
  const S = {
    frame: 0,
    keyframes: loadKeyframes(info.calibration),
    active: order[0],
    zoom: 1, panX: 0, panY: 0, img: null, imgFrame: -1, hover: null, drag: null,
    job: null, report: null, openGroups: new Set(),
  };
  if (S.keyframes.length) S.frame = S.keyframes[0].frame;
  let alive = true;

  const image = el('canvas', { class: 'cal-image', tabindex: 0 });
  const loupe = el('canvas', { class: 'loupe hidden', width: 160, height: 160 });
  const diagram = el('canvas', { class: 'cal-diagram' });
  const slider = el('input', { type: 'range', min: 0, max: Math.max(0, info.n_frames - 1), value: S.frame, class: 'frame-slider seek', 'aria-label': 'Frame' });
  const frameLabel = el('span', { class: 'time' });
  const playBtn = el('button', { class: 'play sm', title: 'Play / pause (Space)', 'aria-label': 'Play', onclick: () => setPlaying(!S.playing) }, icon('play'));
  // Plays by stepping through decoded frames (about 8 a second, real-time pace).
  function setPlaying(p) {
    S.playing = p;
    playBtn.replaceChildren(icon(p ? 'pause' : 'play'));
    playBtn.setAttribute('aria-label', p ? 'Pause' : 'Play');
    playBtn.classList.toggle('playing', p);
    if (p) { if (S.frame >= info.n_frames - 1) go(0); stepPlay(); }
  }
  function stepPlay() {
    if (!alive || !S.playing) return;
    const started = performance.now();
    const step = Math.max(1, Math.round((info.fps || 25) / 8));
    if (S.frame + step > info.n_frames - 1) { setPlaying(false); return; }
    go(S.frame + step);
    setTimeout(stepPlay, Math.max(20, 125 - (performance.now() - started)));
  }
  const kfStrip = el('div', { class: 'kf-strip' });
  const status = el('div', { class: 'cal-status' });
  const landmarkList = el('div', { class: 'lm-wrap' });
  const placedCount = el('span', { class: 'section-meta' });
  const jobBox = el('div', { class: 'job' });
  const autoBox = el('div', { class: 'job auto-job' });
  const form = extractForm();

  const meta = [info.width && info.height ? `${info.width}×${info.height}` : '', Number.isFinite(info.fps) ? `${info.fps.toFixed(2)} fps` : '', fmtDuration(info.duration)].filter(Boolean);
  const HELP = 'Pick a landmark on the right (or press Tab), then click it in the picture. Drag points to adjust, right-click to remove. Wheel zooms, Shift-drag pans. Add a keyframe every few seconds when the camera pans; the extractor follows the camera between them.';
  const helpBtn = el('button', { class: 'icon-btn', title: 'How calibration works', 'aria-label': 'How calibration works',
    onclick: (e) => menu(helpBtn, [{ node: el('div', { class: 'menu-note' }, el('b', {}, 'How calibration works'), el('p', {}, HELP),
      el('p', {}, el('kbd', {}, 'Tab'), ' next landmark · ', el('kbd', {}, 'A'), ' add keyframe · ', el('kbd', {}, '['), ' ', el('kbd', {}, ']'), ' step a frame · ', el('kbd', {}, 'Del'), ' remove point')) }],
    { key: 'cal-help', align: 'end', focus: e.detail === 0 }) }, icon('circle-question-mark'));
  root.replaceChildren(el('div', { class: 'calibrate' },
    el('header', { class: 'topbar' },
      brand(),
      el('nav', { class: 'crumbs', 'aria-label': 'Breadcrumb' }, el('a', { href: '#/' }, 'Library'), icon('chevron-right'), el('span', { class: 'muted' }, 'Calibrate'), icon('chevron-right'),
        el('span', { class: 'clip-title', title: info.filename || vid }, info.filename || vid)),
      el('div', { class: 'top-actions' }, meta.map((m) => el('span', { class: 'badge muted' }, m)))),
    el('div', { class: 'cal-body' },
      el('div', { class: 'cal-left' },
        el('div', { class: 'cal-stage' }, image, loupe),
        el('div', { class: 'cal-controls' },
          playBtn,
          el('div', { class: 'tgroup' },
            el('button', { class: 'icon-btn', title: '-1 s', 'aria-label': 'Back 1 second', onclick: () => go(S.frame - Math.round(info.fps)) }, icon('chevrons-left')),
            el('button', { class: 'icon-btn', title: '-1 frame ([)', 'aria-label': 'Previous frame', onclick: () => go(S.frame - 1) }, icon('chevron-left'))),
          slider,
          el('div', { class: 'tgroup' },
            el('button', { class: 'icon-btn', title: '+1 frame (])', 'aria-label': 'Next frame', onclick: () => go(S.frame + 1) }, icon('chevron-right')),
            el('button', { class: 'icon-btn', title: '+1 s', 'aria-label': 'Forward 1 second', onclick: () => go(S.frame + Math.round(info.fps)) }, icon('chevrons-right'))),
          frameLabel),
        el('div', { class: 'cal-toolbar' },
          kfStrip,
          el('span', { class: 'grow' }),
          el('button', { class: 'btn sm', onclick: addKeyframe, title: 'Make this frame a calibration keyframe (A)' }, icon('diamond-plus'), 'Keyframe here'),
          el('button', { class: 'btn sm', onclick: autoFrame, title: 'Find the court lines in this frame automatically' }, icon('scan'), 'Find court here'),
          el('button', { class: 'btn sm', onclick: autoAll, title: 'Find the court automatically in frames sampled through the video' }, icon('wand-sparkles'), 'Whole video'),
          helpBtn),
        autoBox),
      el('aside', { class: 'side cal-side' },
        el('section', { class: 'panel-section' },
          el('div', { class: 'section-title' }, el('h3', {}, 'Court landmarks'), placedCount),
          diagram, status, landmarkList),
        el('section', { class: 'panel-section' },
          el('div', { class: 'section-title' }, el('h3', {}, 'Extract a replay')),
          form, jobBox)))));

  // -------------------------------------------------------------- helpers
  const kf = () => S.keyframes.find((k) => k.frame === S.frame);
  function fitFor(k) {
    if (!k) return null;
    if (k.source === 'auto' && k.homography) {
      const Hi = k.homography; // court -> image
      return { n: Object.keys(k.points).length, H: inv3(Hi), Hi, rms: 0, auto: true, score: k.score };
    }
    const names = Object.keys(k.points).filter((n) => LM.get(n)?.z === 0);
    if (names.length < 4) return { n: names.length };
    const src = names.map((n) => k.points[n]);
    const dst = names.map((n) => [LM.get(n).x, LM.get(n).y]);
    const H = fitHomography(src, dst);
    if (!H) return { n: names.length, problem: 'degenerate' };
    const err = names.map((n, i) => { const p = applyH(H, src[i]); return Math.hypot(p[0] - dst[i][0], p[1] - dst[i][1]); });
    const rms = Math.sqrt(err.reduce((s, e) => s + e * e, 0) / err.length);
    return { n: names.length, H, Hi: inv3(H), rms };
  }

  async function loadFrame() {
    if (S.imgFrame === S.frame) return;
    const want = S.frame;
    const img = new Image();
    img.src = `/api/videos/${vid}/frame/${want}.jpg`;
    try { await img.decode(); } catch { return; }
    if (want !== S.frame) return;
    S.img = img; S.imgFrame = want;
    draw();
  }

  function go(f) {
    S.frame = Math.max(0, Math.min(info.n_frames - 1, Math.round(f)));
    slider.value = S.frame;
    slider.style.setProperty('--pct', `${(100 * S.frame) / Math.max(1, info.n_frames - 1)}%`);
    loadFrame();
    refresh();
  }
  slider.addEventListener('input', () => go(+slider.value));
  slider.style.setProperty('--pct', `${(100 * S.frame) / Math.max(1, info.n_frames - 1)}%`);

  function addKeyframe() {
    if (kf()) return;
    // Start from the nearest keyframe's points so small pans need only nudges.
    const near = [...S.keyframes].sort((a, b) => Math.abs(a.frame - S.frame) - Math.abs(b.frame - S.frame))[0];
    S.keyframes.push({ frame: S.frame, points: near ? { ...near.points } : {}, source: 'manual' });
    S.keyframes.sort((a, b) => a.frame - b.frame);
    if (near) toast('Copied points from the nearest keyframe: drag them onto the lines.', 'info');
    refresh();
  }

  // ----------------------------------------------------------- image view
  const ictx = image.getContext('2d');
  function imgRect() {
    const W = image.clientWidth; const H = image.clientHeight;
    const s = Math.min(W / info.width, H / info.height) * S.zoom;
    return { s, ox: (W - info.width * s) / 2 + S.panX, oy: (H - info.height * s) / 2 + S.panY, W, H };
  }
  const toScreen = ([u, v]) => { const r = imgRect(); return [r.ox + u * r.s, r.oy + v * r.s]; };
  const toImage = (x, y) => { const r = imgRect(); return [(x - r.ox) / r.s, (y - r.oy) / r.s]; };

  function draw() {
    if (!alive) return;
    const dpr = window.devicePixelRatio || 1;
    const W = image.clientWidth; const H = image.clientHeight;
    if (image.width !== W * dpr || image.height !== H * dpr) { image.width = W * dpr; image.height = H * dpr; }
    ictx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ictx.fillStyle = '#05080c';
    ictx.fillRect(0, 0, W, H);
    const r = imgRect();
    if (S.img) ictx.drawImage(S.img, r.ox, r.oy, info.width * r.s, info.height * r.s);
    const k = kf();
    const fit = fitFor(k);
    if (fit && fit.Hi) {
      // Projected court lines over the picture.
      ictx.strokeStyle = fit.auto ? 'rgba(120,200,255,0.95)' : 'rgba(0,255,200,0.85)';
      ictx.lineWidth = 1.5;
      ictx.setLineDash(fit.auto ? [6, 4] : []);
      for (const line of courtLines()) {
        ictx.beginPath();
        const pts = line.closed ? [...line.pts, line.pts[0]] : line.pts;
        let pen = false;
        for (let i = 0; i < pts.length; i++) {
          const a = pts[i]; const b = pts[Math.min(pts.length - 1, i + 1)];
          const steps = i === pts.length - 1 ? 1 : Math.max(1, Math.ceil(Math.hypot(b[0] - a[0], b[1] - a[1]) / 3));
          for (let sidx = 0; sidx < steps; sidx++) {
            const t = sidx / steps;
            const p = applyH(fit.Hi, [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]);
            if (p[2] <= 0) { pen = false; continue; }
            const q = toScreen(p);
            if (!pen) { ictx.moveTo(...q); pen = true; } else ictx.lineTo(...q);
          }
        }
        ictx.stroke();
      }
      ictx.setLineDash([]);
    }
    if (k) {
      for (const [name, uv] of Object.entries(k.points)) {
        const [x, y] = toScreen(uv);
        const active = name === S.active;
        const rim = LM.get(name)?.z !== 0;
        ictx.fillStyle = active ? '#ffe14d' : rim ? '#ff8c1a' : '#00ffc8';
        ictx.strokeStyle = '#000';
        ictx.lineWidth = 1.5;
        ictx.beginPath();
        ictx.arc(x, y, active ? 6 : 4.5, 0, 2 * Math.PI);
        ictx.fill(); ictx.stroke();
        ictx.font = '600 11px Inter, system-ui, sans-serif';
        ictx.fillStyle = 'rgba(0,0,0,0.7)';
        const label = shortName(name);
        const w = ictx.measureText(label).width + 8;
        ictx.fillRect(x + 8, y - 8, w, 16);
        ictx.fillStyle = '#fff';
        ictx.fillText(label, x + 12, y + 4);
      }
    } else {
      ictx.fillStyle = 'rgba(0,0,0,0.6)';
      ictx.fillRect(12, 12, 340, 30);
      ictx.fillStyle = '#fff';
      ictx.font = '600 13px Inter, system-ui, sans-serif';
      ictx.fillText('Not a keyframe. Press “Keyframe here” (A) to calibrate.', 22, 32);
    }
  }
  function shortName(n) {
    return n.replace(/_/g, ' ').replace('lane ', 'lane·').replace('baseline', 'base');
  }

  function drawLoupe(x, y) {
    if (!S.img) return;
    const [u, v] = toImage(x, y);
    const c = loupe.getContext('2d');
    const z = 4; const R = 80;
    c.imageSmoothingEnabled = false;
    c.clearRect(0, 0, 160, 160);
    c.drawImage(S.img, u - R / z, v - R / z, (2 * R) / z, (2 * R) / z, 0, 0, 160, 160);
    c.strokeStyle = '#ffe14d';
    c.beginPath(); c.moveTo(80, 60); c.lineTo(80, 100); c.moveTo(60, 80); c.lineTo(100, 80); c.stroke();
    loupe.style.left = `${Math.min(x + 20, image.clientWidth - 170)}px`;
    loupe.style.top = `${Math.max(0, y - 180)}px`;
    loupe.classList.remove('hidden');
  }

  image.addEventListener('contextmenu', (e) => {
    e.preventDefault();
    const k = kf(); if (!k) return;
    const hit = nearestPoint(e);
    if (hit) { toManual(k); delete k.points[hit]; refresh(); }
  });
  function nearestPoint(e) {
    const k = kf(); if (!k) return null;
    const r = image.getBoundingClientRect();
    const x = e.clientX - r.left; const y = e.clientY - r.top;
    let best = null; let bd = 10;
    for (const [n, uv] of Object.entries(k.points)) { const q = toScreen(uv); const d = Math.hypot(q[0] - x, q[1] - y); if (d < bd) { bd = d; best = n; } }
    return best;
  }
  image.addEventListener('pointerdown', (e) => {
    if (e.button !== 0) return;
    if (S.playing) setPlaying(false);
    image.setPointerCapture(e.pointerId);
    const r = image.getBoundingClientRect();
    const x = e.clientX - r.left; const y = e.clientY - r.top;
    if (e.shiftKey) { S.drag = { pan: true, x, y }; return; }
    let k = kf();
    const hit = nearestPoint(e);
    if (hit) { S.active = hit; S.drag = { point: hit }; refresh(); return; }
    if (!k) { addKeyframe(); k = kf(); }
    const uv = toImage(x, y);
    if (uv[0] < 0 || uv[1] < 0 || uv[0] > info.width || uv[1] > info.height) return;
    toManual(k);
    k.points[S.active] = uv;
    S.drag = { point: S.active };
    // Advance to the next landmark not yet placed on this keyframe.
    const i = order.indexOf(S.active);
    const nxt = [...order.slice(i + 1), ...order.slice(0, i)].find((n) => !(n in k.points));
    S.pendingAdvance = nxt;
    refresh();
  });
  image.addEventListener('pointermove', (e) => {
    const r = image.getBoundingClientRect();
    const x = e.clientX - r.left; const y = e.clientY - r.top;
    if (S.drag?.pan) { S.panX += x - S.drag.x; S.panY += y - S.drag.y; S.drag.x = x; S.drag.y = y; draw(); return; }
    if (S.drag?.point) { toManual(kf()); kf().points[S.drag.point] = toImage(x, y); draw(); }
    drawLoupe(x, y);
  });
  image.addEventListener('pointerup', () => {
    if (S.drag?.point && S.pendingAdvance) { S.active = S.pendingAdvance; }
    S.pendingAdvance = null;
    S.drag = null;
    refresh();
  });
  image.addEventListener('pointerleave', () => loupe.classList.add('hidden'));
  image.addEventListener('wheel', (e) => {
    e.preventDefault();
    const r = image.getBoundingClientRect();
    const x = e.clientX - r.left; const y = e.clientY - r.top;
    const f = Math.exp(-e.deltaY * 0.0015);
    const nz = Math.max(1, Math.min(10, S.zoom * f));
    const k = nz / S.zoom;
    const W = image.clientWidth; const H = image.clientHeight;
    S.panX = x - W / 2 - (x - W / 2 - S.panX) * k;
    S.panY = y - H / 2 - (y - H / 2 - S.panY) * k;
    S.zoom = nz;
    if (S.zoom === 1) { S.panX = 0; S.panY = 0; }
    draw();
  }, { passive: false });

  function onKey(e) {
    if (e.target.matches('input, select, textarea')) return;
    if (e.key === ' ') {
      e.preventDefault();
      if (document.activeElement?.tagName === 'BUTTON') document.activeElement.blur();
      setPlaying(!S.playing);
    } else if (e.key === 'Tab') {
      e.preventDefault();
      const i = order.indexOf(S.active);
      S.active = order[(i + (e.shiftKey ? -1 : 1) + order.length) % order.length];
      refresh();
    } else if (e.key === '[') go(S.frame - 1);
    else if (e.key === ']') go(S.frame + 1);
    else if (e.key.toLowerCase() === 'a') addKeyframe();
    else if (e.key === 'Backspace' || e.key === 'Delete') { const k = kf(); if (k && k.points[S.active]) { toManual(k); delete k.points[S.active]; refresh(); } }
  }
  document.addEventListener('keydown', onKey);

  // -------------------------------------------------------------- diagram
  const dctx = diagram.getContext('2d');
  const D = { pad: 14 };
  function diagramXY(x, y) {
    const W = diagram.clientWidth; const s = (W - 2 * D.pad) / 94;
    return [D.pad + (x + 47) * s, D.pad + 6 + (y + 25) * s, s];
  }
  function drawDiagram() {
    const dpr = window.devicePixelRatio || 1;
    const W = diagram.clientWidth; const H = (W - 2 * D.pad) * (50 / 94) + 2 * D.pad + 6;
    diagram.style.height = `${H}px`;
    diagram.width = W * dpr; diagram.height = H * dpr;
    dctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    dctx.fillStyle = '#c98b4f';
    const [x0, y0, s] = diagramXY(-47, -25);
    dctx.fillRect(x0, y0, 94 * s, 50 * s);
    dctx.strokeStyle = 'rgba(255,255,255,0.9)';
    dctx.lineWidth = 1;
    for (const line of courtLines()) {
      dctx.beginPath();
      (line.closed ? [...line.pts, line.pts[0]] : line.pts).forEach((p, i) => { const q = diagramXY(...p); if (i) dctx.lineTo(q[0], q[1]); else dctx.moveTo(q[0], q[1]); });
      dctx.stroke();
    }
    dctx.fillStyle = 'rgba(255,255,255,0.55)';
    dctx.font = '600 10px Inter, system-ui, sans-serif';
    dctx.fillText('FAR sideline (top of picture)', x0 + 2, y0 - 6);
    const k = kf();
    for (const l of landmarks) {
      const [x, y] = diagramXY(l.x, l.y);
      const placed = k && l.name in k.points;
      const active = l.name === S.active;
      dctx.beginPath();
      dctx.arc(x, y, active ? 7 : 5, 0, 2 * Math.PI);
      dctx.fillStyle = active ? '#ffe14d' : placed ? (l.z ? '#ff8c1a' : '#00c9a7') : 'rgba(255,255,255,0.9)';
      dctx.fill();
      dctx.strokeStyle = '#111';
      dctx.lineWidth = active ? 2 : 1;
      dctx.stroke();
      if (l.z) { dctx.strokeStyle = '#ff6b1a'; dctx.beginPath(); dctx.arc(x, y, 9, 0, 2 * Math.PI); dctx.stroke(); }
    }
  }
  diagram.addEventListener('click', (e) => {
    const r = diagram.getBoundingClientRect();
    const x = e.clientX - r.left; const y = e.clientY - r.top;
    let best = null; let bd = 14;
    for (const l of landmarks) { const q = diagramXY(l.x, l.y); const d = Math.hypot(q[0] - x, q[1] - y); if (d < bd) { bd = d; best = l.name; } }
    if (best) { S.active = best; refresh(); }
  });

  // -------------------------------------------------------------- panels
  function refresh() {
    frameLabel.textContent = `${fmtTime(S.frame / info.fps)} · frame ${S.frame}`;
    const k = kf();
    const fit = fitFor(k);
    const lm = LM.get(S.active);
    let msg;
    if (!k) msg = el('div', { class: 'muted' }, 'This frame is not a keyframe yet.');
    else if (fit?.auto) msg = el('div', { class: fit.score >= 0.6 ? 'ok' : 'warn' }, `Found automatically (score ${fit.score?.toFixed(2) ?? '–'}). Check the dashed lines sit on the court; moving a point makes it a manual keyframe.`);
    else if (!fit || fit.n < 4) msg = el('div', { class: 'warn' }, `${fit ? fit.n : 0} floor landmarks placed — need at least 4 (spread out, not in a line).`);
    else if (!fit.H) msg = el('div', { class: 'warn' }, 'Points are degenerate. Spread them across the court.');
    else msg = el('div', { class: fit.rms < 1.5 ? 'ok' : 'warn' }, `Fit: ${fit.n} points, RMS residual ${fit.rms.toFixed(2)} ft${fit.n < 5 ? ' (add a 5th for an error estimate)' : ''}. Check the green lines sit on the court.`);
    status.replaceChildren(el('div', { class: 'active-lm' }, el('span', { class: 'muted' }, 'Active'), el('b', {}, lm?.label || S.active), lm?.z ? el('small', { class: 'muted' }, 'optional, helps detect shots') : null), msg);
    const placed = k ? Object.keys(k.points).length : 0;
    placedCount.textContent = k ? `${placed} placed` : '';
    landmarkList.replaceChildren(landmarkPicker(landmarks, {
      active: S.active, order, openGroups: S.openGroups, placed: (n) => !!(k && n in k.points), onPick: (n) => { S.active = n; refresh(); },
    }));
    kfStrip.replaceChildren(
      el('span', { class: 'kf-label' }, 'Keyframes'),
      ...S.keyframes.map((kk) => {
        const f = fitFor(kk);
        const ok = f && f.H;
        return el('span', { class: `kf ${kk.frame === S.frame ? 'on' : ''} ${ok ? 'ok' : 'bad'}` },
          el('button', { onclick: () => go(kk.frame), title: f?.auto ? `Found automatically, score ${kk.score}` : ok ? `RMS ${f.rms.toFixed(2)} ft` : 'Needs 4+ floor points' },
            icon(f?.auto ? 'sparkles' : ok ? 'check' : 'ellipsis'), fmtTime(kk.frame / info.fps)),
          el('button', { class: 'x', title: 'Remove keyframe', 'aria-label': 'Remove keyframe', onclick: () => { S.keyframes = S.keyframes.filter((x) => x !== kk); refresh(); } }, icon('x')));
      }),
      ...(S.keyframes.length ? [] : [el('span', { class: 'muted' }, 'none yet')]));
    drawDiagram();
    draw();
  }

  function extractForm() {
    const f = {
      start: el('input', { type: 'number', min: 0, step: 0.1, value: 0 }),
      end: el('input', { type: 'number', min: 0, step: 0.1, value: Number.isFinite(info.duration) && info.duration > 0 ? Math.min(info.duration, 30).toFixed(1) : '', placeholder: 'end of video' }),
      stride: el('select', {}, [1, 2, 3].map((v) => el('option', { value: v }, v === 1 ? 'every frame' : `every ${v} frames`))),
      home: el('input', { value: 'Home' }),
      away: el('input', { value: 'Away' }),
      detector: el('select', {}, ['nano', 'small', 'medium', 'base'].map((v) => el('option', { value: v }, v))),
      attacks: el('select', {}, [['', 'unknown'], ['right', 'right'], ['left', 'left']].map(([v, l]) => el('option', { value: v }, l))),
      auto: el('input', { type: 'checkbox', checked: true }),
    };
    const save = el('button', { class: 'btn', onclick: () => saveCalibration() }, icon('save'), 'Save calibration');
    const run = el('button', { class: 'btn primary', disabled: !caps.extract, title: caps.extract ? '' : caps.extract_detail, onclick: () => startExtract(f) }, icon('play'), 'Save & extract');
    const summary = el('span', { class: 'summary-meta' });
    const sum = () => { summary.textContent = `${f.start.value || 0}–${f.end.value || 'end'} s · ${f.stride.selectedOptions[0]?.textContent || ''} · ${f.detector.value}`; };
    for (const i of Object.values(f)) i.addEventListener('change', sum);
    sum();
    return el('div', { class: 'form compact' },
      el('details', { class: 'settings', open: true },
        el('summary', {}, icon('chevron-right', { class: 'lm-caret' }), el('span', {}, 'Settings'), summary),
        el('div', { class: 'settings-body' },
          el('div', { class: 'grid2' }, el('label', {}, 'Start (s)', f.start), el('label', {}, 'End (s)', f.end)),
          el('div', { class: 'grid2' }, el('label', {}, 'Away name', f.away), el('label', {}, 'Home name', f.home)),
          el('div', { class: 'grid2' }, el('label', {}, 'Sampling', f.stride), el('label', {}, 'Detector', f.detector)),
          el('div', { class: 'grid2' }, el('label', {}, 'Home attacks', f.attacks)),
          el('label', { class: 'check', title: 'Re-find the court after camera cuts and every few seconds; your keyframes still win' }, f.auto, ' Find the court automatically through the clip'))),
      caps.extract ? null : el('div', { class: 'warn' }, caps.extract_detail),
      el('div', { class: 'btn-row' }, save, run));
  }

  async function saveCalibration() {
    try {
      const body = { keyframes: S.keyframes.map((k) => (k.source === 'auto'
        ? { frame: k.frame, points: k.points, source: 'auto', score: k.score, homography: k.homography, rims: k.rims || undefined }
        : { frame: k.frame, points: k.points })) };
      const r = await api(`/api/videos/${vid}/calibration`, { method: 'PUT', json: body });
      S.report = r.report;
      const bad = r.report.filter((x) => !x.ok);
      if (bad.length) toast(`Saved. ${bad.length} keyframe(s) unusable: ${bad.map((b) => `${fmtTime(b.frame / info.fps)} ${b.problem}`).join('; ')}`, 'error', 7000);
      else toast('Calibration saved', 'ok');
      return r.report.some((x) => x.ok);
    } catch (err) { toast(err.message, 'error'); return false; }
  }

  async function startExtract(f) {
    const auto = f.auto.checked;
    if (S.keyframes.length ? !(await saveCalibration()) && !auto : !auto) {
      if (!S.keyframes.length) toast('Calibrate a frame first, or tick “Find the court automatically”', 'error');
      return;
    }
    try {
      const job = await api(`/api/videos/${vid}/extract`, { method: 'POST', json: {
        start: +f.start.value, end: f.end.value === '' ? null : +f.end.value, stride: +f.stride.value,
        home_name: f.home.value, away_name: f.away.value, detector: f.detector.value, home_attacks: f.attacks.value || null,
        auto_calibrate: auto,
      } });
      poll(job.id);
    } catch (err) { toast(err.message, 'error'); }
  }

  async function autoFrame() {
    autoBox.replaceChildren(el('div', { class: 'muted' }, 'Looking for the court lines…'));
    try {
      const k = await api(`/api/videos/${vid}/autocalibrate/${S.frame}`, { method: 'POST' });
      S.keyframes = S.keyframes.filter((x) => x.frame !== k.frame);
      S.keyframes.push({ ...loadKeyframes({ keyframes: [k] })[0] });
      S.keyframes.sort((a, b) => a.frame - b.frame);
      autoBox.replaceChildren();
      toast(`Court found (score ${k.score.toFixed(2)}). Check the dashed lines, then save.`, 'ok');
      refresh();
    } catch (err) { autoBox.replaceChildren(); toast(err.message, 'error', 7000); }
  }
  async function autoAll() {
    if (S.keyframes.some((k) => k.source !== 'auto') && !(await saveCalibration())) return;
    try {
      const job = await api(`/api/videos/${vid}/autocalibrate`, { method: 'POST', json: { every_s: 4 } });
      watchAuto(job.id);
    } catch (err) { toast(err.message, 'error'); }
  }
  async function watchAuto(id) {
    if (!alive) return;
    let job;
    try { job = await api(`/api/jobs/${id}`); } catch { return; }
    autoBox.replaceChildren(
      el('div', { class: 'progress' }, el('div', { class: 'bar', style: { width: `${Math.round(job.progress * 100)}%` } })),
      el('div', { class: job.state === 'error' ? 'warn' : 'muted' }, job.message));
    if (job.state === 'queued' || job.state === 'running') { setTimeout(() => watchAuto(id), 700); return; }
    if (job.state === 'done') {
      const fresh = await api(`/api/videos/${vid}`).catch(() => null);
      if (fresh) { S.keyframes = loadKeyframes(fresh.calibration); if (!kf() && S.keyframes.length) go(S.keyframes[0].frame); }
      toast(job.message, job.result?.found ? 'ok' : 'error', 6000);
      setTimeout(() => autoBox.replaceChildren(), 4000);
      refresh();
    }
  }

  async function poll(id) {
    if (!alive) return;
    let job;
    try { job = await api(`/api/jobs/${id}`); } catch (err) { toast(err.message, 'error'); return; }
    jobBox.replaceChildren(
      el('div', { class: 'progress' }, el('div', { class: 'bar', style: { width: `${Math.round(job.progress * 100)}%` } })),
      el('div', { class: job.state === 'error' ? 'warn' : 'muted' },
        job.state === 'queued' && job.position ? `queued: ${job.position === 1 ? 'next to start' : `#${job.position} in line`}` : `${job.state}: ${job.message}`),
      job.state === 'done' ? el('a', { class: 'btn primary', href: `#/clip/${encodeURIComponent(job.clip_id)}` }, 'Open replay', icon('arrow-right')) : null,
      job.state === 'queued' || job.state === 'running' ? el('button', {
        class: 'btn ghost small', title: 'Stop this extraction',
        onclick: async () => { try { await api(`/api/jobs/${id}`, { method: 'DELETE' }); } catch (err) { toast(err.message, 'error'); } },
      }, job.cancel ? 'Cancelling…' : [icon('x'), 'Cancel']) : null);
    if (job.state === 'queued' || job.state === 'running') setTimeout(() => poll(id), 800);
  }

  const ro = new ResizeObserver(() => { drawDiagram(); draw(); });
  ro.observe(image);
  ro.observe(diagram);
  loadFrame();
  refresh();
  // A calibration job may already be running (it starts after every upload).
  api('/api/jobs?kind=autocalibrate&active=true').then((jobs) => {
    const mine = jobs.find((j) => j.video_id === vid && (j.state === 'queued' || j.state === 'running'));
    if (mine) watchAuto(mine.id);
  }).catch(() => {});
  return () => { alive = false; S.playing = false; ro.disconnect(); document.removeEventListener('keydown', onKey); };
}
