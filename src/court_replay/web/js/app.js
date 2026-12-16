// Router + library page.

import { openCalibrate } from './calibrate.js';
import { openLive } from './live.js';
import { openReplay } from './replay.js';
import { api, brand, el, fmtDuration, icon, menuButton, modal, toast } from './util.js';
import { videoPanel } from './videos.js';

const root = document.getElementById('app');
let cleanup = () => {};

async function route() {
  cleanup();
  cleanup = () => {};
  document.querySelectorAll('.modal-wrap').forEach((m) => (m.close ? m.close() : m.remove()));
  const hash = location.hash.replace(/^#\/?/, '');
  const [page, id, extra] = hash.split('/');
  document.body.dataset.page = page || 'library';
  if (page === 'clip' && id) cleanup = (await openReplay(root, decodeURIComponent(id))) || (() => {});
  // #/live, #/live/video/<stored video id>, #/live/youtube/<encoded link>
  else if (page === 'live') cleanup = (await openLive(root, id && extra ? { kind: id, value: decodeURIComponent(extra) } : null)) || (() => {});
  else if (page === 'calibrate' && id) cleanup = (await openCalibrate(root, decodeURIComponent(id))) || (() => {});
  else await library();
}
window.addEventListener('hashchange', route);
route();

function focusYoutube() {
  const i = document.querySelector('.vp-input');
  if (i) { i.scrollIntoView({ block: 'center', behavior: 'smooth' }); i.focus({ preventScroll: true }); }
  else toast('YouTube downloads are unavailable on this server', 'error');
}

function addFootageItems(caps) {
  return [
    { heading: 'Broadcast footage' },
    { icon: 'tv-minimal-play', label: 'YouTube link', hint: 'Download a game video to analyse', onClick: focusYoutube },
    { icon: 'upload', label: 'Upload broadcast footage', hint: 'MP4 / MOV / WebM, then calibrate', onClick: () => footageDialog(caps) },
    { sep: true },
    { heading: 'Tracking data' },
    { icon: 'database', label: 'SportVU game log', hint: 'NBA 2015-16 movement logs (.json / .7z)', onClick: sportvuDialog },
    { icon: 'file-spreadsheet', label: 'CSV tracking', hint: 'One row per object per frame', onClick: csvDialog },
    { sep: true },
    { icon: 'radio', label: 'Live overlay', hint: 'Camera, screen share or stream', onClick: () => { location.hash = '#/live'; } },
  ];
}

async function library() {
  root.replaceChildren(el('div', { class: 'loading' }, el('div', { class: 'spinner' }), 'Loading…'));
  let clips = []; let caps = { extract: false };
  try {
    [clips, caps] = await Promise.all([api('/api/clips'), api('/api/capabilities')]);
  } catch (err) {
    toast(err.message, 'error');
  }
  const grid = el('div', { class: 'cards' });
  if (!clips.length) {
    grid.classList.add('is-empty');
    grid.append(el('div', { class: 'empty-state' },
      el('div', { class: 'empty-icon' }, icon('film')),
      el('h3', {}, 'No clips yet'),
      el('p', {}, 'Generate the demo scrimmage to explore the replay viewer, or add your own footage or tracking data.'),
      el('div', { class: 'btn-row center' },
        el('button', { class: 'btn primary', onclick: () => demo(Math.floor(Math.random() * 1000)) }, icon('play'), 'Generate the demo scrimmage'),
        menuButton({ label: 'Add footage', iconName: 'plus', cls: 'btn', key: 'add-empty', items: addFootageItems(caps) }))));
  }
  for (const c of clips) grid.append(clipCard(c));
  const panel = videoPanel(caps);
  cleanup();
  cleanup = panel.destroy;

  const hero = el('section', { class: 'hero' },
    el('div', { class: 'hero-copy' },
      el('span', { class: 'eyebrow' }, icon('activity'), 'Basketball replay & tracking analytics'),
      el('h1', {}, 'Every possession,', el('br'), el('span', { class: 'hl' }, 'replayed and measured.')),
      el('p', { class: 'lede' }, 'Turn tracking data or broadcast footage into an interactive replay with live stats: possession, passes, shots, spacing, matchups, speed and distance.'),
      el('div', { class: 'hero-ctas' },
        el('button', { class: 'btn primary lg', onclick: () => demo(Math.floor(Math.random() * 1000)), title: 'Simulate a 2-minute 5-on-5 scrimmage and open it' }, icon('play'), 'Try the demo game'),
        menuButton({ label: 'Add footage', iconName: 'plus', cls: 'btn lg', key: 'add-footage', items: addFootageItems(caps) })),
      el('div', { class: 'hero-links' },
        el('button', { class: 'link-btn', onclick: demoDialog }, icon('settings-2'), 'Demo options'),
        el('a', { class: 'link-btn live-btn', href: '#/live', title: 'Overlay tracking and stats on a live camera, screen share or stream' }, el('span', { class: 'live-dot' }), 'Live overlay'))),
    el('div', { class: 'hero-visual', 'aria-hidden': 'true' }, heroCourt()));

  const features = el('ul', { class: 'features' },
    [['box', '2D & 3D replay', 'Orbit the court, follow the ball, draw and measure.'],
      ['chart-column', 'Stats from tracking', 'Box score, plays, shot chart, spacing and speed.'],
      ['crosshair', 'Broadcast footage', 'Calibrate the court, then detect and track players.'],
      ['radio', 'Live overlay', 'Track a camera, a shared tab or a stream in real time.']]
      .map(([ic, t, d]) => el('li', {}, el('span', { class: 'feature-icon' }, icon(ic)), el('div', {}, el('b', {}, t), el('span', {}, d)))));

  root.replaceChildren(el('div', { class: 'home-page' },
    el('header', { class: 'appbar' }, el('div', { class: 'appbar-inner' }, brand(),
      el('nav', { class: 'appnav' },
        el('a', { class: 'on', href: '#/' }, 'Library'),
        el('a', { href: '#/live' }, 'Live overlay')))),
    el('main', { class: 'home-main' },
      hero,
      features,
      el('div', { class: 'home-grid' },
        el('section', { class: 'lib-main' },
          el('div', { class: 'section-head' },
            el('h2', {}, 'Clips', clips.length ? el('span', { class: 'count' }, clips.length) : null),
            clips.length ? el('button', { class: 'btn ghost sm', onclick: demoDialog }, icon('plus'), 'New demo') : null),
          grid),
        panel.node),
      el('footer', { class: 'foot' }, 'Statistics come from tracking heuristics, not official play-by-play. Bring your own data and footage; you are responsible for its rights.'))));
}

function ago(ts) {
  if (!ts) return '';
  const s = Date.now() / 1000 - ts;
  if (s < 60) return 'just now';
  if (s < 3600) return `${Math.floor(s / 60)} min ago`;
  if (s < 86400) return `${Math.floor(s / 3600)} h ago`;
  if (s < 86400 * 30) return `${Math.floor(s / 86400)} d ago`;
  return new Date(ts * 1000).toLocaleDateString();
}

function sourceLabel(src) {
  const s = (src || '').toLowerCase();
  if (s.includes('synthetic') || s.includes('demo')) return 'Demo';
  if (s.includes('sportvu')) return 'SportVU';
  if (s.includes('csv')) return 'CSV';
  if (s.includes('live')) return 'Live';
  if (s.includes('video') || s.includes('footage') || s.includes('broadcast')) return 'Footage';
  return src ? src.split(/[.:(]/)[0].slice(0, 24) : '';
}

function clipCard(c) {
  const open = () => { location.hash = `#/clip/${encodeURIComponent(c.id)}`; };
  const dur = fmtDuration(c.duration);
  return el('article', { class: 'card', tabindex: 0, role: 'link', 'aria-label': `Open ${c.title}`, onclick: open, onkeydown: (e) => { if (e.key === 'Enter') open(); } },
    el('div', { class: 'card-thumb' }, miniCourt(c),
      el('div', { class: 'card-badges' },
        sourceLabel(c.source) ? el('span', { class: 'badge glass' }, sourceLabel(c.source)) : null,
        c.has_video ? el('span', { class: 'badge glass' }, icon('video'), 'Footage') : null),
      dur ? el('span', { class: 'thumb-dur' }, dur) : null,
      el('span', { class: 'card-play' }, icon('play'))),
    el('div', { class: 'card-body' },
      el('div', { class: 'card-title', title: c.title }, c.title),
      el('div', { class: 'card-teams' },
        el('span', { class: 'team' }, el('span', { class: 'dot', style: { background: c.away?.colour } }), c.away?.name || 'Away'),
        el('span', { class: 'vs' }, 'at'),
        el('span', { class: 'team' }, el('span', { class: 'dot', style: { background: c.home?.colour } }), c.home?.name || 'Home')),
      el('div', { class: 'card-meta', title: c.source }, ago(c.modified))),
    el('button', {
      class: 'icon-btn card-del', title: 'Delete clip', 'aria-label': 'Delete clip',
      onclick: (e) => { e.stopPropagation(); confirmDeleteClip(c); },
    }, icon('trash-2')));
}

function confirmDeleteClip(c) {
  const close = modal('Delete clip?', el('p', {}, `“${c.title}” and its tracking data will be removed from this server.`),
    [el('button', { class: 'btn ghost', onclick: () => close() }, 'Cancel'),
      el('button', { class: 'btn danger', onclick: async () => {
        close();
        try { await api(`/api/clips/${encodeURIComponent(c.id)}`, { method: 'DELETE' }); toast('Clip deleted', 'ok'); library(); } catch (err) { toast(err.message, 'error'); }
      } }, icon('trash-2'), 'Delete')]);
}

// Court thumbnail: hardwood, lines, a few players with short trails.
function miniCourt(c) {
  const W = 320; const H = 180; const dpr = 2;
  const cv = el('canvas', { width: W * dpr, height: H * dpr });
  const x = cv.getContext('2d');
  x.scale(dpr, dpr);
  const home = c.home?.colour || '#e4572e'; const away = c.away?.colour || '#2e86de';
  const g = x.createLinearGradient(0, 0, W, H);
  g.addColorStop(0, '#c8955e'); g.addColorStop(1, '#a8743f');
  x.fillStyle = g; x.fillRect(0, 0, W, H);
  // Court: 94 x 50 ft, inset.
  const s = Math.min((W - 24) / 94, (H - 20) / 50);
  const X = (fx) => W / 2 + fx * s; const Y = (fy) => H / 2 + fy * s;
  x.strokeStyle = 'rgba(255,255,255,.85)'; x.lineWidth = 1.2;
  x.strokeRect(X(-47), Y(-25), 94 * s, 50 * s);
  x.beginPath(); x.moveTo(X(0), Y(-25)); x.lineTo(X(0), Y(25)); x.stroke();
  x.beginPath(); x.arc(X(0), Y(0), 6 * s, 0, 2 * Math.PI); x.stroke();
  for (const side of [-1, 1]) {
    x.fillStyle = side > 0 ? home : away;
    x.globalAlpha = 0.45;
    x.fillRect(side > 0 ? X(28) : X(-47), Y(-8), 19 * s, 16 * s);
    x.globalAlpha = 1;
    x.strokeRect(side > 0 ? X(28) : X(-47), Y(-8), 19 * s, 16 * s);
    x.beginPath(); x.arc(X(side * 41.75), Y(0), 23.75 * s, side > 0 ? Math.PI / 2 + 0.38 : -Math.PI / 2 + 0.38, side > 0 ? 1.5 * Math.PI - 0.38 : Math.PI / 2 - 0.38); x.stroke();
  }
  let seed = [...c.id].reduce((a, ch) => a * 31 + ch.charCodeAt(0), 7) % 233280;
  const rnd = () => { seed = (seed * 9301 + 49297) % 233280; return seed / 233280; };
  for (let i = 0; i < 10; i++) {
    const col = i < 5 ? home : away;
    const px = X(-30 + rnd() * 70); const py = Y(-20 + rnd() * 40);
    const a = rnd() * Math.PI * 2;
    x.strokeStyle = col; x.globalAlpha = 0.55; x.lineWidth = 2.5; x.lineCap = 'round';
    x.beginPath(); x.moveTo(px, py); x.quadraticCurveTo(px - Math.cos(a) * 10, py - Math.sin(a) * 4, px - Math.cos(a) * 18, py - Math.sin(a) * 12); x.stroke();
    x.globalAlpha = 1;
    x.fillStyle = col; x.beginPath(); x.arc(px, py, 4.5, 0, 2 * Math.PI); x.fill();
    x.strokeStyle = '#fff'; x.lineWidth = 1.2; x.stroke();
  }
  return cv;
}

// The hero illustration: a night-mode court with players, trails and a pass.
function heroCourt() {
  const W = 560; const H = 330; const dpr = Math.min(2, window.devicePixelRatio || 1);
  const cv = el('canvas', { width: W * dpr, height: H * dpr, class: 'hero-canvas' });
  const x = cv.getContext('2d');
  x.scale(dpr, dpr);
  const s = (W - 40) / 94;
  const X = (fx) => W / 2 + fx * s; const Y = (fy) => H / 2 + fy * s;
  const bg = x.createRadialGradient(W * 0.6, H * 0.4, 20, W / 2, H / 2, W * 0.7);
  bg.addColorStop(0, '#1b2533'); bg.addColorStop(1, '#0e141c');
  x.fillStyle = bg; x.fillRect(0, 0, W, H);
  x.fillStyle = 'rgba(255,140,26,0.06)'; x.fillRect(X(-47), Y(-25), 94 * s, 50 * s);
  x.strokeStyle = 'rgba(200,215,235,0.35)'; x.lineWidth = 1.2;
  x.strokeRect(X(-47), Y(-25), 94 * s, 50 * s);
  x.beginPath(); x.moveTo(X(0), Y(-25)); x.lineTo(X(0), Y(25)); x.stroke();
  x.beginPath(); x.arc(X(0), Y(0), 6 * s, 0, 2 * Math.PI); x.stroke();
  for (const side of [-1, 1]) {
    x.strokeRect(side > 0 ? X(28) : X(-47), Y(-8), 19 * s, 16 * s);
    x.beginPath(); x.arc(X(side * 28), Y(0), 6 * s, 0, 2 * Math.PI); x.stroke();
    x.beginPath(); x.moveTo(X(side * 47), Y(-22)); x.lineTo(X(side * 33), Y(-22));
    x.arc(X(side * 41.75), Y(0), 23.75 * s, side > 0 ? -Math.PI / 2 - 0.38 : -Math.PI / 2 + 0.38, side > 0 ? Math.PI / 2 + 0.38 : Math.PI / 2 - 0.38, side > 0);
    x.lineTo(X(side * 47), Y(22)); x.stroke();
    x.strokeStyle = '#ff8c1a'; x.beginPath(); x.arc(X(side * 41.75), Y(0), 0.9 * s, 0, 2 * Math.PI); x.stroke();
    x.strokeStyle = 'rgba(200,215,235,0.35)';
  }
  // Offense (orange) attacking right, defense (blue).
  const off = [[30, -3], [22, -17], [24, 15], [38, -19], [40, 12]];
  const def = [[33, -2], [26, -14], [27, 12], [41, -15], [42, 8]];
  // Spacing hull.
  x.fillStyle = 'rgba(255,140,26,0.10)'; x.strokeStyle = 'rgba(255,140,26,0.55)'; x.setLineDash([5, 4]);
  x.beginPath(); [[22, -17], [38, -19], [40, 12], [24, 15]].forEach(([a, b], i) => (i ? x.lineTo(X(a), Y(b)) : x.moveTo(X(a), Y(b)))); x.closePath(); x.fill(); x.stroke();
  x.setLineDash([]);
  // Trails.
  const trails = [[[8, 2], [16, 0], [24, -2], [30, -3]], [[10, -20], [16, -19], [22, -17]], [[12, 20], [18, 18], [24, 15]]];
  for (const t of trails) {
    const g = x.createLinearGradient(X(t[0][0]), Y(t[0][1]), X(t[t.length - 1][0]), Y(t[t.length - 1][1]));
    g.addColorStop(0, 'rgba(255,140,26,0)'); g.addColorStop(1, 'rgba(255,140,26,0.8)');
    x.strokeStyle = g; x.lineWidth = 3; x.lineCap = 'round';
    x.beginPath(); t.forEach(([a, b], i) => (i ? x.lineTo(X(a), Y(b)) : x.moveTo(X(a), Y(b)))); x.stroke();
  }
  // Pass lane.
  x.strokeStyle = '#34d399'; x.lineWidth = 2; x.setLineDash([2, 5]);
  x.beginPath(); x.moveTo(X(30), Y(-3)); x.lineTo(X(40), Y(12)); x.stroke(); x.setLineDash([]);
  const dot = (p, col, ring) => {
    x.shadowColor = col; x.shadowBlur = 12;
    x.fillStyle = col; x.beginPath(); x.arc(X(p[0]), Y(p[1]), 7, 0, 2 * Math.PI); x.fill();
    x.shadowBlur = 0;
    x.strokeStyle = ring || '#fff'; x.lineWidth = 1.6; x.stroke();
  };
  def.forEach((p) => dot(p, '#3b82f6'));
  off.forEach((p, i) => dot(p, '#ff8c1a', i === 0 ? '#ffe14d' : '#fff'));
  // Ball.
  x.fillStyle = '#ffe14d'; x.beginPath(); x.arc(X(31.6), Y(-4.6), 3, 0, 2 * Math.PI); x.fill();
  // Labels.
  x.font = '600 11px InterVariable, Inter, system-ui, sans-serif';
  const tag = (p, text) => {
    const w = x.measureText(text).width + 12;
    x.fillStyle = 'rgba(10,13,18,0.85)'; x.strokeStyle = 'rgba(255,255,255,0.12)';
    x.beginPath(); x.roundRect(X(p[0]) - w / 2, Y(p[1]) - 26, w, 17, 5); x.fill(); x.stroke();
    x.fillStyle = '#e8edf3'; x.textAlign = 'center'; x.fillText(text, X(p[0]), Y(p[1]) - 14);
  };
  tag(off[0], '#7 · 14.2 mph');
  tag(off[4], 'open · 7.8 ft');
  return cv;
}

async function demo(seed, seconds = 120) {
  const close = modal('Generating', el('div', { class: 'loading inline' }, el('div', { class: 'spinner' }), 'Simulating a scrimmage…'));
  try {
    const r = await api('/api/demo', { method: 'POST', json: { seed, seconds } });
    close();
    location.hash = `#/clip/${encodeURIComponent(r.id)}`;
  } catch (err) { close(); toast(err.message, 'error'); }
}

function demoDialog() {
  const seed = el('input', { type: 'number', value: Math.floor(Math.random() * 1000), min: 0 });
  const seconds = el('input', { type: 'number', value: 120, min: 10, max: 900 });
  const close = modal('Demo scrimmage', el('div', { class: 'form' },
    el('p', {}, 'A deterministic 5-on-5 simulation: dribbles, passes, steals, jump shots, layups, rebounds and transition. No download needed.'),
    el('div', { class: 'grid2' }, el('label', {}, 'Seed', seed), el('label', {}, 'Length (seconds)', seconds))),
  [el('button', { class: 'btn ghost', onclick: () => close() }, 'Cancel'),
    el('button', { class: 'btn primary', onclick: () => { close(); demo(+seed.value, +seconds.value); } }, icon('play'), 'Generate')]);
}

function uploadDialog(title, intro, fields, url, extra) {
  const file = el('input', { type: 'file', accept: fields.accept, class: 'file-input' });
  const status = el('div', { class: 'progress hidden' }, el('div', { class: 'bar' }));
  const inputs = fields.inputs.map(([name, label, attrs]) => [name, el('input', { name, ...attrs })]);
  const go = el('button', { class: 'btn primary' }, icon('upload'), 'Import');
  const close = modal(title, el('div', { class: 'form' }, el('p', { html: intro }), el('label', {}, 'File', file),
    inputs.length ? el('div', { class: 'grid2' }, inputs.map(([name, input], i) => el('label', {}, fields.inputs[i][1], input))) : null, extra || null, status),
  [el('button', { class: 'btn ghost', onclick: () => close() }, 'Cancel'), go]);
  go.addEventListener('click', () => {
    if (!file.files[0]) { toast('Choose a file first', 'error'); return; }
    const fd = new FormData();
    fd.append('file', file.files[0]);
    for (const [name, input] of inputs) if (input.value !== '') fd.append(name, input.value);
    const xhr = new XMLHttpRequest();
    xhr.open('POST', url);
    status.classList.remove('hidden');
    go.disabled = true;
    xhr.upload.onprogress = (e) => { if (e.lengthComputable) status.firstChild.style.width = `${(100 * e.loaded) / e.total}%`; };
    xhr.onload = () => {
      go.disabled = false;
      let body = {};
      try { body = JSON.parse(xhr.responseText); } catch { /* ignore */ }
      if (xhr.status >= 300) { toast(body.detail || xhr.statusText, 'error'); status.classList.add('hidden'); return; }
      close();
      fields.done(body);
    };
    xhr.onerror = () => { go.disabled = false; toast('Upload failed', 'error'); };
    xhr.send(fd);
  });
}

function sportvuDialog() {
  uploadDialog('Import a SportVU game log',
    'The open 2015-16 NBA SportVU movement logs (<code>.json</code> or the <code>.7z</code> archive). Coordinates are feet; the ball carries its height.',
    {
      accept: '.json,.7z,.zip',
      inputs: [['period', 'Quarter (blank = from tip-off)', { type: 'number', min: 1, max: 8 }], ['start', 'Start (seconds into the period)', { type: 'number', value: 0, min: 0 }], ['end', 'End (seconds)', { type: 'number', value: 120, min: 1 }]],
      done: (r) => { location.hash = `#/clip/${encodeURIComponent(r.id)}`; },
    }, '/api/import/sportvu');
}

function csvDialog() {
  uploadDialog('Import CSV tracking',
    'Long format, one row per object per frame: <code>frame</code> (or <code>t</code>), <code>track_id</code>, <code>role</code> (home/away/referee/ball), <code>x</code>, <code>y</code>, optional <code>z</code>, <code>name</code>, <code>number</code>.',
    {
      accept: '.csv',
      inputs: [['fps', 'Frames per second', { type: 'number', value: 25, min: 1 }], ['units', 'Units (ft or m)', { value: 'ft' }], ['origin', 'Origin (center or corner)', { value: 'center' }]],
      done: (r) => { location.hash = `#/clip/${encodeURIComponent(r.id)}`; },
    }, '/api/import/csv');
}

function footageDialog(caps) {
  const note = caps.extract ? null : el('div', { class: 'warn' }, `Heads up: ${caps.extract_detail || 'extraction is unavailable in this image.'} You can still upload and calibrate.`);
  uploadDialog('Upload broadcast footage',
    'Use a continuous main-camera wide shot (MP4/MOV/WebM). Next you will click a few court landmarks so the app can map the picture onto the court, then players and the ball are detected and tracked.',
    { accept: 'video/*', inputs: [], done: (r) => { location.hash = `#/calibrate/${encodeURIComponent(r.id)}`; } },
    '/api/videos', note);
}
