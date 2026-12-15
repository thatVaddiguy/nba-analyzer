// Router + library page.

import { openCalibrate } from './calibrate.js';
import { openLive } from './live.js';
import { openReplay } from './replay.js';
import { api, el, fmtTime, modal, toast } from './util.js';
import { videoPanel } from './videos.js';

const root = document.getElementById('app');
let cleanup = () => {};

async function route() {
  cleanup();
  cleanup = () => {};
  document.querySelectorAll('.modal-wrap').forEach((m) => (m.close ? m.close() : m.remove()));
  const hash = location.hash.replace(/^#\/?/, '');
  const [page, id, extra] = hash.split('/');
  if (page === 'clip' && id) cleanup = (await openReplay(root, decodeURIComponent(id))) || (() => {});
  // #/live, #/live/video/<stored video id>, #/live/youtube/<encoded link>
  else if (page === 'live') cleanup = (await openLive(root, id && extra ? { kind: id, value: decodeURIComponent(extra) } : null)) || (() => {});
  else if (page === 'calibrate' && id) cleanup = (await openCalibrate(root, decodeURIComponent(id))) || (() => {});
  else await library();
}
window.addEventListener('hashchange', route);
route();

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
    grid.append(el('div', { class: 'empty' }, el('p', {}, 'No clips yet.'), el('button', { class: 'btn primary big', onclick: () => demo(0) }, '▶ Generate the demo scrimmage')));
  }
  for (const c of clips) {
    grid.append(el('div', { class: 'card', onclick: () => { location.hash = `#/clip/${encodeURIComponent(c.id)}`; } },
      el('div', { class: 'card-court' }, miniCourt(c)),
      el('div', { class: 'card-body' },
        el('div', { class: 'card-title' }, c.title),
        el('div', { class: 'card-meta' }, `${fmtTime(c.duration)} · ${c.source}${c.has_video ? ' · 🎥 footage' : ''}`),
        el('div', { class: 'card-teams' },
          el('span', { class: 'dot', style: { background: c.away?.colour } }), c.away?.name || 'Away',
          el('span', { class: 'vs' }, 'at'),
          el('span', { class: 'dot', style: { background: c.home?.colour } }), c.home?.name || 'Home')),
      el('button', {
        class: 'icon-btn card-del', title: 'Delete clip',
        onclick: async (e) => {
          e.stopPropagation();
          if (!confirm(`Delete "${c.title}"?`)) return;
          await api(`/api/clips/${encodeURIComponent(c.id)}`, { method: 'DELETE' });
          library();
        },
      }, '🗑')));
  }
  const panel = videoPanel(caps);
  cleanup();
  cleanup = panel.destroy;

  root.replaceChildren(el('div', { class: 'library with-panel' }, el('div', { class: 'lib-main' },
    el('header', { class: 'hero' },
      el('div', {},
        el('h1', {}, el('span', { class: 'logo' }, '◉'), ' court-replay'),
        el('p', {}, 'Turn basketball tracking data or broadcast footage into an interactive replay with live stats: possession, passes, shots, spacing, matchups, speed and distance.')),
      el('div', { class: 'hero-actions' },
        el('button', { class: 'btn primary', onclick: demoDialog }, '✦ Demo scrimmage'),
        el('button', { class: 'btn', onclick: sportvuDialog }, '⇪ SportVU log'),
        el('button', { class: 'btn', onclick: csvDialog }, '⇪ CSV tracking'),
        el('button', { class: 'btn', onclick: () => { const i = document.querySelector('.vp-input'); if (i) { i.focus(); i.scrollIntoView({ block: 'center' }); } }, title: 'Download a YouTube video to analyse' }, '▶ YouTube link'),
        el('button', { class: 'btn', onclick: () => footageDialog(caps) }, '🎥 Broadcast footage'),
        el('a', { class: 'btn live-btn', href: '#/live', title: 'Overlay tracking and stats on a live camera, screen share or stream' }, '● Live overlay'))),
    el('section', { class: 'section' }, el('h2', {}, 'Clips'), grid),
    el('footer', { class: 'foot' }, 'Statistics come from tracking heuristics, not official play-by-play. Bring your own data and footage; you are responsible for its rights.')),
  panel.node));
}

function miniCourt(c) {
  const cv = el('canvas', { width: 188, height: 100 });
  const x = cv.getContext('2d');
  x.fillStyle = '#c98b4f'; x.fillRect(0, 0, 188, 100);
  x.strokeStyle = 'rgba(255,255,255,.85)'; x.lineWidth = 1.5;
  x.strokeRect(1, 1, 186, 98);
  x.beginPath(); x.moveTo(94, 0); x.lineTo(94, 100); x.stroke();
  x.beginPath(); x.arc(94, 50, 12, 0, 2 * Math.PI); x.stroke();
  for (const s of [0, 1]) {
    x.fillStyle = s ? c.home?.colour || '#e4572e' : c.away?.colour || '#2e86de';
    x.globalAlpha = 0.55;
    x.fillRect(s ? 150 : 0, 34, 38, 32);
    x.globalAlpha = 1;
    x.beginPath(); x.arc(s ? 100 : 88, 50, 48, s ? -1.1 : Math.PI - 1.1, s ? 1.1 : Math.PI + 1.1); x.stroke();
  }
  // Scatter a few player dots for flavour.
  let seed = [...c.id].reduce((a, ch) => a + ch.charCodeAt(0), 0);
  const rnd = () => { seed = (seed * 9301 + 49297) % 233280; return seed / 233280; };
  for (let i = 0; i < 10; i++) {
    x.fillStyle = i < 5 ? c.home?.colour || '#e4572e' : c.away?.colour || '#2e86de';
    x.beginPath(); x.arc(40 + rnd() * 108, 15 + rnd() * 70, 4, 0, 2 * Math.PI); x.fill();
    x.strokeStyle = '#fff'; x.lineWidth = 1; x.stroke();
  }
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
    el('label', {}, 'Seed', seed), el('label', {}, 'Length (seconds)', seconds)),
  [el('button', { class: 'btn primary', onclick: () => { close(); demo(+seed.value, +seconds.value); } }, 'Generate')]);
}

function uploadDialog(title, intro, fields, url, extra) {
  const file = el('input', { type: 'file', accept: fields.accept });
  const status = el('div', { class: 'progress hidden' }, el('div', { class: 'bar' }));
  const inputs = fields.inputs.map(([name, label, attrs]) => [name, el('input', { name, ...attrs })]);
  const go = el('button', { class: 'btn primary' }, 'Import');
  const close = modal(title, el('div', { class: 'form' }, el('p', { html: intro }), el('label', {}, 'File', file),
    inputs.map(([name, input], i) => el('label', {}, fields.inputs[i][1], input)), extra || null, status), [go]);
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
