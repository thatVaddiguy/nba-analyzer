// The replay page: court canvas, scorebug, timeline, side panels, video sync.

import { View, COURT, isThree } from './court.js';
import { ClipModel, mph } from './model.js';
import { liveStats, render, snapshot, teamColour } from './render.js';
import { api, brand, el, fmtClock, fmtTime, icon, menu, menuButton, modal, reanchorMenu, rgba, tip, toast } from './util.js';

const SPEEDS = [0.1, 0.25, 0.5, 1, 1.5, 2, 4, 8];
const LAYER_DEFAULTS = {
  trails: true, labels: 'speed', control: false, hull: false, lanes: false, guards: false,
  heat: 'off', hud: true, shots: true, follow: false,
};
const LABEL_MODES = ['speed', 'name', 'dist', 'off'];
const HEAT_MODES = ['off', 'home', 'away', 'ball', 'player'];

export async function openReplay(root, clipId) {
  root.replaceChildren(el('div', { class: 'loading' }, el('div', { class: 'spinner' }), 'Loading clip…'));
  let info; let buf;
  try {
    [info, buf] = await Promise.all([api(`/api/clips/${clipId}`), api(`/api/clips/${clipId}/frames.bin`)]);
  } catch (err) {
    root.replaceChildren(el('div', { class: 'empty' }, `Could not load clip: ${err.message}`, el('p', {}, el('a', { href: '#/' }, '← Back to library'))));
    return () => {};
  }
  let model = new ClipModel(info, buf);
  const saved = JSON.parse(localStorage.getItem('cr.layers') || '{}');
  const S = {
    t: 0, playing: false, speed: 1, loop: null, selected: null, hover: null, focus: false,
    layers: { ...LAYER_DEFAULTS, ...saved }, theme: localStorage.getItem('cr.theme') || 'hardwood',
    tool: null, drawings: [], measure: null, layout: info.video ? 'split' : 'court',
    eventFilter: new Set(['shot', 'turnover', 'rebound', 'pass']), tab: 'box', boxSort: ['pts', -1],
    shotFilter: 'all', trailSeconds: 2,
  };
  const view = new View();
  view.mode = localStorage.getItem('cr.mode') || '2d';
  let alive = true;
  let recorder = null;
  let recBtn;

  // ------------------------------------------------------------- layout
  const canvas = el('canvas', { class: 'court-canvas', tabindex: 0 });
  const tooltip = el('div', { class: 'tooltip hidden' });
  const hud = el('div', { class: 'hud' });
  const toolHint = el('div', { class: 'tool-hint hidden' });
  const stage = el('div', { class: 'stage' }, canvas, hud, tooltip, toolHint, viewButtons());
  const videoPane = info.video ? buildVideoPane() : null;
  const stageWrap = el('div', { class: `stage-wrap layout-${S.layout}` }, stage, videoPane ? videoPane.root : null);
  const scorebug = el('div', { class: 'scorebug' });
  const timeline = el('canvas', { class: 'timeline' });
  const timeTip = el('div', { class: 'tooltip hidden' });
  const controls = el('div', { class: 'controls' });
  const side = el('aside', { class: 'side' });
  const header = el('header', { class: 'topbar' },
    brand(),
    el('nav', { class: 'crumbs', 'aria-label': 'Breadcrumb' }, el('a', { href: '#/' }, 'Library'), icon('chevron-right'),
      el('span', { class: 'clip-title', title: info.source }, info.title)),
    el('div', { class: 'top-actions' },
      recordButton(),
      menuButton({ label: 'Export', iconName: 'download', cls: 'btn ghost sm', key: 'export', align: 'end', items: [
        { icon: 'image-down', label: 'Court as PNG', hint: 'The current frame, as drawn', onClick: () => snapshotPng() },
        { icon: 'file-spreadsheet', label: 'Tracking CSV', hint: 'Positions for every frame', onClick: () => { el('a', { href: `/api/clips/${clipId}/export.csv`, download: '' }).click(); } },
      ] }),
      el('button', { class: 'icon-btn', onclick: showHelp, title: 'Keyboard shortcuts (?)', 'aria-label': 'Keyboard shortcuts' }, icon('keyboard'))));
  const main = el('div', { class: 'replay' },
    header,
    el('div', { class: 'replay-body' },
      el('div', { class: 'replay-main' }, scorebug, stageWrap,
        el('div', { class: 'deck' }, el('div', { class: 'timeline-wrap' }, timeline, timeTip), controls)),
      side));
  root.replaceChildren(main);

  // ------------------------------------------------------------ sizing
  const ctx = canvas.getContext('2d');
  const tctx = timeline.getContext('2d');
  const ro = new ResizeObserver(() => resize());
  ro.observe(stage);
  ro.observe(timeline);
  function resize() {
    const dpr = window.devicePixelRatio || 1;
    const r = stage.getBoundingClientRect();
    canvas.width = Math.max(1, Math.round(r.width * dpr));
    canvas.height = Math.max(1, Math.round(r.height * dpr));
    canvas.style.width = `${r.width}px`;
    canvas.style.height = `${r.height}px`;
    view.resize(r.width, r.height, dpr);
    const tr = timeline.getBoundingClientRect();
    timeline.width = Math.round(tr.width * dpr);
    timeline.height = Math.round(tr.height * dpr);
    dirtyTimeline = true;
  }

  // ------------------------------------------------------------ playback
  let last = performance.now();
  let dirtyTimeline = true;
  let lastFrame = -1;
  let snap = null;
  let followTarget = [0, 0];
  function tick(now) {
    if (!alive) return;
    const dt = Math.min(0.1, (now - last) / 1000);
    last = now;
    if (S.playing) {
      S.t += dt * S.speed;
      const [a, b] = S.loop ? [S.loop[0] / model.fps, S.loop[1] / model.fps] : [0, model.duration];
      if (S.t >= b - 1 / model.fps) {
        if (S.loop) S.t = a;
        else { S.t = Math.max(0, model.duration - 1 / model.fps); setPlaying(false); }
        if (recorder && recorder.state === 'recording' && S.loop) stopRecording();
      }
    }
    const ft = Math.min(model.F - 1, Math.max(0, S.t * model.fps));
    snap = snapshot(model, ft);
    if (S.layers.follow && snap.ball) {
      followTarget[0] += (snap.ball.x - followTarget[0]) * 0.08;
      followTarget[1] += (snap.ball.y * 0.5 - followTarget[1]) * 0.08;
      view.target = [followTarget[0], followTarget[1], 0];
      if (view.mode === '2d' && view.zoom < 1.6) view.zoom = 1.6;
    } else if (view.target[0] !== 0 || view.target[1] !== 0) {
      followTarget = [0, 0];
      view.target = [0, 0, 0];
    }
    ctx.setTransform(view.dpr, 0, 0, view.dpr, 0, 0);
    render(ctx, view, model, S, snap);
    if (S.layers.hud) drawHud(); else hud.classList.add('hidden');
    if (snap.f !== lastFrame) {
      lastFrame = snap.f;
      if (timeEl) timeEl.textContent = `${fmtTime(S.t)} / ${fmtTime(model.duration)}`;
      updateScorebug();
      updateLivePanel();
      highlightEvent();
      dirtyTimeline = true;
    }
    if (dirtyTimeline) { drawTimeline(); dirtyTimeline = false; }
    if (videoPane) videoPane.sync();
    requestAnimationFrame(tick);
  }

  function setPlaying(p) {
    S.playing = p;
    if (p && S.t >= model.duration - 2 / model.fps) S.t = S.loop ? S.loop[0] / model.fps : 0;
    renderControls();
  }
  function seek(t) {
    S.t = Math.max(0, Math.min(model.duration - 1 / model.fps, t));
    if (videoPane) videoPane.seekNow();
  }
  const seekFrame = (f) => seek(f / model.fps);
  const frameNow = () => Math.min(model.F - 1, Math.floor(S.t * model.fps));

  // -------------------------------------------------------------- scorebug
  function updateScorebug() {
    const f = frameNow();
    const c = model.clockAt(f);
    const hs = model.score.home[f]; const as = model.score.away[f];
    const known = model.possCount.home[f] + model.possCount.away[f];
    const hp = known ? Math.round((100 * model.possCount.home[f]) / known) : null;
    const poss = model.possession[f];
    const team = (t, score, pct, passes, has) => el('div', { class: `sb-team ${t}`, style: { '--team': model.info[t].colour } },
      el('div', { class: 'sb-swatch' }),
      el('div', { class: 'sb-name' }, model.info[t].abbreviation || model.info[t].name,
        el('small', {}, `${pct === null ? '–' : pct}% poss · ${passes} passes`)),
      el('div', { class: `sb-score ${has ? 'has-ball' : ''}` }, score, has ? el('span', { class: 'sb-ball', title: 'In possession' }, '●') : null));
    const period = c && c.period ? `Q${c.period}` : '';
    const game = c && Number.isFinite(c.game) ? fmtClock(c.game) : fmtTime(S.t);
    const shot = c && Number.isFinite(c.shot) ? c.shot : null;
    scorebug.replaceChildren(
      team('away', as, hp === null ? null : 100 - hp, model.passes.away[f], poss === 2),
      el('div', { class: 'sb-mid' },
        el('div', { class: 'sb-clock' }, period ? el('span', { class: 'sb-period' }, period) : null, game),
        shot !== null ? el('div', { class: `sb-shot ${shot <= 5 ? 'low' : ''}` }, `shot ${shot.toFixed(shot < 10 ? 1 : 0)}`) : el('div', { class: 'sb-shot muted' }, 'tracking-derived score')),
      team('home', hs, hp, model.passes.home[f], poss === 1));
  }

  function drawHud() {
    const s = liveStats(model, snap);
    const rows = [];
    if (s.handler) rows.push(['Ball', `${s.handler}`]);
    if (s.handlerSpeed !== undefined && s.handlerSpeed !== null) rows.push(['Handler speed', `${s.handlerSpeed.toFixed(1)} mph`]);
    if (s.handlerSpace !== undefined && s.handlerSpace !== null) rows.push(['Nearest defender', `${s.handlerSpace.toFixed(1)} ft`]);
    if (s.rimDist !== undefined) rows.push(['To rim', `${s.rimDist.toFixed(1)} ft`]);
    if (s.spacing) rows.push(['Offense spacing', `${Math.round(s.spacing)} ft²`]);
    if (s.paint !== undefined) rows.push(['In the paint', `${s.paint}`]);
    if (s.ballZ !== undefined) rows.push(['Ball height', `${s.ballZ.toFixed(1)} ft`]);
    if (snap.control !== undefined && snap.control !== null) rows.push(['Space (home)', `${Math.round(snap.control * 100)}%`]);
    hud.classList.toggle('hidden', rows.length === 0);
    const html = rows.map(([k, v]) => `<div><span>${k}</span><b>${v}</b></div>`).join('');
    if (hud._html !== html) { hud.innerHTML = html; hud._html = html; }
  }

  // -------------------------------------------------------------- controls
  function persist() { localStorage.setItem('cr.layers', JSON.stringify(S.layers)); }
  const TOGGLES = [
    ['trails', 'Trails', 'T', 'Movement trails'], ['control', 'Space control', 'C', 'Nearest-player space control'],
    ['hull', 'Spacing', 'S', 'Offense convex hull and area'], ['lanes', 'Pass lanes', 'P', 'Passing lanes from the ball handler'],
    ['guards', 'Matchups', 'G', 'Nearest defender to each attacker'], ['shots', 'Shots', null, 'Shot overlays'],
    ['hud', 'HUD', 'I', 'Live numbers'], ['follow', 'Follow ball', 'F', 'Camera follows the ball'],
  ];
  function layerItems() {
    const toggle = (key) => () => { S.layers[key] = !S.layers[key]; persist(); renderControls(); };
    return [
      { heading: 'Overlays' },
      ...TOGGLES.map(([key, label, kbd, hint]) => ({ label, title: hint, kbd, checked: !!S.layers[key], onClick: toggle(key) })),
      { sep: true },
      { label: 'Labels', kbd: 'L', value: S.layers.labels, options: LABEL_MODES.map((m) => [m, m]), onPick: (v) => { S.layers.labels = v; persist(); renderControls(); } },
      { label: 'Heatmap', kbd: 'H', value: S.layers.heat, options: HEAT_MODES.map((m) => [m, m]), onPick: (v) => { S.layers.heat = v; S._heatKey = null; persist(); renderControls(); } },
      { label: 'Court theme', value: S.theme, options: ['hardwood', 'night', 'chalk'].map((t) => [t, t]), onPick: (v) => { S.theme = v; localStorage.setItem('cr.theme', S.theme); } },
    ];
  }
  let timeEl = null;
  function renderControls() {
    const sp = el('select', { class: 'speed', title: 'Playback speed (↑/↓)', 'aria-label': 'Playback speed', onchange: (e) => { S.speed = +e.target.value; } },
      SPEEDS.map((v) => el('option', { value: v, selected: v === S.speed }, `${v}×`)));
    const ib = (ic, title, onclick, extra) => el('button', { class: 'icon-btn', title, 'aria-label': title, onclick }, icon(ic), extra || null);
    const nOn = TOGGLES.filter(([k]) => S.layers[k]).length + (S.layers.heat !== 'off' ? 1 : 0) + (S.layers.labels !== 'off' ? 1 : 0);
    const layersBtn = el('button', { class: 'btn sm has-menu', title: 'Layers: trails, labels, spacing, heatmap…', 'aria-haspopup': 'menu',
      onclick: (e) => menu(layersBtn, layerItems, { key: 'layers', align: 'end', focus: e.detail === 0 }) },
    icon('layers'), el('span', {}, 'Layers'), el('span', { class: 'count' }, nOn), icon('chevron-down', { class: 'caret' }));
    timeEl = el('span', { class: 'time' }, `${fmtTime(S.t)} / ${fmtTime(model.duration)}`);
    controls.replaceChildren(
      el('div', { class: 'transport' },
        el('div', { class: 'tgroup' },
          ib('skip-back', 'Previous event ([)', () => jumpEvent(-1)),
          ib('rotate-ccw', 'Back 5 s (←)', () => seek(S.t - 5), el('span', { class: 'ib-num' }, '5')),
          ib('chevron-left', 'Previous frame (,)', () => seek(S.t - 1 / model.fps)),
          el('button', { class: `play ${S.playing ? 'playing' : ''}`, title: 'Play / pause (Space)', 'aria-label': S.playing ? 'Pause' : 'Play', onclick: () => setPlaying(!S.playing) }, icon(S.playing ? 'pause' : 'play')),
          ib('chevron-right', 'Next frame (.)', () => seek(S.t + 1 / model.fps)),
          ib('rotate-cw', 'Forward 5 s (→)', () => seek(S.t + 5), el('span', { class: 'ib-num' }, '5')),
          ib('skip-forward', 'Next event (])', () => jumpEvent(1))),
        timeEl,
        sp,
        S.loop ? el('button', { class: 'pill on', title: 'Clear loop (double-click the timeline)', onclick: () => { S.loop = null; S._heatKey = null; renderControls(); dirtyTimeline = true; } },
          icon('repeat'), `${fmtTime(S.loop[0] / model.fps)}–${fmtTime(S.loop[1] / model.fps)}`, icon('x')) : null,
        el('span', { class: 'grow' }),
        el('div', { class: 'tools' },
          el('button', { class: `btn sm ${S.tool === 'draw' ? 'on' : ''}`, 'aria-pressed': String(S.tool === 'draw'), title: 'Draw on the court (D). X clears.', onclick: () => setTool('draw') }, icon('pencil'), 'Draw'),
          el('button', { class: `btn sm ${S.tool === 'measure' ? 'on' : ''}`, 'aria-pressed': String(S.tool === 'measure'), title: 'Measure a distance (M)', onclick: () => setTool('measure') }, icon('ruler'), 'Measure'),
          S.drawings.length ? el('button', { class: 'icon-btn', title: 'Clear ink (X)', 'aria-label': 'Clear ink', onclick: () => { S.drawings = []; renderControls(); } }, icon('eraser')) : null),
        el('span', { class: 'vsep' }),
        layersBtn));
    reanchorMenu('layers', layersBtn);
  }

  function setTool(t) {
    S.tool = S.tool === t ? null : t;
    S.measure = null;
    toolHint.textContent = S.tool === 'draw' ? 'Drawing: drag on the court. Hold Shift for an arrow. Esc to stop.' :
      S.tool === 'measure' ? 'Measuring: drag between two points. Esc to stop.' : '';
    toolHint.classList.toggle('hidden', !S.tool);
    canvas.style.cursor = S.tool ? 'crosshair' : 'default';
    renderControls();
  }

  function viewButtons() {
    const wrap = el('div', { class: 'view-buttons' });
    const draw = () => wrap.replaceChildren(...[
      el('div', { class: 'segmented' },
        el('button', { class: view.mode === '2d' ? 'on' : '', onclick: () => setMode('2d'), title: 'Top-down (V)' }, '2D'),
        el('button', { class: view.mode === '3d' ? 'on' : '', onclick: () => setMode('3d'), title: 'Broadcast-style 3D, drag to orbit (V)' }, '3D')),
      el('button', { class: 'icon-btn glass', onclick: () => view.reset(), title: 'Reset camera (double-click)', 'aria-label': 'Reset camera' }, icon('locate-fixed')),
      info.video ? el('button', { class: 'btn sm glass', title: 'Court / split / video', onclick: cycleLayout }, icon('columns-2'), 'Video') : null].filter(Boolean));
    const setMode = (m) => { view.mode = m; localStorage.setItem('cr.mode', m); view.reset(); draw(); };
    viewButtons.redraw = draw;
    draw();
    return wrap;
  }
  function cycleLayout() {
    const order = ['split', 'court', 'video'];
    S.layout = order[(order.indexOf(S.layout) + 1) % order.length];
    stageWrap.className = `stage-wrap layout-${S.layout}`;
  }

  // ------------------------------------------------------------ interaction
  let drag = null;
  canvas.addEventListener('contextmenu', (e) => e.preventDefault());
  canvas.addEventListener('pointerdown', (e) => {
    canvas.focus();
    canvas.setPointerCapture(e.pointerId);
    const [x, y] = local(e);
    drag = { x, y, sx: x, sy: y, button: e.button, shift: e.shiftKey, moved: false, yaw: view.yaw, pitch: view.pitch };
    if (S.tool === 'draw') {
      const p = view.unproject(x, y);
      if (p) S.drawings.push({ pts: [p], arrow: e.shiftKey });
    } else if (S.tool === 'measure') {
      const p = view.unproject(x, y);
      if (p) S.measure = { a: p, b: p };
    }
  });
  canvas.addEventListener('pointermove', (e) => {
    const [x, y] = local(e);
    if (drag) {
      const dx = x - drag.x; const dy = y - drag.y;
      if (Math.hypot(x - drag.sx, y - drag.sy) > 3) drag.moved = true;
      if (S.tool === 'draw') {
        const p = view.unproject(x, y);
        const d = S.drawings[S.drawings.length - 1];
        if (p && d) d.pts.push(p);
      } else if (S.tool === 'measure') {
        const p = view.unproject(x, y);
        if (p && S.measure) S.measure.b = p;
      } else if (view.mode === '3d' && drag.button === 0 && !drag.shift) {
        view.yaw = drag.yaw - (x - drag.sx) * 0.008;
        view.pitch = Math.max(0.12, Math.min(1.5, drag.pitch + (y - drag.sy) * 0.006));
      } else {
        view.panX += dx; view.panY += dy;
      }
      drag.x = x; drag.y = y;
      return;
    }
    hoverAt(x, y);
  });
  canvas.addEventListener('pointerup', (e) => {
    const [x, y] = local(e);
    if (drag && !drag.moved && !S.tool) selectAt(x, y);
    if (S.tool === 'draw') renderControls();
    drag = null;
  });
  canvas.addEventListener('pointerleave', () => tooltip.classList.add('hidden'));
  canvas.addEventListener('dblclick', () => { if (!S.tool) view.reset(); });
  canvas.addEventListener('wheel', (e) => {
    e.preventDefault();
    const [x, y] = local(e);
    const f = Math.exp(-e.deltaY * 0.0015);
    if (view.mode === '3d' && !e.ctrlKey) view.dist = Math.max(25, Math.min(220, view.dist / f));
    else view.zoomAt(x, y, f);
  }, { passive: false });

  function local(e) {
    const r = canvas.getBoundingClientRect();
    return [e.clientX - r.left, e.clientY - r.top];
  }
  function pick(x, y) {
    if (!snap || !snap.screen) return null;
    let best = null; let bd = Infinity;
    for (const s of snap.screen) {
      const d = Math.hypot(s.x - x, s.y - y);
      if (d < s.r + 6 && d < bd) { bd = d; best = s; }
    }
    return best;
  }
  function selectAt(x, y) {
    const hit = pick(x, y);
    select(hit ? hit.k : null);
  }
  function select(k) {
    S.selected = k;
    S._heatKey = null;
    if (k !== null && S.tab !== 'player') S.tab = 'player';
    renderSide();
  }
  function hoverAt(x, y) {
    const hit = pick(x, y);
    if (!hit) { tooltip.classList.add('hidden'); canvas.style.cursor = S.tool ? 'crosshair' : view.mode === '3d' ? 'grab' : 'default'; return; }
    canvas.style.cursor = 'pointer';
    const k = hit.k;
    const it = snap.items.find((i) => i.k === k);
    const t = model.tracks[k];
    const team = model.teamOf(k);
    const b = model.box.get(t.track_id);
    let near = '';
    if (team) {
      const opp = snap.items.filter((i) => i.observed && i.role && i.role !== team && (i.role === 'home' || i.role === 'away'));
      let bd = Infinity;
      for (const o of opp) bd = Math.min(bd, Math.hypot(o.x - it.x, o.y - it.y));
      if (Number.isFinite(bd)) near = `<div>Nearest opponent <b>${bd.toFixed(1)} ft</b></div>`;
    }
    tooltip.innerHTML = `<div class="tt-head" style="--team:${teamColour(model, team)}">${t.number ? `#${t.number} ` : ''}${model.label(k)}<small>${team || t.role}${t.position ? ` · ${t.position}` : ''}</small></div>
      <div>Speed <b>${Number.isFinite(it.speed) ? `${mph(it.speed).toFixed(1)} mph` : '–'}</b></div>
      <div>Distance so far <b>${Math.round(model.dist(snap.f, k))} ft</b></div>${near}
      ${b ? `<div>Clip: <b>${b.pts} pts · ${b.fgm}/${b.fga} FG · ${b.passes} passes</b></div>` : ''}
      ${it.observed ? '' : '<div class="muted">Position carried (not observed)</div>'}`;
    tooltip.style.left = `${Math.min(x + 16, view.w - 230)}px`;
    tooltip.style.top = `${Math.min(y + 16, view.h - 130)}px`;
    tooltip.classList.remove('hidden');
  }

  function onKey(e) {
    if (e.target.matches('input, select, textarea')) return;
    const k = e.key;
    const handled = () => e.preventDefault();
    if (k === ' ') { handled(); if (document.activeElement?.tagName === 'BUTTON') document.activeElement.blur(); setPlaying(!S.playing); } else if (k === 'ArrowLeft') { handled(); seek(S.t - (e.shiftKey ? 1 : 5)); } else if (k === 'ArrowRight') { handled(); seek(S.t + (e.shiftKey ? 1 : 5)); } else if (k === ',') seek(S.t - 1 / model.fps);
    else if (k === '.') seek(S.t + 1 / model.fps);
    else if (k === 'ArrowUp') { handled(); S.speed = SPEEDS[Math.min(SPEEDS.length - 1, SPEEDS.indexOf(S.speed) + 1)]; renderControls(); } else if (k === 'ArrowDown') { handled(); S.speed = SPEEDS[Math.max(0, SPEEDS.indexOf(S.speed) - 1)]; renderControls(); } else if (k === 'Home') seek(0);
    else if (k === 'End') seek(model.duration);
    else if (k === '[') jumpEvent(-1);
    else if (k === ']') jumpEvent(1);
    else if (k === 'Escape') { if (S.tool) setTool(S.tool); else select(null); } else if (k === '?') showHelp();
    else {
      const map = { t: 'trails', c: 'control', s: 'hull', p: 'lanes', g: 'guards', i: 'hud', f: 'follow' };
      const lk = k.toLowerCase();
      if (map[lk]) { S.layers[map[lk]] = !S.layers[map[lk]]; persist(); renderControls(); } else if (lk === 'l') { S.layers.labels = LABEL_MODES[(LABEL_MODES.indexOf(S.layers.labels) + 1) % LABEL_MODES.length]; persist(); renderControls(); } else if (lk === 'h') { S.layers.heat = HEAT_MODES[(HEAT_MODES.indexOf(S.layers.heat) + 1) % HEAT_MODES.length]; persist(); renderControls(); } else if (lk === 'v') { view.mode = view.mode === '2d' ? '3d' : '2d'; localStorage.setItem('cr.mode', view.mode); view.reset(); viewButtons.redraw(); } else if (lk === 'd') setTool('draw');
      else if (lk === 'm') setTool('measure');
      else if (lk === 'x') { S.drawings = []; S.measure = null; renderControls(); } else if (lk === 'r') seek(S.loop ? S.loop[0] / model.fps : 0);
      else if (lk === 'n' && S.selected !== null) cyclePlayer(e.shiftKey ? -1 : 1);
      else if (/^[1-8]$/.test(k)) { S.speed = SPEEDS[+k - 1]; renderControls(); }
    }
  }
  document.addEventListener('keydown', onKey);

  function cyclePlayer(dir) {
    const order = [...model.home, ...model.away];
    const i = order.indexOf(S.selected);
    select(order[(i + dir + order.length) % order.length]);
  }

  function jumpEvent(dir) {
    const f = frameNow();
    const evs = model.events.filter((e) => S.eventFilter.has(e.type));
    const lead = Math.round(model.fps * 1.5);
    let target = null;
    if (dir > 0) target = evs.find((e) => e.frame - lead > f + 1);
    else target = [...evs].reverse().find((e) => e.frame - lead < f - Math.round(model.fps * 0.5));
    if (target) { seekFrame(Math.max(0, target.frame - lead)); if (!S.playing) setPlaying(true); }
  }

  // ------------------------------------------------------------- timeline
  function drawTimeline() {
    const dpr = view.dpr;
    const W = timeline.width / dpr; const H = timeline.height / dpr;
    const c = tctx;
    c.setTransform(dpr, 0, 0, dpr, 0, 0);
    c.clearRect(0, 0, W, H);
    const X = (f) => (f / Math.max(1, model.F - 1)) * (W - 16) + 8;
    // Possession strip.
    const poss = model.possession;
    let start = 0;
    for (let f = 1; f <= model.F; f++) {
      if (f === model.F || poss[f] !== poss[start]) {
        const p = poss[start];
        c.fillStyle = p === 1 ? model.info.home.colour : p === 2 ? model.info.away.colour : 'rgba(255,255,255,0.08)';
        c.globalAlpha = p ? 0.75 : 1;
        c.fillRect(X(start), 6, Math.max(1, X(f) - X(start)), 8);
        start = f;
      }
    }
    c.globalAlpha = 1;
    // Selected player's speed sparkline.
    if (S.selected !== null) {
      if (!S._spark || S._spark.k !== S.selected) S._spark = { k: S.selected, s: model.speedSeries(S.selected) };
      const s = S._spark.s;
      c.strokeStyle = rgba(teamColour(model, model.teamOf(S.selected)), 0.9);
      c.lineWidth = 1.2;
      c.beginPath();
      let pen = false;
      const step = Math.max(1, Math.floor(model.F / W));
      for (let f = 0; f < model.F; f += step) {
        const v = s[f];
        if (!Number.isFinite(v)) { pen = false; continue; }
        const y = H - 6 - Math.min(1, v / 20) * (H - 30);
        if (!pen) { c.moveTo(X(f), y); pen = true; } else c.lineTo(X(f), y);
      }
      c.stroke();
    }
    // Loop region.
    if (S.loop) {
      c.fillStyle = 'rgba(125,249,255,0.12)';
      c.fillRect(X(S.loop[0]), 0, X(S.loop[1]) - X(S.loop[0]), H);
      c.strokeStyle = 'rgba(125,249,255,0.7)';
      c.strokeRect(X(S.loop[0]), 0.5, X(S.loop[1]) - X(S.loop[0]), H - 1);
    }
    // Cuts.
    c.fillStyle = 'rgba(255,255,255,0.25)';
    for (const f of model.cuts) if (f > 0) c.fillRect(X(f), 0, 1, H);
    // Events.
    for (const e of model.events) {
      if (!S.eventFilter.has(e.type)) continue;
      const x = X(e.frame);
      const col = teamColour(model, e.team);
      if (e.type === 'pass') {
        c.fillStyle = rgba(col, 0.7);
        c.fillRect(x, H - 12, 1.5, 6);
      } else if (e.type === 'shot') {
        c.beginPath();
        c.arc(x, 28, e.three ? 5.5 : 4.5, 0, 2 * Math.PI);
        if (e.result === 'made') { c.fillStyle = col; c.fill(); }
        c.strokeStyle = e.result === 'made' ? '#fff' : col;
        c.lineWidth = 1.5;
        c.stroke();
      } else if (e.type === 'turnover') {
        c.strokeStyle = '#ff5d5d';
        c.lineWidth = 2;
        c.beginPath();
        c.moveTo(x - 4, 24); c.lineTo(x + 4, 32); c.moveTo(x + 4, 24); c.lineTo(x - 4, 32);
        c.stroke();
      } else if (e.type === 'rebound') {
        c.fillStyle = col;
        c.beginPath();
        c.moveTo(x, 36); c.lineTo(x - 4, 43); c.lineTo(x + 4, 43);
        c.fill();
      }
    }
    // Playhead.
    const px = X(S.t * model.fps);
    c.fillStyle = '#ffe14d';
    c.fillRect(px - 1, 0, 2, H);
    c.beginPath();
    c.moveTo(px - 6, 0); c.lineTo(px + 6, 0); c.lineTo(px, 7);
    c.fill();
  }

  let tdrag = null;
  const tFrame = (e) => {
    const r = timeline.getBoundingClientRect();
    const x = e.clientX - r.left;
    return Math.round(Math.max(0, Math.min(1, (x - 8) / (r.width - 16))) * (model.F - 1));
  };
  timeline.addEventListener('pointerdown', (e) => {
    timeline.setPointerCapture(e.pointerId);
    const f = tFrame(e);
    tdrag = { start: f, loop: e.shiftKey };
    if (!e.shiftKey) seekFrame(f);
  });
  timeline.addEventListener('pointermove', (e) => {
    const f = tFrame(e);
    if (tdrag) {
      if (tdrag.loop) { S.loop = [Math.min(tdrag.start, f), Math.max(tdrag.start, f) + 1]; S._heatKey = null; dirtyTimeline = true; } else seekFrame(f);
      return;
    }
    const r = timeline.getBoundingClientRect();
    const near = model.events.filter((ev) => S.eventFilter.has(ev.type) && Math.abs(ev.frame - f) < (model.F / r.width) * 5);
    const ev = near.find((x) => x.type === 'shot') || near.find((x) => x.type !== 'pass') || near[0];
    timeTip.innerHTML = `<b>${fmtTime(f / model.fps)}</b>${ev ? ` · ${describe(ev)}` : ''}`;
    timeTip.style.left = `${Math.min(e.clientX - r.left + 10, r.width - 260)}px`;
    timeTip.style.top = '-34px';
    timeTip.classList.remove('hidden');
  });
  timeline.addEventListener('pointerup', () => {
    if (tdrag && tdrag.loop && S.loop && S.loop[1] - S.loop[0] < 3) S.loop = null;
    if (tdrag && tdrag.loop) renderControls();
    tdrag = null;
  });
  timeline.addEventListener('pointerleave', () => timeTip.classList.add('hidden'));
  timeline.addEventListener('dblclick', () => { S.loop = null; S._heatKey = null; renderControls(); dirtyTimeline = true; });

  // ------------------------------------------------------------- describe
  function who(id) {
    const t = model.byId.get(id);
    if (!t) return `#${id}`;
    return `${t.number ? `#${t.number} ` : ''}${model.shortName(t.index)}`;
  }
  function describe(e) {
    if (e.type === 'shot') {
      const res = e.result === 'made' ? `made ${e.points}` : e.result === 'missed' ? 'missed' : 'result unknown';
      const ast = e.assist ? ` (ast ${who(e.assist)})` : '';
      return `${who(e.player)} ${e.three ? '3PT' : '2PT'} ${e.distance} ft — ${res}${ast}`;
    }
    if (e.type === 'pass') return `${who(e.player)} → ${who(e.target)} · ${e.length} ft pass${e.assist ? ' (assist)' : ''}`;
    if (e.type === 'turnover') return e.steal_by ? `${who(e.steal_by)} steals from ${who(e.player)}` : `${who(e.player)} turnover`;
    if (e.type === 'rebound') return `${who(e.player)} ${e.offensive ? 'offensive' : 'defensive'} rebound`;
    return e.type;
  }

  // ------------------------------------------------------------ side panel
  const TABS = [['box', 'Box score'], ['plays', 'Plays'], ['shots', 'Shot chart'], ['player', 'Player'], ['teams', 'Teams']];
  function renderSide() {
    const body = el('div', { class: 'side-body' });
    side.replaceChildren(
      el('nav', { class: 'tabs' }, TABS.map(([id, label]) => el('button', { class: `tab ${S.tab === id ? 'on' : ''}`, onclick: () => { S.tab = id; renderSide(); } }, label))),
      body);
    ({ box: boxPanel, plays: playsPanel, shots: shotsPanel, player: playerPanel, teams: teamsPanel })[S.tab](body);
  }

  function boxPanel(body) {
    const cols = [['#', 'number'], ['Player', 'name'], ['PTS', 'pts'], ['FG', 'fgm'], ['3P', 'tpm'], ['AST', 'ast'], ['REB', 'reb'], ['STL', 'stl'], ['TOV', 'tov'], ['TCH', 'touches'], ['DIST ft', 'distance_ft'], ['TOP mph', 'top_mph']];
    for (const team of ['away', 'home']) {
      const rows = (model.info.box || []).filter((b) => b.team === team).map((b) => ({ ...b, reb: b.oreb + b.dreb }));
      const [key, dir] = S.boxSort;
      rows.sort((a, b) => ((a[key] ?? -1) > (b[key] ?? -1) ? 1 : (a[key] ?? -1) < (b[key] ?? -1) ? -1 : 0) * dir);
      const t = model.info.teams[team];
      body.append(
        el('h4', { class: 'team-head', style: { '--team': model.info[team].colour } }, model.info[team].name,
          el('small', {}, `${t.points} pts · ${t.fgm}/${t.fga} FG · ${t.passes} passes`)),
        el('div', { class: 'table-scroll' }, el('table', { class: 'box' },
          el('thead', {}, el('tr', {}, cols.map(([label, k]) => el('th', {
            class: S.boxSort[0] === k ? 'sorted' : '',
            onclick: () => { S.boxSort = [k, S.boxSort[0] === k ? -S.boxSort[1] : -1]; renderSide(); },
          }, label)))),
          el('tbody', {}, rows.map((b) => {
            const tr = model.byId.get(b.track_id);
            return el('tr', { class: tr && S.selected === tr.index ? 'sel' : '', onclick: () => tr && select(tr.index) },
              el('td', {}, b.number), el('td', { class: 'name' }, b.name || (tr ? model.label(tr.index) : `#${b.track_id}`)),
              el('td', { class: 'strong' }, b.pts), el('td', {}, `${b.fgm}-${b.fga}`), el('td', {}, `${b.tpm}-${b.tpa}`),
              el('td', {}, b.ast), el('td', {}, b.reb), el('td', {}, b.stl), el('td', {}, b.tov), el('td', {}, b.touches),
              el('td', {}, b.distance_ft), el('td', {}, b.top_mph ?? '–'));
          })))));
    }
    body.append(el('p', { class: 'note' }, model.info.notes));
  }

  function playsPanel(body) {
    const types = [['shot', 'Shots'], ['pass', 'Passes'], ['turnover', 'Turnovers'], ['rebound', 'Rebounds']];
    body.append(el('div', { class: 'filters' }, types.map(([t, label]) => el('label', { class: 'check' },
      el('input', { type: 'checkbox', checked: S.eventFilter.has(t), onchange: (e) => { if (e.target.checked) S.eventFilter.add(t); else S.eventFilter.delete(t); dirtyTimeline = true; renderSide(); } }),
      label))));
    const list = el('div', { class: 'plays' });
    for (const e of model.events) {
      if (!S.eventFilter.has(e.type)) continue;
      const icon = { shot: e.result === 'made' ? '●' : '○', pass: '→', turnover: '✕', rebound: '▲' }[e.type];
      list.append(el('button', {
        class: `play-row ${e.type} ${e.result || ''}`, 'data-frame': e.frame, style: { '--team': teamColour(model, e.team) },
        onclick: () => { seekFrame(Math.max(0, e.frame - Math.round(model.fps * 1.5))); setPlaying(true); },
      }, el('span', { class: 'pt' }, fmtTime(e.frame / model.fps)), el('span', { class: 'pi' }, icon), el('span', { class: 'pd' }, describe(e))));
    }
    if (!list.childElementCount) list.append(el('div', { class: 'empty small' }, 'No events of the selected types.'));
    body.append(list);
    highlightEvent(true);
  }

  let lastHighlighted = null;
  function highlightEvent(force = false) {
    if (S.tab !== 'plays') return;
    const f = frameNow();
    const rows = side.querySelectorAll('.play-row');
    let current = null;
    for (const r of rows) { if (+r.dataset.frame <= f) current = r; else break; }
    if (current === lastHighlighted && !force) return;
    if (lastHighlighted) lastHighlighted.classList.remove('current');
    if (current) {
      current.classList.add('current');
      if (S.playing || force) current.scrollIntoView({ block: 'nearest' });
    }
    lastHighlighted = current;
  }

  function shotsPanel(body) {
    const shots = model.events.filter((e) => e.type === 'shot');
    const opts = [['all', 'All'], ['home', model.info.home.name], ['away', model.info.away.name]];
    if (S.selected !== null) opts.push(['player', model.label(S.selected)]);
    body.append(el('div', { class: 'seg-row' }, opts.map(([k, label]) => el('button', { class: `seg ${S.shotFilter === k ? 'on' : ''}`, onclick: () => { S.shotFilter = k; renderSide(); } }, label))));
    const sel = shots.filter((e) => S.shotFilter === 'all' || e.team === S.shotFilter || (S.shotFilter === 'player' && S.selected !== null && model.tracks[S.selected].track_id === e.player));
    const cv = el('canvas', { class: 'shot-chart' });
    const tip = el('div', { class: 'tooltip hidden' });
    body.append(el('div', { class: 'shot-wrap' }, cv, tip));
    const made = sel.filter((e) => e.result === 'made');
    const zone = (e) => (e.three ? '3PT' : e.distance < 8 ? 'Rim' : 'Mid');
    const zones = ['Rim', 'Mid', '3PT'].map((z) => {
      const s = sel.filter((e) => zone(e) === z);
      const m = s.filter((e) => e.result === 'made').length;
      return el('div', { class: 'zone' }, el('b', {}, z), `${m}/${s.length}`, el('small', {}, s.length ? `${Math.round((100 * m) / s.length)}%` : '–'));
    });
    body.append(el('div', { class: 'zones' }, el('div', { class: 'zone' }, el('b', {}, 'FG'), `${made.length}/${sel.length}`, el('small', {}, sel.length ? `${Math.round((100 * made.length) / sel.length)}%` : '–')), zones),
      el('p', { class: 'note' }, 'Shots are mirrored onto one half. Hover for details, click to watch.'));
    requestAnimationFrame(() => drawShotChart(cv, tip, sel));
  }

  function drawShotChart(cv, tip, shots) {
    const dpr = window.devicePixelRatio || 1;
    const w = cv.clientWidth; const h = w * (50 / 47) * 0.98;
    cv.width = w * dpr; cv.height = h * dpr;
    cv.style.height = `${h}px`;
    const c = cv.getContext('2d');
    c.setTransform(dpr, 0, 0, dpr, 0, 0);
    // Half court: baseline at the top, x along the court maps to screen y.
    const s = Math.min(w / 50, h / 47);
    const P = (x, y) => [w / 2 + y * s, (47 - x) * s];
    c.fillStyle = '#16202c';
    c.fillRect(0, 0, w, h);
    c.strokeStyle = 'rgba(255,255,255,0.45)';
    c.lineWidth = 1.2;
    const line = (pts) => { c.beginPath(); pts.forEach(([x, y], i) => { const q = P(x, y); if (i) c.lineTo(...q); else c.moveTo(...q); }); c.stroke(); };
    line([[47, -25], [47, 25], [0, 25], [0, -25], [47, -25]]);
    line([[47, -8], [28, -8], [28, 8], [47, 8]]);
    const arcPts = (cx, r, a0, a1) => Array.from({ length: 41 }, (_, i) => { const a = a0 + ((a1 - a0) * i) / 40; return [cx + r * Math.cos(a), r * Math.sin(a)]; });
    line(arcPts(28, 6, Math.PI / 2, 1.5 * Math.PI));
    const a = Math.asin(22 / 23.75);
    line([[47, -22], [32.8, -22], ...arcPts(41.75, 23.75, Math.PI + a, Math.PI - a), [32.8, 22], [47, 22]]);
    line(arcPts(0, 6, -Math.PI / 2, Math.PI / 2));
    c.strokeStyle = '#ff6b1a';
    c.beginPath(); c.arc(...P(41.75, 0), 0.75 * s, 0, 2 * Math.PI); c.stroke();
    const pts = [];
    for (const e of shots) {
      const x = e.side * e.x; const y = e.side * e.y;
      const q = P(x, y);
      const col = teamColour(model, e.team);
      c.beginPath();
      c.arc(q[0], q[1], 5, 0, 2 * Math.PI);
      if (e.result === 'made') { c.fillStyle = col; c.fill(); c.strokeStyle = '#fff'; c.lineWidth = 1.5; c.stroke(); } else {
        c.strokeStyle = col; c.lineWidth = 2;
        c.moveTo(q[0] - 4, q[1] - 4); c.lineTo(q[0] + 4, q[1] + 4); c.moveTo(q[0] + 4, q[1] - 4); c.lineTo(q[0] - 4, q[1] + 4);
        c.stroke();
      }
      pts.push({ e, q });
    }
    const near = (ev) => {
      const r = cv.getBoundingClientRect();
      const x = ev.clientX - r.left; const y = ev.clientY - r.top;
      let best = null; let bd = 10;
      for (const p of pts) { const d = Math.hypot(p.q[0] - x, p.q[1] - y); if (d < bd) { bd = d; best = p; } }
      return [best, x, y];
    };
    cv.onmousemove = (ev) => {
      const [p, x, y] = near(ev);
      if (!p) { tip.classList.add('hidden'); cv.style.cursor = 'default'; return; }
      cv.style.cursor = 'pointer';
      const e = p.e;
      tip.innerHTML = `<b>${describe(e)}</b><div>${fmtTime(e.frame / model.fps)}${e.contest ? ` · closest defender ${who(e.contest.defender)} at ${e.contest.distance} ft` : ''}</div>`;
      tip.style.left = `${Math.min(x + 12, cv.clientWidth - 200)}px`;
      tip.style.top = `${y + 12}px`;
      tip.classList.remove('hidden');
    };
    cv.onmouseleave = () => tip.classList.add('hidden');
    cv.onclick = (ev) => {
      const [p] = near(ev);
      if (p) { seekFrame(Math.max(0, p.e.frame - Math.round(model.fps * 1.5))); setPlaying(true); }
    };
  }

  let live = null;
  function playerPanel(body) {
    live = null;
    if (S.selected === null) {
      body.append(el('div', { class: 'empty small' }, 'Click a player on the court (or a box-score row) to follow them. N / Shift+N cycles players.'));
      return;
    }
    const k = S.selected;
    const t = model.tracks[k];
    const team = model.teamOf(k);
    const b = model.box.get(t.track_id);
    const colour = teamColour(model, team);
    const big = (label, id) => el('div', { class: 'big-stat' }, el('b', { 'data-live': id }, '–'), el('small', {}, label));
    const spark = el('canvas', { class: 'spark' });
    body.append(
      el('div', { class: 'player-card', style: { '--team': colour } },
        el('div', { class: 'pc-num' }, t.number || '·'),
        el('div', {}, el('div', { class: 'pc-name' }, model.label(k)), el('div', { class: 'pc-sub' }, `${team ? model.info[team].name : t.role}${t.position ? ` · ${t.position}` : ''} · track ${t.track_id}`)),
        el('button', { class: 'icon-btn', title: 'Deselect (Esc)', 'aria-label': 'Deselect', onclick: () => select(null) }, icon('x'))),
      el('div', { class: 'big-stats' }, big('mph now', 'speed'), big('ft so far', 'dist'), big('to nearest opp.', 'near')),
      el('div', { class: 'spark-wrap' }, el('div', { class: 'spark-label' }, 'Speed over the clip (mph) — click to seek'), spark),
      b ? el('div', { class: 'stat-grid' },
        [['Points', b.pts], ['FG', `${b.fgm}/${b.fga}`], ['3PT', `${b.tpm}/${b.tpa}`], ['Assists', b.ast], ['Rebounds', `${b.oreb + b.dreb} (${b.oreb} off)`],
          ['Steals', b.stl], ['Turnovers', b.tov], ['Touches', b.touches], ['Time on ball', `${b.hold_s} s`], ['Passes made / received', `${b.passes} / ${b.received}`],
          ['Distance', `${b.distance_ft} ft`], ['Avg / top speed', `${b.avg_mph ?? '–'} / ${b.top_mph ?? '–'} mph`], ['Sprinting (≥15 mph)', `${b.sprint_s} s`], ['On screen', `${b.seconds} s`]]
          .map(([kk, v]) => el('div', {}, el('small', {}, kk), el('b', {}, v)))) : null,
      el('div', { class: 'btn-row' },
        el('button', { class: 'btn sm', onclick: () => { S.layers.heat = 'player'; S._heatKey = null; renderControls(); } }, icon('flame'), 'Heatmap'),
        el('button', { class: `btn sm ${S.focus ? 'on' : ''}`, onclick: () => { S.focus = !S.focus; renderSide(); } }, icon('target'), S.focus ? 'Unfocus' : 'Focus (dim others)'),
        el('button', { class: 'btn sm', onclick: () => { S.layers.trails = true; S.trailSeconds = S.trailSeconds === 2 ? 6 : 2; renderControls(); } }, icon('spline'), 'Long trail')),
      editPlayer(k));
    live = { k, spark };
    requestAnimationFrame(() => drawSpark());
    updateLivePanel();
  }

  function editPlayer(k) {
    const t = model.tracks[k];
    const name = el('input', { value: t.name, placeholder: 'Name' });
    const num = el('input', { value: t.number, placeholder: '#', class: 'narrow' });
    const role = el('select', {}, ['home', 'away', 'referee', 'unknown'].map((r) => el('option', { value: r, selected: t.role === r }, r)));
    return el('details', { class: 'edit' }, el('summary', {}, 'Edit player / fix team'),
      el('div', { class: 'form-row' }, name, num, role,
        el('button', { class: 'btn primary', onclick: async () => {
          try {
            const payload = { players: [{ track_id: t.track_id, name: name.value, number: num.value, role: role.value }] };
            const roleChanged = role.value !== t.role;
            await api(`/api/clips/${clipId}`, { method: 'PATCH', json: payload });
            await reload(roleChanged);
            toast('Player updated', 'ok');
          } catch (err) { toast(err.message, 'error'); }
        } }, 'Save')),
      el('p', { class: 'note' }, 'Changing the team re-runs possession, passes and the box score.'));
  }

  function drawSpark() {
    if (!live) return;
    const cv = live.spark;
    const dpr = window.devicePixelRatio || 1;
    const w = cv.clientWidth; const h = 70;
    cv.width = w * dpr; cv.height = h * dpr;
    const c = cv.getContext('2d');
    c.setTransform(dpr, 0, 0, dpr, 0, 0);
    const s = model.speedSeries(live.k);
    const col = teamColour(model, model.teamOf(live.k));
    c.fillStyle = 'rgba(255,255,255,0.04)';
    c.fillRect(0, 0, w, h);
    c.strokeStyle = 'rgba(255,180,71,0.4)';
    c.setLineDash([3, 3]);
    const y15 = h - (15 / 22) * (h - 6);
    c.beginPath(); c.moveTo(0, y15); c.lineTo(w, y15); c.stroke();
    c.setLineDash([]);
    c.strokeStyle = col; c.lineWidth = 1.5;
    c.beginPath();
    let pen = false;
    const step = Math.max(1, Math.floor(model.F / w));
    for (let f = 0; f < model.F; f += step) {
      const v = s[f];
      if (!Number.isFinite(v)) { pen = false; continue; }
      const x = (f / model.F) * w; const y = h - Math.min(1, v / 22) * (h - 6);
      if (!pen) { c.moveTo(x, y); pen = true; } else c.lineTo(x, y);
    }
    c.stroke();
    const px = (frameNow() / model.F) * w;
    c.fillStyle = '#ffe14d';
    c.fillRect(px - 1, 0, 2, h);
    cv.onclick = (ev) => { const r = cv.getBoundingClientRect(); seekFrame(Math.round(((ev.clientX - r.left) / r.width) * model.F)); };
  }

  function updateLivePanel() {
    if (!live || !snap) return;
    const it = snap.items.find((i) => i.k === live.k);
    const set = (id, v) => { const n = side.querySelector(`[data-live="${id}"]`); if (n) n.textContent = v; };
    set('speed', it && Number.isFinite(it.speed) ? mph(it.speed).toFixed(1) : '–');
    set('dist', Math.round(model.dist(snap.f, live.k)));
    const team = model.teamOf(live.k);
    if (it && team) {
      let bd = Infinity;
      for (const o of snap.items) if (o.observed && (o.role === 'home' || o.role === 'away') && o.role !== team) bd = Math.min(bd, Math.hypot(o.x - it.x, o.y - it.y));
      set('near', Number.isFinite(bd) ? `${bd.toFixed(1)} ft` : '–');
    }
    if (snap.f % 3 === 0) drawSpark();
  }

  function teamsPanel(body) {
    const T = model.info.teams;
    const rows = [
      ['Points', 'points'], ['Possession %', 'possession_share', (v) => (v === null ? '–' : `${Math.round(v * 100)}%`)],
      ['Possessions', 'possessions'], ['FG', null, (_, t) => `${t.fgm}/${t.fga}`], ['3PT', null, (_, t) => `${t.tpm}/${t.tpa}`],
      ['Passes', 'passes'], ['Assists', 'assists'], ['Turnovers', 'turnovers'], ['Rebounds', 'rebounds'],
      ['Spacing (ft², with ball)', 'spacing_sqft'], ['Distance run (ft)', 'distance_ft'],
    ];
    const bars = el('div', { class: 'compare' });
    for (const [label, key, fmt] of rows) {
      const hv = key ? T.home[key] : null; const av = key ? T.away[key] : null;
      const show = (v, t) => (fmt ? fmt(v, t) : v ?? '–');
      const total = (Number(hv) || 0) + (Number(av) || 0);
      const hp = key && total ? (100 * (Number(hv) || 0)) / total : 50;
      bars.append(el('div', { class: 'cmp-row' },
        el('div', { class: 'cmp-val' }, show(av, T.away)), el('div', { class: 'cmp-label' }, label), el('div', { class: 'cmp-val' }, show(hv, T.home)),
        el('div', { class: 'cmp-bar' }, el('span', { style: { width: `${100 - hp}%`, background: model.info.away.colour } }), el('span', { style: { width: `${hp}%`, background: model.info.home.colour } }))));
    }
    const edit = (team) => {
      const name = el('input', { value: model.info[team].name });
      const abbr = el('input', { value: model.info[team].abbreviation || '', class: 'narrow', maxlength: 6 });
      const col = el('input', { type: 'color', value: model.info[team].colour });
      col.addEventListener('input', () => { model.info[team].colour = col.value.toUpperCase(); dirtyTimeline = true; S._heatKey = null; updateScorebug(); });
      return el('div', { class: 'form-row' }, col, name, abbr,
        el('button', { class: 'btn', onclick: async () => {
          try {
            await api(`/api/clips/${clipId}`, { method: 'PATCH', json: { [team]: { name: name.value, abbreviation: abbr.value, colour: col.value.toUpperCase() } } });
            await reload(false);
            toast('Team saved', 'ok');
          } catch (err) { toast(err.message, 'error'); }
        } }, 'Save'));
    };
    body.append(
      el('div', { class: 'cmp-head' }, el('span', { style: { color: model.info.away.colour } }, model.info.away.name), el('span', { style: { color: model.info.home.colour } }, model.info.home.name)),
      bars,
      el('h4', {}, 'Team names & colours'), edit('away'), edit('home'),
      el('button', { class: 'btn ghost', onclick: async () => {
        try {
          await api(`/api/clips/${clipId}`, { method: 'PATCH', json: { home: { ...model.info.away }, away: { ...model.info.home } } });
          await reload(false);
        } catch (err) { toast(err.message, 'error'); }
      } }, icon('arrow-left-right'), 'Swap team names/colours'),
      el('h4', {}, 'About this clip'),
      el('p', { class: 'note' }, `${model.info.source}. ${model.F} frames at ${model.fps.toFixed(2)} fps (${fmtTime(model.duration)}). ${model.T} tracks.`));
  }

  async function reload(full) {
    const [ninfo, nbuf] = await Promise.all([api(`/api/clips/${clipId}`), full ? api(`/api/clips/${clipId}/frames.bin`) : Promise.resolve(model.data.buffer)]);
    model = new ClipModel(ninfo, nbuf);
    info = ninfo;
    S._heatKey = null; S._spark = null;
    dirtyTimeline = true; lastFrame = -1;
    renderSide();
  }

  // --------------------------------------------------------------- export
  function snapshotPng() {
    const a = el('a', { href: canvas.toDataURL('image/png'), download: `${clipId}-${frameNow()}.png` });
    a.click();
  }
  function setRecLabel(on) {
    recBtn.classList.toggle('recording', on);
    recBtn.replaceChildren(icon(on ? 'square' : 'circle-dot'), on ? 'Stop' : 'Rec');
  }
  function recordButton() {
    recBtn = el('button', { class: 'btn ghost sm rec-btn', title: 'Record the court to a WebM video. With a loop set, records the loop once.', onclick: () => (recorder && recorder.state === 'recording' ? stopRecording() : startRecording()) });
    setRecLabel(false);
    return recBtn;
  }
  function startRecording() {
    if (!canvas.captureStream || typeof MediaRecorder === 'undefined') { toast('Recording is not supported in this browser', 'error'); return; }
    const stream = canvas.captureStream(30);
    const type = ['video/webm;codecs=vp9', 'video/webm;codecs=vp8', 'video/webm'].find((t) => MediaRecorder.isTypeSupported(t));
    recorder = new MediaRecorder(stream, { mimeType: type, videoBitsPerSecond: 8e6 });
    const chunks = [];
    recorder.ondataavailable = (e) => e.data.size && chunks.push(e.data);
    recorder.onstop = () => {
      const blob = new Blob(chunks, { type: 'video/webm' });
      el('a', { href: URL.createObjectURL(blob), download: `${clipId}.webm` }).click();
      setRecLabel(false);
      toast('Recording saved', 'ok');
    };
    if (S.loop) seekFrame(S.loop[0]);
    recorder.start(250);
    setRecLabel(true);
    setPlaying(true);
  }
  function stopRecording() { if (recorder && recorder.state === 'recording') recorder.stop(); setPlaying(false); }

  function showHelp() {
    const rows = [
      ['Space', 'Play / pause'], ['← / →', 'Seek 5 s (Shift: 1 s)'], [', / .', 'Step one frame'], ['↑ / ↓ or 1–8', 'Playback speed'],
      ['[ / ]', 'Previous / next event'], ['Home / End / R', 'Start / end / restart loop'], ['V', '2D ↔ 3D camera'],
      ['Drag', 'Pan (2D) or orbit (3D); Shift/right-drag pans in 3D'], ['Wheel', 'Zoom'], ['Double-click', 'Reset camera'],
      ['Click player', 'Select & follow stats'], ['N / Shift+N', 'Next / previous player'], ['Esc', 'Deselect / stop tool'],
      ['T C S P G H L I F', 'Trails, space, spacing, pass lanes, matchups, heat, labels, HUD, follow'],
      ['D / M / X', 'Draw, measure, clear ink'], ['Timeline', 'Click to seek, drag to scrub, Shift+drag to loop, double-click clears loop'],
    ];
    modal('Keyboard & mouse', el('table', { class: 'keys' }, rows.map(([k, v]) => el('tr', {}, el('td', {}, el('kbd', {}, k)), el('td', {}, v)))));
  }

  // ---------------------------------------------------------------- video
  function buildVideoPane() {
    const video = el('video', { src: info.video.url, muted: true, playsinline: true, preload: 'auto' });
    video.muted = true;
    const overlay = el('canvas', { class: 'video-overlay' });
    const rootEl = el('div', { class: 'video-pane' }, video, overlay, el('div', { class: 'video-label' }, 'Source footage · boxes show tracked IDs'));
    let boxes = null;
    if (info.video.boxes) {
      api(info.video.boxes).then((b) => {
        boxes = new Map();
        for (let i = 0; i < b.frame.length; i++) {
          if (!boxes.has(b.frame[i])) boxes.set(b.frame[i], []);
          boxes.get(b.frame[i]).push([b.track_id[i], b.box[4 * i], b.box[4 * i + 1], b.box[4 * i + 2], b.box[4 * i + 3]]);
        }
      }).catch(() => {});
    }
    const want = () => info.video.start + S.t;
    let lastDraw = -1;
    const rect = () => {
      const W = rootEl.clientWidth; const H = rootEl.clientHeight;
      const vw = video.videoWidth || 16; const vh = video.videoHeight || 9;
      const s = Math.min(W / vw, H / vh);
      return { s, ox: (W - vw * s) / 2, oy: (H - vh * s) / 2, W, H };
    };
    overlay.addEventListener('click', (e) => {
      if (!boxes) return;
      const r = overlay.getBoundingClientRect();
      const { s, ox, oy } = rect();
      const x = (e.clientX - r.left - ox) / s; const y = (e.clientY - r.top - oy) / s;
      const list = boxes.get(frameNow()) || [];
      const hit = list.find(([, x1, y1, x2, y2]) => x >= x1 && x <= x2 && y >= y1 && y <= y2);
      if (hit) { const t = model.byId.get(hit[0]); if (t) select(t.index); }
    });
    return {
      root: rootEl,
      seekNow() { video.currentTime = want(); },
      sync() {
        if (S.layout === 'court') { if (!video.paused) video.pause(); return; }
        const target = want();
        if (S.playing) {
          const rate = Math.min(16, Math.max(0.0625, S.speed));
          if (video.playbackRate !== rate) video.playbackRate = rate;
          if (video.paused) video.play().catch(() => {});
          if (Math.abs(video.currentTime - target) > 0.25) video.currentTime = target;
        } else {
          if (!video.paused) video.pause();
          if (Math.abs(video.currentTime - target) > 0.03 && !video.seeking) video.currentTime = target;
        }
        const f = frameNow();
        if (f === lastDraw && !S.playing) return;
        lastDraw = f;
        const dpr = window.devicePixelRatio || 1;
        const { s, ox, oy, W, H } = rect();
        overlay.width = W * dpr; overlay.height = H * dpr;
        const c = overlay.getContext('2d');
        c.setTransform(dpr, 0, 0, dpr, 0, 0);
        if (!boxes) return;
        for (const [tid, x1, y1, x2, y2] of boxes.get(f) || []) {
          const t = model.byId.get(tid);
          if (!t) continue;
          const col = teamColour(model, model.teamOf(t.index));
          const sel = S.selected === t.index;
          c.strokeStyle = sel ? '#ffe14d' : col;
          c.lineWidth = sel ? 3 : 1.5;
          c.strokeRect(ox + x1 * s, oy + y1 * s, (x2 - x1) * s, (y2 - y1) * s);
          c.fillStyle = sel ? '#ffe14d' : col;
          c.font = '600 11px Inter, system-ui, sans-serif';
          const label = t.number ? `#${t.number}` : `${tid}`;
          c.fillRect(ox + x1 * s, oy + y1 * s - 14, c.measureText(label).width + 8, 14);
          c.fillStyle = '#000';
          c.fillText(label, ox + x1 * s + 4, oy + y1 * s - 3);
        }
      },
    };
  }

  // --------------------------------------------------------------- start
  resize();
  renderControls();
  renderSide();
  canvas.focus();
  requestAnimationFrame(tick);
  const hint = tip('cr.seenHelp', [el('b', {}, 'Tip: '), 'Space plays, V toggles 3D, click a player, press ', el('kbd', {}, '?'), ' for every shortcut.'], 'stage-tip');
  if (hint) {
    stage.append(hint);
    localStorage.setItem('cr.seenHelp', '1');
    setTimeout(() => hint.classList.add('out'), 12000);
    setTimeout(() => hint.remove(), 12500);
  }
  return () => {
    alive = false;
    ro.disconnect();
    document.removeEventListener('keydown', onKey);
    if (recorder && recorder.state === 'recording') recorder.stop();
  };
}

export { isThree, COURT };
