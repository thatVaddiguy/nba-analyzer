// Live overlay: stream frames (camera, screen/tab share, video file or a
// server-side stream URL) to the server and draw tracking + stats on top.

import { applyH, fitHomography, inv3, landmarkPicker } from './calibrate.js';
import { courtLines } from './court.js';
import { convexHull, pointSegmentDistance } from './model.js';
import { api, brand, el, fmtTime, icon, menu, menuButton, modal, reanchorMenu, rgba, toast } from './util.js';
import { fmtBytes, startDownload, waitForJob, YT_RE } from './videos.js';

const PROC_W = 960; // frames are sent at this width; calibration uses the same pixels
const GREY = '#9aa4b1';

export async function openLive(root, start = null) {
  const landmarks = await api('/api/landmarks').catch(() => []);
  const caps = await api('/api/capabilities').catch(() => ({ extract: false }));
  const LM = new Map(landmarks.map((l) => [l.name, l]));
  const S = {
    source: null, ws: null, waiting: false, result: null, sentAt: 0, latency: 0, fpsTimes: [],
    procW: PROC_W, procH: 540, calibrating: false, calPoints: {}, calActive: landmarks[0]?.name, calImage: null,
    recording: false, selected: null, serverStream: false, streamBitmap: null, bitmapP: Promise.resolve(), notice: '', onPaused: null,
    show: { boxes: true, labels: 'speed', lines: false, rings: true, lanes: false, trails: true, radar: true, hull: false },
    trails: new Map(), auto: caps.autocal !== false, calOpen: new Set(),
    // Playback: `pos` is the server's last position message (server streams);
    // `userPaused` is the viewer's pause (calibration pauses on its own too).
    pos: null, userPaused: false, scrubbing: false, wideOnly: false, shotMarks: [], marksDirty: false, resumeAt: null,
    widePref: localStorage.getItem('cr.liveWideOnly') !== '0',
  };
  let alive = true;

  const video = el('video', { muted: true, playsinline: true, autoplay: true, class: 'live-video' });
  video.muted = true;
  const view = el('canvas', { class: 'live-view' });
  const overlay = el('canvas', { class: 'live-overlay' });
  const radar = el('canvas', { class: 'radar', width: 564, height: 300 });
  const radarNote = el('div', { class: 'radar-note' }, 'No court in view');
  const radarBox = el('div', { class: 'radar-box' }, radar, radarNote);
  const banner = el('div', { class: 'live-banner' });
  const SOURCES = [
    ['camera', 'Camera', 'A webcam or capture card', () => camera()],
    ['monitor', 'Screen / tab', 'Share a tab or window playing a game', () => screen()],
    ['file-video-camera', 'Video file', 'Play a local file in real time', () => file()],
    ['tv-minimal-play', 'YouTube', 'Download & keep, or stream a link', () => youtubeDialog()],
    ['hard-drive', 'Stored video', 'YouTube downloads and uploads', () => storedDialog()],
    ['link', 'Stream URL', 'RTSP / RTMP / HLS read by the server', () => streamUrl()],
  ];
  const sourceItems = () => SOURCES.map(([ic, label, hint, fn]) => ({ icon: ic, label, hint, onClick: fn }));
  const picker = el('div', { class: 'source-picker' },
    el('div', { class: 'sp-head' }, el('h2', {}, 'Choose a source'), el('p', {}, 'Track players and the ball on top of any picture, then calibrate once on a wide shot.')),
    el('div', { class: 'sp-grid' }, SOURCES.map(([ic, label, hint, fn]) => el('button', { class: 'sp-card', onclick: fn }, el('span', { class: 'sp-icon' }, icon(ic)), el('b', {}, label), el('small', {}, hint)))));
  const stage = el('div', { class: 'live-stage' }, video, view, overlay, banner, picker);
  const side = el('aside', { class: 'side live-side' });
  const controls = el('div', { class: 'controls live-controls' });
  // Playback transport: play/pause, seek slider (or LIVE badge), time.
  const tPlay = el('button', { class: 'play', title: 'Play / pause (Space)', 'aria-label': 'Pause', onclick: () => togglePause() }, icon('pause'));
  const tSlider = el('input', { type: 'range', class: 'seek', min: 0, max: 1, step: 0.01, value: 0, 'aria-label': 'Seek' });
  const tTime = el('span', { class: 'time' });
  const tLive = el('span', { class: 'live-badge', title: 'This source plays live: it can be paused but not seeked' }, el('span', { class: 'live-dot' }), 'LIVE');
  const tWide = el('button', { class: 'btn xs toggle hidden', title: 'Skip camera shots that are not wide court views (stored videos sorted into shots). Restarts the stream.',
    onclick: () => toggleWideOnly() }, icon('scan'), 'Wide shots only');
  // Slower playback leaves the detector more time per frame: more frames analysed,
  // fewer lost courts on fast pans. Not offered for live broadcasts and cameras.
  const SPEEDS = [1, 0.5, 0.25];
  const tSpeed = el('button', { class: 'btn xs speed hidden', title: 'Playback speed: slower gives the analysis more time per frame (S)',
    onclick: () => cycleSpeed() }, '1×');
  const tMarks = el('div', { class: 'seek-marks' });
  const tSeek = el('div', { class: 'seek-wrap' }, tSlider, tMarks);
  const tSource = el('div', { class: 'source-slot' });
  const transportBar = el('div', { class: 'live-transport' }, tPlay, tSource, tLive, tSeek, tTime, tSpeed, tWide);
  tSlider.addEventListener('input', () => { S.scrubbing = true; tTime.textContent = timeText(+tSlider.value, playback()?.duration); });
  tSlider.addEventListener('change', () => { S.scrubbing = false; seekTo(+tSlider.value); });
  root.replaceChildren(el('div', { class: 'replay live' },
    el('header', { class: 'topbar' },
      brand(),
      el('nav', { class: 'crumbs', 'aria-label': 'Breadcrumb' }, el('a', { href: '#/' }, 'Library'), icon('chevron-right'), el('span', { class: 'clip-title' }, 'Live overlay')),
      el('div', { class: 'top-actions' }, deviceChip(caps), el('span', { class: 'status-dot', id: 'live-status' }, 'offline'))),
    el('div', { class: 'replay-body' }, el('div', { class: 'replay-main' }, stage, el('div', { class: 'deck' }, transportBar, controls)), side)));
  const proc = document.createElement('canvas');
  const pctx = proc.getContext('2d');

  // ---------------------------------------------------------- connection
  function connect() {
    if (S.ws && S.ws.readyState <= 1) return S.ws;
    const ws = new WebSocket(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/ws/live`);
    ws.binaryType = 'arraybuffer';
    ws.onopen = () => { setStatus('connected', 'ok'); if (S.auto) ws.send(JSON.stringify({ type: 'autocalibrate', on: true })); };
    ws.onclose = () => { setStatus('offline', 'bad'); S.waiting = false; };
    ws.onmessage = async (ev) => {
      if (typeof ev.data !== 'string') {
        // Server-side stream: frames come at the video's rate; results follow
        // as the detector finishes them (on the newest frame it could take).
        const blob = new Blob([ev.data], { type: 'image/jpeg' });
        S.bitmapP = S.bitmapP.then(() => createImageBitmap(blob)).then((bm) => {
          const old = S.streamBitmap;
          S.streamBitmap = bm; S.procW = bm.width; S.procH = bm.height; S.notice = '';
          if (old && old !== bm && old !== S.calImage) old.close();
        }).catch(() => {});
        return;
      }
      const msg = JSON.parse(ev.data);
      if (msg.type === 'result') {
        S.result = msg;
        S.waiting = false;
        const now = performance.now();
        if (!S.serverStream) S.latency = now - S.sentAt;
        S.fpsTimes.push(now);
        while (S.fpsTimes.length && now - S.fpsTimes[0] > 2000) S.fpsTimes.shift();
        updateTrails(msg);
        if (msg.recalibrated) {
          const why = { start: 'Court found', cut: 'Camera cut: court found again', check: 'Court re-checked' }[msg.recalibrated.after] || 'Court found';
          if (msg.recalibrated.after !== 'check' && msg.recalibrated.after !== 'shot') toast(`${why} automatically (score ${msg.recalibrated.score.toFixed(2)})`, 'ok', 2500);
        }
        renderSide();
      } else if (msg.type === 'error') {
        toast(msg.detail, 'error', 9000);
        S.waiting = false; S.notice = '';
      } else if (msg.type === 'status') {
        S.notice = msg.detail;
      } else if (msg.type === 'stream_info') {
        if (S.source) S.source.label = msg.title.length > 40 ? `${msg.title.slice(0, 38)}…` : msg.title;
        S.notice = msg.is_live ? 'Connecting to the live stream…' : 'Starting playback…';
        renderControls();
      } else if (msg.type === 'position') {
        S.pos = msg;
        if (S.resumeAt !== null && msg.seekable) { const t = S.resumeAt; S.resumeAt = null; if (t > 1) seekTo(t); }
      } else if (msg.type === 'shots') {
        // The video's camera shots (the list grows while sorting runs in the background).
        S.hasShots = true;
        S.shotsInfo = { complete: msg.complete, sortedUntil: msg.sorted_until };
        S.shotMarks = msg.shots.map((m) => ({ start: m.start, end: m.end, kind: m.kind }));
        S.marksDirty = true;
      } else if (msg.type === 'shot') {
        if (msg.kind === 'wide') S.wideOnly = true;
        if (Number.isFinite(msg.start) && !S.shotMarks.some((m) => Math.abs(m.start - msg.start) < 0.05)) { S.shotMarks.push({ start: msg.start, end: msg.end, kind: msg.kind }); S.marksDirty = true; }
      } else if (msg.type === 'paused') {
        S.bitmapP.then(() => { const f = S.onPaused; S.onPaused = null; if (f) f(); });
      } else if (msg.type === 'autocalibrate') {
        S.auto = msg.on; renderControls();
      } else if (msg.type === 'calibrated') {
        toast(`Calibrated${msg.error_ft !== null ? ` (±${msg.error_ft} ft)` : ''}. Tracking on.`, 'ok');
      } else if (msg.type === 'saved') {
        toast('Saved as a clip', 'ok');
        location.hash = `#/clip/${encodeURIComponent(msg.id)}`;
      } else if (msg.type === 'recording') {
        S.recording = msg.on; renderControls();
      } else if (msg.type === 'ended') {
        toast('Stream ended', 'info');
      }
    };
    S.ws = ws;
    return ws;
  }
  const send = (obj) => { const ws = connect(); if (ws.readyState === 1) ws.send(JSON.stringify(obj)); else ws.addEventListener('open', () => ws.send(JSON.stringify(obj)), { once: true }); };
  function setStatus(text, kind) {
    const n = document.getElementById('live-status');
    if (n) { n.textContent = text; n.className = `status-dot ${kind}`; }
  }

  // -------------------------------------------------------------- sources
  async function useStream(stream, label) {
    stopSource();
    S.serverStream = false;
    video.srcObject = stream;
    video.src = '';
    await video.play().catch(() => {});
    S.source = { label, kind: 'live', stop: () => stream.getTracks().forEach((t) => t.stop()) };
    connect();
    renderControls();
  }
  async function camera() {
    try { await useStream(await navigator.mediaDevices.getUserMedia({ video: { width: 1280, height: 720 } }), 'Camera'); } catch (e) { toast(`Camera: ${e.message}`, 'error'); }
  }
  async function screen() {
    try { await useStream(await navigator.mediaDevices.getDisplayMedia({ video: { frameRate: 30 } }), 'Screen / tab'); } catch (e) { toast(`Screen share: ${e.message}`, 'error'); }
  }
  function file() {
    const input = el('input', { type: 'file', accept: 'video/*' });
    input.onchange = async () => {
      const f = input.files[0];
      if (!f) return;
      stopSource();
      S.serverStream = false;
      video.srcObject = null;
      video.src = URL.createObjectURL(f);
      video.loop = true;
      await video.play().catch(() => {});
      S.source = { label: f.name, kind: 'file', stop: () => { video.pause(); URL.revokeObjectURL(video.src); } };
      connect();
      renderControls();
    };
    input.click();
  }
  function serverStream(payload, label) {
    stopSource();
    S.serverStream = true;
    S.notice = 'Opening…';
    video.srcObject = null; video.removeAttribute('src');
    send({ type: 'stream', every: 1, wide_only: S.widePref, ...payload });
    if ((S.speed ?? 1) !== 1) send({ type: 'speed', speed: S.speed });
    S.source = { label, kind: 'server', payload, stop: () => send({ type: 'stop_stream' }) };
    S.hasShots = null;
    if (payload.video_id) {
      // Wide-only playback needs the video sorted into camera shots.
      api(`/api/videos/${encodeURIComponent(payload.video_id)}`).then((v) => { S.hasShots = !!v.shots; }, () => { S.hasShots = null; });
    }
    renderControls(); renderSide();
  }
  async function findShots() {
    const id = S.source?.payload?.video_id;
    if (!id) return;
    try {
      await api(`/api/videos/${encodeURIComponent(id)}/autocalibrate`, { method: 'POST', json: {} });
      S.hasShots = 'running';
      toast('Sorting this video into camera shots in the background. Shots already sorted are used straight away: close-ups and replays are skipped, and each wide shot starts calibrated. Keep watching; the seek bar fills in as it goes.', 'info', 9000);
    } catch (err) { toast(err.message, 'error', 7000); }
  }
  function streamUrl() {
    const url = prompt('Stream URL read by the server: a YouTube link, or rtsp://, rtmp://, http(s):// (HLS), udp://, srt://', 'rtsp://');
    if (!url) return;
    serverStream({ url }, YT_RE.test(url) ? 'YouTube' : url);
  }
  function playStored(id, label = 'stored video') {
    serverStream({ video_id: id }, label);
  }
  async function storedDialog() {
    let videos = [];
    try { videos = await api('/api/videos'); } catch (err) { toast(err.message, 'error'); return; }
    const close = modal('Play a stored video', videos.length ? el('div', { class: 'vp-list' }, videos.map((v) => el('div', { class: 'vp-item' },
      el('a', { class: 'vp-thumb', href: '#', onclick: (e) => { e.preventDefault(); close(); playStored(v.id, v.filename); } },
        el('img', { src: `/api/videos/${encodeURIComponent(v.id)}/frame/0.jpg`, alt: '' })),
      el('div', { class: 'vp-info' }, el('div', { class: 'vp-title' }, v.filename || v.id),
        el('small', {}, `${v.source === 'youtube' ? 'YouTube' : 'Upload'} · ${v.height}p · ${fmtBytes(v.size_bytes)}`),
        el('div', { class: 'vp-actions' }, el('button', { class: 'btn xs primary', onclick: () => { close(); playStored(v.id, v.filename); } }, icon('play'), 'Play with overlay'))))))
      : el('p', { class: 'note' }, 'No stored videos yet. Paste a YouTube link with “YouTube”, or upload footage from the library.'));
  }
  function youtubeDialog(initial = '') {
    const input = el('input', { type: 'url', class: 'vp-input', placeholder: 'https://www.youtube.com/watch?v=…', value: initial });
    const ok = () => { const u = input.value.trim(); if (YT_RE.test(u)) return u; toast('Paste a YouTube video link', 'error'); return null; };
    const close = modal('YouTube link', el('div', {},
      input,
      el('p', { class: 'note' }, 'Download & keep saves the video on this server (listed under Videos in the library, delete it there any time) and plays it with the overlay. Stream plays it without saving, which is the only option for a live broadcast. Only use footage you have the rights to.')),
    [el('button', { class: 'btn ghost', onclick: () => { const u = ok(); if (u) { close(); serverStream({ url: u }, 'YouTube'); } } }, 'Stream without saving'),
      el('button', { class: 'btn primary', onclick: () => { const u = ok(); if (u) { close(); downloadThenPlay(u); } } }, icon('download'), 'Download & keep')]);
    setTimeout(() => input.focus(), 0);
  }
  async function downloadThenPlay(url) {
    stopSource();
    S.notice = 'Looking up the video…';
    S.source = { label: 'downloading…', stop: () => { S.notice = ''; } };
    renderControls(); renderSide();
    try {
      const job = await startDownload(url);
      const done = await waitForJob(job.id, (j) => { if (alive && S.source?.label === 'downloading…') S.notice = `${j.message}${j.progress ? ` (${Math.round(j.progress * 100)}%)` : ''}`; });
      if (!alive || S.source?.label !== 'downloading…') return;
      if (done.state === 'error') { S.notice = ''; S.source = null; renderControls(); toast(done.message, 'error', 10000); return; }
      playStored(done.video_id, done.title || 'YouTube');
    } catch (err) {
      S.notice = ''; S.source = null; renderControls(); toast(err.message, 'error', 8000);
    }
  }
  function stopSource() {
    if (S.source) S.source.stop();
    S.source = null; S.streamBitmap = null; S.result = null; S.notice = ''; S.onPaused = null; S.paused = false;
    S.pos = null; S.userPaused = false; S.scrubbing = false; S.wideOnly = false; S.shotMarks = []; S.shotsInfo = null; S.marksDirty = true; S.resumeAt = null;
  }
  function toggleWideOnly() {
    if (S.hasShots === false) { findShots(); return; }
    if (S.hasShots === 'running') { toast('Still sorting the camera shots: see Videos on the home page', 'info'); return; }
    S.widePref = !S.widePref;
    localStorage.setItem('cr.liveWideOnly', S.widePref ? '1' : '0');
    if (S.source?.kind === 'server' && S.source.payload) {
      const { payload, label } = S.source;
      const at = S.pos?.t ?? null;
      serverStream(payload, label);
      S.resumeAt = at; // pick up where it was once the new stream reports its position
      renderControls();
    }
  }

  // ------------------------------------------------------------ playback
  /** { t, duration, seekable, paused } for the current source, or null. */
  function playback() {
    const src = S.source;
    if (!src || src.label === 'downloading…') return null;
    if (src.kind === 'server') {
      const p = S.pos;
      return { t: p ? p.t : null, duration: p && p.seekable ? p.duration : null, seekable: !!(p && p.seekable), paused: S.paused, known: !!p };
    }
    const d = video.duration;
    const seekable = src.kind === 'file' && Number.isFinite(d) && d > 0;
    return { t: src.kind === 'file' ? video.currentTime : null, duration: seekable ? d : null, seekable, paused: video.paused, known: true };
  }
  function timeText(t, d) {
    if (t === null || t === undefined || !Number.isFinite(t)) return '';
    const f = (x) => fmtTime(x).replace(/\.\d$/, '');
    return d ? `${f(t)} / ${f(d)}` : f(t);
  }
  function togglePause() {
    const pb = playback();
    if (!pb || S.calibrating) return;
    if (S.source.kind === 'server') {
      S.userPaused = !S.paused;
      S.paused = S.userPaused;
      send({ type: S.paused ? 'pause' : 'resume' });
      if (S.pos) S.pos = { ...S.pos, paused: S.paused };
    } else if (video.paused) {
      video.play().catch(() => {});
    } else {
      // Freezes the picture (a camera keeps its last frame); no frames are sent while paused.
      video.pause();
    }
  }
  function setSpeed(x) {
    S.speed = x;
    video.defaultPlaybackRate = x;
    video.playbackRate = x;
    send({ type: 'speed', speed: x });
    updateTransport();
  }
  function cycleSpeed() {
    const i = SPEEDS.indexOf(S.speed ?? 1);
    setSpeed(SPEEDS[(i + 1) % SPEEDS.length]);
  }
  function seekTo(t) {
    const pb = playback();
    if (!pb || !pb.seekable) return;
    t = Math.max(0, Math.min(pb.duration ?? t, t));
    S.trails.clear();
    if (S.source.kind === 'server') {
      send({ type: 'seek', t });
      S.pos = { ...S.pos, t };
    } else {
      video.currentTime = t;
      // The server sees the jump as a cut and re-finds the court by itself.
      send({ type: 'seek_hint' });
    }
  }
  let lastT = { paused: null, mode: null, max: null };
  function updateTransport() {
    const pb = playback();
    transportBar.classList.toggle('hidden', !S.source);
    tSpeed.classList.toggle('hidden', !pb || !pb.seekable);
    const speedText = `${S.speed ?? 1}×`;
    if (tSpeed.textContent !== speedText) {
      tSpeed.textContent = speedText;
      tSpeed.classList.toggle('on', (S.speed ?? 1) !== 1);
    }
    tWide.classList.toggle('hidden', !(S.source?.kind === 'server' && S.source.payload?.video_id));
    const sorted = S.hasShots !== false && S.hasShots !== 'running';
    tWide.classList.toggle('on', S.widePref && sorted);
    tWide.setAttribute('aria-pressed', String(S.widePref && sorted));
    const pct = S.shotsInfo && !S.shotsInfo.complete && pb?.duration ? Math.round(100 * S.shotsInfo.sortedUntil / pb.duration) : null;
    const wideText = S.hasShots === false ? 'Find camera shots' : S.hasShots === 'running' ? 'Sorting shots…' : pct !== null ? `Wide shots only · sorted ${pct}%` : 'Wide shots only';
    if (tWide.dataset.text !== wideText) {
      tWide.dataset.text = wideText;
      tWide.replaceChildren(icon('scan'), wideText);
      tWide.title = S.hasShots === false
        ? 'This video is not sorted into camera shots yet, so close-ups and replays play too. Click to sort it (runs in the background), so they are skipped and each wide shot starts calibrated.'
        : 'Skip camera shots that are not wide court views. Restarts the stream.';
    }
    if (S.marksDirty || (pb && pb.duration !== lastT.marksFor)) {
      S.marksDirty = false; lastT.marksFor = pb?.duration;
      const D = pb?.duration;
      const at = (t) => `calc(7px + (100% - 14px) * ${Math.min(1, Math.max(0, t / D))})`;
      const span = (a, b) => `calc((100% - 14px) * ${Math.max(0, Math.min(1, b / D) - Math.min(1, a / D))})`;
      const SKIP = { close: 'Close-up', short: 'Too short', unknown: 'Not a court view' };
      // Skipped shots are dimmed segments; wide shots start with a tick; the part
      // not sorted yet is hatched.
      const segs = D ? S.shotMarks.filter((m) => SKIP[m.kind] && Number.isFinite(m.end)).map((m) => el('span', {
        class: 'seek-seg skip', title: `${SKIP[m.kind]} ${fmtTime(m.start)}–${fmtTime(m.end)}: skipped`, style: { left: at(m.start), width: span(m.start, m.end) } })) : [];
      const ticks = D ? S.shotMarks.filter((m) => m.start > 0.05 && m.kind === 'wide').map((m) => el('span', {
        class: 'seek-mark wide', title: `Wide shot from ${fmtTime(m.start)}`, style: { left: at(m.start) } })) : [];
      const info = S.shotsInfo;
      const todo = D && info && !info.complete ? [el('span', { class: 'seek-seg todo', title: `Not sorted into shots yet (sorting in the background): plays as it is`, style: { left: at(info.sortedUntil), width: span(info.sortedUntil, D) } })] : [];
      tMarks.replaceChildren(...segs, ...todo, ...ticks);
    }
    const paused = pb ? pb.paused : false;
    if (paused !== lastT.paused) {
      lastT.paused = paused;
      tPlay.replaceChildren(icon(paused ? 'play' : 'pause'));
      tPlay.classList.toggle('playing', !paused);
      tPlay.setAttribute('aria-label', paused ? 'Play' : 'Pause');
    }
    tPlay.disabled = !pb || S.calibrating;
    const mode = !pb || !pb.known ? 'none' : pb.seekable ? 'seek' : 'live';
    if (mode !== lastT.mode) {
      lastT.mode = mode;
      tSeek.classList.toggle('hidden', mode !== 'seek');
      tLive.classList.toggle('hidden', mode !== 'live');
    }
    if (mode === 'seek') {
      if (pb.duration !== lastT.max) { lastT.max = pb.duration; tSlider.max = pb.duration; }
      if (!S.scrubbing) {
        tSlider.value = pb.t ?? 0;
        tSlider.style.setProperty('--pct', `${(100 * (pb.t ?? 0)) / pb.duration}%`);
      } else tSlider.style.setProperty('--pct', `${(100 * +tSlider.value) / pb.duration}%`);
    }
    if (!S.scrubbing) tTime.textContent = mode === 'none' ? '' : timeText(pb.t, pb.duration);
  }
  function onKey(e) {
    if (e.target.matches('input:not([type=range]), select, textarea') || e.ctrlKey || e.metaKey || e.altKey) return;
    if (document.querySelector('.modal-wrap')) return;
    if (e.key === ' ') {
      e.preventDefault();
      // A focused button would otherwise also be clicked by the Space key.
      if (document.activeElement?.tagName === 'BUTTON') document.activeElement.blur();
      togglePause();
    } else if ((e.key === 'ArrowLeft' || e.key === 'ArrowRight') && playback()?.seekable && e.target !== tSlider) {
      e.preventDefault();
      const pb = playback();
      seekTo((S.scrubbing ? +tSlider.value : pb.t ?? 0) + (e.key === 'ArrowLeft' ? -5 : 5));
    } else if ((e.key === 's' || e.key === 'S') && playback()?.seekable) {
      cycleSpeed();
    }
  }
  document.addEventListener('keydown', onKey);

  // ------------------------------------------------------------ frame loop
  function pumpFrame() {
    if (S.serverStream || !S.source || S.calibrating || S.waiting) return;
    if (!S.ws || S.ws.readyState !== 1 || video.readyState < 2 || !video.videoWidth) return;
    if (video.paused || video.seeking) return; // paused: keep the last frame and overlay
    S.procW = Math.min(PROC_W, video.videoWidth);
    S.procH = Math.round((video.videoHeight / video.videoWidth) * S.procW);
    proc.width = S.procW; proc.height = S.procH;
    pctx.drawImage(video, 0, 0, S.procW, S.procH);
    S.waiting = true;
    S.sentAt = performance.now();
    proc.toBlob((b) => { if (b && S.ws?.readyState === 1) S.ws.send(b); else S.waiting = false; }, 'image/jpeg', 0.75);
  }

  // ------------------------------------------------------------- drawing
  const octx = overlay.getContext('2d');
  const vctx = view.getContext('2d');
  function rect() {
    const W = stage.clientWidth; const H = stage.clientHeight;
    const s = Math.min(W / S.procW, H / S.procH);
    return { s, ox: (W - S.procW * s) / 2, oy: (H - S.procH * s) / 2, W, H };
  }
  function frame() {
    if (!alive) return;
    pumpFrame();
    updateTransport();
    const dpr = window.devicePixelRatio || 1;
    const { s, ox, oy, W, H } = rect();
    for (const c of [overlay, view]) {
      if (c.width !== W * dpr || c.height !== H * dpr) { c.width = W * dpr; c.height = H * dpr; }
    }
    vctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    vctx.clearRect(0, 0, W, H);
    const showView = S.calibrating || S.serverStream;
    view.style.display = showView ? 'block' : 'none';
    video.style.display = showView ? 'none' : 'block';
    if (S.calibrating && S.calImage) vctx.drawImage(S.calImage, ox, oy, S.procW * s, S.procH * s);
    else if (S.serverStream && S.streamBitmap) vctx.drawImage(S.streamBitmap, ox, oy, S.procW * s, S.procH * s);
    octx.setTransform(dpr, 0, 0, dpr, 0, 0);
    octx.clearRect(0, 0, W, H);
    if (S.calibrating) drawCalibration(s, ox, oy);
    else if (S.result) drawOverlay(s, ox, oy);
    drawRadar();
    picker.classList.toggle('hidden', !!S.source);
    banner.textContent = S.notice && !S.calibrating ? S.notice : !S.source ? '' : S.calibrating ? 'Calibrating: pick a landmark on the right, click it in the picture. 4+ points, spread out.' :
      S.result && !S.result.calibrated && S.auto ? 'No court in view: waiting for a wide shot (or press “Calibrate” to click the court lines)' :
      S.result && !S.result.calibrated ? 'Detecting. Press “Calibrate” to map the picture onto the court and turn on tracking and stats.' : '';
    banner.classList.toggle('hidden', !banner.textContent);
    requestAnimationFrame(frame);
  }

  function colour(team) {
    const tc = S.result?.team_colours || {};
    if (team === 'home') return tc.home || '#E4572E';
    if (team === 'away') return tc.away || '#2E86DE';
    if (team === 'referee') return '#d9dde3';
    return GREY;
  }

  function drawOverlay(s, ox, oy) {
    const r = S.result;
    const P = ([u, v]) => [ox + u * s, oy + v * s];
    const Hi = r.H && r.calibrated ? inv3(r.H) : null;  // no court in view: draw none
    const C2I = (x, y) => { const q = applyH(Hi, [x, y]); return q[2] > 0 ? P(q) : null; };
    octx.lineCap = 'round';
    if (Hi && S.show.lines) {
      octx.strokeStyle = 'rgba(0,255,200,0.55)';
      octx.lineWidth = 1.5;
      for (const line of courtLines()) {
        const pts = line.closed ? [...line.pts, line.pts[0]] : line.pts;
        octx.beginPath();
        let pen = false;
        for (let i = 0; i < pts.length; i++) {
          const a = pts[i]; const b = pts[Math.min(pts.length - 1, i + 1)];
          const n = i === pts.length - 1 ? 1 : Math.max(1, Math.ceil(Math.hypot(b[0] - a[0], b[1] - a[1]) / 3));
          for (let k = 0; k < n; k++) {
            const q = C2I(a[0] + ((b[0] - a[0]) * k) / n, a[1] + ((b[1] - a[1]) * k) / n);
            if (!q) { pen = false; continue; }
            if (pen) octx.lineTo(...q); else { octx.moveTo(...q); pen = true; }
          }
        }
        octx.stroke();
      }
    }
    if (Hi && S.show.hull) {
      for (const team of ['home', 'away']) {
        const pts = r.players.filter((p) => p.team === team).map((p) => [p.x, p.y]);
        if (pts.length < 3) continue;
        const hull = convexHull(pts).map(([x, y]) => C2I(x, y)).filter(Boolean);
        octx.fillStyle = rgba(colour(team), 0.15);
        octx.strokeStyle = rgba(colour(team), 0.8);
        octx.setLineDash([6, 5]);
        octx.beginPath(); hull.forEach((q, i) => (i ? octx.lineTo(...q) : octx.moveTo(...q))); octx.closePath();
        octx.fill(); octx.stroke(); octx.setLineDash([]);
      }
    }
    if (Hi && S.show.trails) {
      for (const p of r.players) {
        const tr = S.trails.get(p.id);
        if (!tr || tr.length < 2) continue;
        octx.strokeStyle = rgba(colour(p.team), 0.7);
        octx.lineWidth = 3;
        octx.beginPath();
        tr.forEach(([x, y], i) => { const q = C2I(x, y); if (q) (i ? octx.lineTo(...q) : octx.moveTo(...q)); });
        octx.stroke();
      }
    }
    if (Hi && S.show.lanes && r.owner) {
      const h = r.players.find((p) => p.id === r.owner);
      if (h) {
        const opp = r.players.filter((p) => p.team !== h.team && (p.team === 'home' || p.team === 'away'));
        for (const m of r.players.filter((p) => p.team === h.team && p.id !== h.id)) {
          let open = Infinity;
          for (const d of opp) open = Math.min(open, pointSegmentDistance([d.x, d.y], [h.x, h.y], [m.x, m.y]));
          octx.strokeStyle = open >= 6 ? '#2ecc71' : open >= 3 ? '#f1c40f' : '#e74c3c';
          octx.lineWidth = 3;
          const a = C2I(h.x, h.y); const b = C2I(m.x, m.y);
          if (a && b) { octx.beginPath(); octx.moveTo(...a); octx.lineTo(...b); octx.stroke(); }
        }
      }
    }
    for (const p of r.players) {
      const c = colour(p.team);
      const sel = S.selected === p.id;
      const [x1, y1] = P([p.box[0], p.box[1]]);
      const [x2, y2] = P([p.box[2], p.box[3]]);
      if (Hi && S.show.rings) {
        const ring = [];
        for (let k = 0; k <= 24; k++) { const a = (k / 24) * 2 * Math.PI; const q = C2I(p.x + 1.6 * Math.cos(a), p.y + 1.6 * Math.sin(a)); if (q) ring.push(q); }
        octx.strokeStyle = sel ? '#ffe14d' : c;
        octx.fillStyle = rgba(c === GREY ? '#888888' : c, 0.25);
        octx.lineWidth = sel ? 4 : 2.5;
        octx.beginPath(); ring.forEach((q, i) => (i ? octx.lineTo(...q) : octx.moveTo(...q))); octx.closePath();
        octx.fill(); octx.stroke();
        if (r.owner === p.id) { octx.strokeStyle = '#ff8c1a'; octx.lineWidth = 2; octx.setLineDash([4, 3]); octx.stroke(); octx.setLineDash([]); }
      }
      if (S.show.boxes) {
        octx.strokeStyle = sel ? '#ffe14d' : c;
        octx.lineWidth = sel ? 3 : 1.5;
        octx.strokeRect(x1, y1, x2 - x1, y2 - y1);
      }
      let label = `${p.id}`;
      if (S.show.labels === 'speed' && p.speed_mph !== null) label += ` · ${p.speed_mph.toFixed(0)} mph`;
      if (S.show.labels === 'dist') label += ` · ${p.dist_ft} ft`;
      if (S.show.labels !== 'off') {
        octx.font = '700 12px Inter, system-ui, sans-serif';
        const w = octx.measureText(label).width + 10;
        octx.fillStyle = sel ? '#ffe14d' : c;
        octx.fillRect((x1 + x2) / 2 - w / 2, y1 - 18, w, 16);
        octx.fillStyle = p.team === 'away' || p.team === 'referee' || p.team === 'unknown' ? '#111' : '#fff';
        octx.textAlign = 'center'; octx.textBaseline = 'middle';
        octx.fillText(label, (x1 + x2) / 2, y1 - 10);
      }
    }
    if (r.ball?.box) {
      const [x1, y1] = P([r.ball.box[0], r.ball.box[1]]);
      const [x2, y2] = P([r.ball.box[2], r.ball.box[3]]);
      octx.strokeStyle = '#ff8c1a'; octx.lineWidth = 3;
      octx.beginPath(); octx.arc((x1 + x2) / 2, (y1 + y2) / 2, Math.min(28, Math.max(8, (x2 - x1) * 0.9)), 0, 2 * Math.PI); octx.stroke();
      if (r.ball.at_rim) {
        octx.fillStyle = '#ff8c1a'; octx.font = '800 13px Inter, system-ui'; octx.textAlign = 'center';
        octx.fillText(`AT RIM · ${r.ball.z} ft`, (x1 + x2) / 2, y1 - 14);
      }
    }
    if (r.lost) { octx.fillStyle = '#ff5d5d'; octx.font = '700 13px Inter'; octx.textAlign = 'left'; octx.fillText('Camera motion lost: recalibrate if the overlay drifts', ox + 10, oy + 22); }
  }

  function drawRadar() {
    if (!S.show.radar || !radarBox.isConnected) return;
    const on = !!S.result?.calibrated;
    radarNote.classList.toggle('hidden', on);
    const c = radar.getContext('2d');
    const W = radar.width; const H = radar.height;
    const s = Math.min((W - 12) / 94, (H - 12) / 50);
    const X = (x) => W / 2 + x * s; const Y = (y) => H / 2 + y * s;
    c.clearRect(0, 0, W, H);
    c.fillStyle = 'rgba(12,17,24,0.85)'; c.fillRect(0, 0, W, H);
    c.fillStyle = '#b97f48'; c.fillRect(X(-47), Y(-25), 94 * s, 50 * s);
    c.strokeStyle = 'rgba(255,255,255,0.8)'; c.lineWidth = 2;
    for (const line of courtLines()) {
      c.beginPath();
      (line.closed ? [...line.pts, line.pts[0]] : line.pts).forEach(([x, y], i) => (i ? c.lineTo(X(x), Y(y)) : c.moveTo(X(x), Y(y))));
      c.stroke();
    }
    const r = S.result;
    if (!on) return;
    for (const p of r.players) {
      c.fillStyle = colour(p.team);
      c.beginPath(); c.arc(X(p.x), Y(p.y), S.selected === p.id ? 11 : 8, 0, 2 * Math.PI); c.fill();
      c.strokeStyle = r.owner === p.id ? '#ff8c1a' : '#fff'; c.lineWidth = r.owner === p.id ? 4 : 2; c.stroke();
    }
    if (r.ball && r.ball.x !== undefined) { c.fillStyle = '#ff8c1a'; c.beginPath(); c.arc(X(r.ball.x), Y(r.ball.y), 6, 0, 2 * Math.PI); c.fill(); }
  }

  function updateTrails(r) {
    const now = r.t;
    for (const p of r.players) {
      if (!S.trails.has(p.id)) S.trails.set(p.id, []);
      const tr = S.trails.get(p.id);
      tr.push([p.x, p.y, now]);
      while (tr.length && now - tr[0][2] > 2) tr.shift();
    }
    for (const [id, tr] of S.trails) if (!tr.length || now - tr[tr.length - 1][2] > 2) S.trails.delete(id);
  }

  // ---------------------------------------------------------- calibration
  function startCalibration() {
    if (!S.source) { toast('Start a source first', 'error'); return; }
    const c = document.createElement('canvas');
    if (S.serverStream && !S.paused) {
      if (!S.streamBitmap) { toast('Waiting for the first frame', 'error'); return; }
      // Pause the server so the frame we calibrate on is the one it tracks from.
      S.paused = true;
      S.onPaused = () => startCalibration();
      send({ type: 'pause' });
      return;
    }
    if (S.serverStream) {
      c.width = S.procW; c.height = S.procH;
      c.getContext('2d').drawImage(S.streamBitmap, 0, 0);
    } else {
      S.procW = Math.min(PROC_W, video.videoWidth); S.procH = Math.round((video.videoHeight / video.videoWidth) * S.procW);
      c.width = S.procW; c.height = S.procH;
      c.getContext('2d').drawImage(video, 0, 0, S.procW, S.procH);
    }
    S.calImage = c;
    S.calibrating = true;
    S.calSize = [S.procW, S.procH];
    renderControls(); renderSide();
  }
  function calFit() {
    const names = Object.keys(S.calPoints).filter((n) => LM.get(n)?.z === 0);
    if (names.length < 4) return null;
    return fitHomography(names.map((n) => S.calPoints[n]), names.map((n) => [LM.get(n).x, LM.get(n).y]));
  }
  function drawCalibration(s, ox, oy) {
    const H = calFit();
    const P = ([u, v]) => [ox + u * s, oy + v * s];
    if (H) {
      const Hi = inv3(H);
      octx.strokeStyle = 'rgba(0,255,200,0.9)'; octx.lineWidth = 1.5;
      for (const line of courtLines()) {
        const pts = line.closed ? [...line.pts, line.pts[0]] : line.pts;
        octx.beginPath();
        let pen = false;
        for (let i = 0; i < pts.length; i++) {
          const a = pts[i]; const b = pts[Math.min(pts.length - 1, i + 1)];
          const n = i === pts.length - 1 ? 1 : Math.max(1, Math.ceil(Math.hypot(b[0] - a[0], b[1] - a[1]) / 3));
          for (let k = 0; k < n; k++) {
            const q = applyH(Hi, [a[0] + ((b[0] - a[0]) * k) / n, a[1] + ((b[1] - a[1]) * k) / n]);
            if (q[2] <= 0) { pen = false; continue; }
            const pq = P(q);
            if (pen) octx.lineTo(...pq); else { octx.moveTo(...pq); pen = true; }
          }
        }
        octx.stroke();
      }
    }
    for (const [n, uv] of Object.entries(S.calPoints)) {
      const [x, y] = P(uv);
      octx.fillStyle = n === S.calActive ? '#ffe14d' : '#00ffc8';
      octx.beginPath(); octx.arc(x, y, 5, 0, 2 * Math.PI); octx.fill();
      octx.strokeStyle = '#000'; octx.stroke();
    }
  }
  overlay.addEventListener('pointerdown', (e) => {
    const r = overlay.getBoundingClientRect();
    const x = e.clientX - r.left; const y = e.clientY - r.top;
    const { s, ox, oy } = rect();
    const u = (x - ox) / s; const v = (y - oy) / s;
    if (S.calibrating) {
      if (e.button === 2) return;
      S.calPoints[S.calActive] = [u, v];
      const names = landmarks.map((l) => l.name);
      const i = names.indexOf(S.calActive);
      S.calActive = [...names.slice(i + 1), ...names.slice(0, i)].find((n) => !(n in S.calPoints)) || S.calActive;
      renderSide();
      return;
    }
    // Select a player by clicking his box.
    const hit = S.result?.players.find((p) => u >= p.box[0] && u <= p.box[2] && v >= p.box[1] && v <= p.box[3]);
    S.selected = hit ? hit.id : null;
    renderSide();
  });
  overlay.addEventListener('contextmenu', (e) => {
    e.preventDefault();
    if (!S.calibrating) return;
    const r = overlay.getBoundingClientRect();
    const { s, ox, oy } = rect();
    const u = (e.clientX - r.left - ox) / s; const v = (e.clientY - r.top - oy) / s;
    let best = null; let bd = 12 / s;
    for (const [n, p] of Object.entries(S.calPoints)) { const d = Math.hypot(p[0] - u, p[1] - v); if (d < bd) { bd = d; best = n; } }
    if (best) { delete S.calPoints[best]; renderSide(); }
  });
  function applyCalibration() {
    if (!calFit()) { toast('Place at least 4 floor landmarks first', 'error'); return; }
    send({ type: 'calibrate', points: S.calPoints, width: S.calSize[0], height: S.calSize[1] });
    if (S.serverStream && !S.userPaused) { S.paused = false; send({ type: 'resume' }); }
    // Anchor the server's camera-motion tracking on the exact frozen frame
    // (server-side streams anchor on their next frame instead).
    if (!S.serverStream) {
    S.waiting = true;
    S.sentAt = performance.now();
    S.calImage.toBlob((b) => { if (b && S.ws?.readyState === 1) S.ws.send(b); else S.waiting = false; }, 'image/jpeg', 0.85);
    }
    S.calibrating = false;
    S.trails.clear();
    renderControls(); renderSide();
  }

  // -------------------------------------------------------------- panels
  const LAYERS = [['boxes', 'Boxes'], ['lines', 'Court lines'], ['rings', 'Floor rings'], ['trails', 'Trails'], ['lanes', 'Pass lanes'], ['hull', 'Spacing'], ['radar', 'Radar']];
  function layerItems() {
    return [
      { heading: 'Overlay layers' },
      ...LAYERS.map(([key, label]) => ({ label, checked: !!S.show[key], onClick: () => { S.show[key] = !S.show[key]; renderControls(); } })),
      { sep: true },
      { label: 'Labels', value: S.show.labels, options: ['speed', 'dist', 'id', 'off'].map((v) => [v, v]), onPick: (v) => { S.show.labels = v; renderControls(); } },
    ];
  }
  function renderControls() {
    const nOn = LAYERS.filter(([k]) => S.show[k]).length + (S.show.labels !== 'off' ? 1 : 0);
    const layersBtn = el('button', { class: 'btn sm has-menu', title: 'Overlay layers', 'aria-haspopup': 'menu',
      onclick: (e) => menu(layersBtn, layerItems, { key: 'live-layers', align: 'end', focus: e.detail === 0 }) },
    icon('layers'), el('span', {}, 'Layers'), el('span', { class: 'count' }, nOn), icon('chevron-down', { class: 'caret' }));
    const moreBtn = el('button', { class: 'icon-btn', title: 'More actions', 'aria-label': 'More actions', 'aria-haspopup': 'menu',
      onclick: (e) => menu(moreBtn, [
        { icon: 'refresh-ccw', label: 'Reset stats', hint: 'Possession, passes and distances start again', onClick: () => send({ type: 'reset' }) },
      ], { key: 'live-more', align: 'end', focus: e.detail === 0 }) }, icon('ellipsis'));
    tSource.replaceChildren(S.source ? el('span', { class: 'source-pill', title: S.source.label }, icon(S.source.kind === 'file' ? 'file-video-camera' : S.source.kind === 'server' ? 'hard-drive' : 'radio'),
      el('span', { class: 'sp-label' }, S.source.label),
      el('button', { class: 'icon-btn small', title: `Stop (${S.source.label})`, 'aria-label': 'Stop source', onclick: () => { stopSource(); renderControls(); } }, icon('square'))) : '');
    controls.replaceChildren(
      el('div', { class: 'transport' },
        menuButton({ label: S.source ? 'Source' : 'Choose source', iconName: 'radio', cls: `btn sm ${S.source ? '' : 'primary'}`, key: 'live-source', items: sourceItems, title: 'Camera, screen share, video file, YouTube, stored video or stream URL' }),
        el('span', { class: 'grow' }),
        S.calibrating ? el('button', { class: 'btn ghost sm', onclick: () => { S.calibrating = false; if (S.serverStream && S.paused && !S.userPaused) { S.paused = false; send({ type: 'resume' }); } renderControls(); renderSide(); } }, 'Cancel') : null,
        S.calibrating ? el('button', { class: 'btn primary sm', onclick: applyCalibration }, icon('check'), 'Apply calibration') :
          el('button', { class: `btn sm ${S.source ? 'primary' : ''}`, onclick: startCalibration, disabled: !S.source }, icon('crosshair'), 'Calibrate'),
        caps.autocal ? el('button', {
          class: `btn sm toggle ${S.auto ? 'on' : ''}`, onclick: () => send({ type: 'autocalibrate', on: !S.auto }), 'aria-pressed': String(!!S.auto),
          title: 'Find the court lines automatically at the start, after camera cuts and every few seconds. A hand calibration still wins.',
        }, icon('sparkles'), S.auto ? 'Auto court: on' : 'Auto court: off') : null,
        S.calibrating ? null : el('span', { class: 'vsep' }),
        el('button', { class: `btn sm ${S.recording ? 'recording' : ''}`, disabled: !S.source, onclick: () => send({ type: 'record', on: !S.recording }), title: 'Record tracking for the replay viewer' }, icon(S.recording ? 'square' : 'circle-dot'), S.recording ? 'Recording' : 'Record'),
        el('button', { class: 'btn sm', onclick: () => send({ type: 'save', title: `Live ${new Date().toLocaleString()}` }), title: 'Save what was recorded as a clip' }, icon('save'), 'Save clip'),
        S.calibrating ? null : el('span', { class: 'vsep' }),
        layersBtn,
        moreBtn));
    reanchorMenu('live-layers', layersBtn);
  }

  function renderSide() {
    if (S.calibrating) {
      const names = Object.keys(S.calPoints).filter((n) => LM.get(n)?.z === 0);
      side.replaceChildren(el('div', { class: 'side-body' },
        el('h4', {}, 'Calibrate the live picture'),
        el('p', { class: 'note' }, 'The picture is frozen. Choose a landmark, click it in the picture (right-click removes). Green lines preview the fit. The camera may pan afterwards: the server follows it.'),
        el('div', { class: names.length >= 4 ? 'ok' : 'warn' }, `${names.length} floor landmarks placed${names.length >= 4 ? '' : ' (need 4+)'}`),
        landmarkPicker(landmarks, { active: S.calActive, openGroups: S.calOpen, placed: (n) => n in S.calPoints, onPick: (n) => { S.calActive = n; renderSide(); } })));
      return;
    }
    const r = S.result;
    const fps = S.fpsTimes.length > 1 ? (S.fpsTimes.length - 1) / ((S.fpsTimes[S.fpsTimes.length - 1] - S.fpsTimes[0]) / 1000) : 0;
    const body = el('div', { class: 'side-body' });
    body.append(el('h4', {}, 'Performance'), el('div', { class: 'perf' },
      el('div', {}, el('b', {}, fps ? fps.toFixed(1) : '–'), el('small', {}, 'overlay fps')),
      el('div', {}, el('b', {}, r ? `${r.proc_ms}` : '–'), el('small', {}, 'ms / frame on server')),
      el('div', {}, el('b', {}, S.serverStream ? '–' : S.latency ? `${Math.round(S.latency)}` : '–'), el('small', {}, 'ms round trip'))));
    if (S.show.radar && S.source) body.append(el('h4', {}, 'Minimap'), radarBox);
    if (caps.live === false) body.append(el('div', { class: 'warn' }, `${caps.extract_detail} Live overlay needs the detector (the default "full" Docker image has it).`));
    const dev = deviceLabel(caps.compute);
    if (dev) body.append(el('div', { class: 'calib-line' }, el('small', {}, 'Detector: '), el('b', {}, dev)));
    if (!r) {
      body.append(el('p', { class: 'note' }, 'Sources: your camera, a shared screen or browser tab (for example a live game playing in another tab), a local video file played in real time, a YouTube link (downloaded and kept, or streamed), a video stored on the server, or a stream URL (RTSP/RTMP/HLS) the server reads directly. Then calibrate once on a wide shot.'));
      side.replaceChildren(body);
      return;
    }
    if (r.calib) body.append(el('div', { class: 'calib-line' }, el('small', {}, 'Court: '),
      el('b', {}, r.calib.source === 'auto' ? `found automatically${r.calib.score != null ? ` (${r.calib.score.toFixed(2)})` : ''}` : r.calib.source === 'manual' ? 'calibrated by hand' : 'not found yet')));
    const st = r.stats;
    const hp = st.possession.home; const ap = st.possession.away;
    body.append(
      el('h4', {}, 'Possession'),
      el('div', { class: 'cmp-bar big' },
        el('span', { style: { width: `${(ap ?? 0.5) * 100}%`, background: colour('away') } }),
        el('span', { style: { width: `${(hp ?? 0.5) * 100}%`, background: colour('home') } })),
      el('div', { class: 'cmp-head small' }, el('span', {}, `Away ${ap === null ? '–' : Math.round(ap * 100)}%`), el('span', {}, `Home ${hp === null ? '–' : Math.round(hp * 100)}%`)),
      el('div', { class: 'stat-grid' },
        ...[['Passes', 'passes'], ['Turnovers', 'turnovers']].flatMap(([label, k]) => ['away', 'home'].map((t) => el('div', {}, el('small', {}, `${label} · ${t}`), el('b', {}, st[k][t])))),
        ...['away', 'home'].map((t) => el('div', {}, el('small', {}, `Spacing · ${t}`), el('b', {}, st.spacing[t] ? `${st.spacing[t]} ft²` : '–'))),
        ...['away', 'home'].map((t) => el('div', {}, el('small', {}, `On court · ${t}`), el('b', {}, st.on_court[t])))),
      el('h4', {}, 'Players in view'),
      el('table', { class: 'box' },
        el('thead', {}, el('tr', {}, el('th', {}, 'ID'), el('th', {}, 'Team'), el('th', {}, 'mph'), el('th', {}, 'ft run'))),
        el('tbody', {}, [...r.players].sort((a, b) => (b.speed_mph ?? -1) - (a.speed_mph ?? -1)).map((p) => el('tr', {
          class: S.selected === p.id ? 'sel' : '', onclick: () => { S.selected = p.id; renderSide(); },
        }, el('td', {}, el('span', { class: 'dot', style: { background: colour(p.team) } }), ` ${p.id}`), el('td', {}, p.team),
        el('td', {}, p.speed_mph ?? '–'), el('td', {}, p.dist_ft))))),
      el('p', { class: 'note' }, 'IDs are tracker identities, not real names. Teams come from shirt colours and settle after a few seconds. Record, then save, to open the session in the full replay viewer.'));
    side.replaceChildren(body);
  }

  let sideTimer = 0;
  const origRender = renderSide;
  // Throttle side-panel rebuilds to ~4 per second.
  // eslint-disable-next-line no-func-assign
  renderSide = () => { const now = performance.now(); if (S.calibrating || now - sideTimer > 250) { sideTimer = now; origRender(); } };

  renderControls();
  origRender();
  requestAnimationFrame(frame);
  if (start?.kind === 'video') {
    api(`/api/videos/${encodeURIComponent(start.value)}`).then((v) => playStored(v.id, v.filename || v.id)).catch((err) => toast(err.message, 'error'));
  } else if (start?.kind === 'youtube') youtubeDialog(start.value);
  return () => { alive = false; document.removeEventListener('keydown', onKey); stopSource(); if (S.ws) S.ws.close(); };
}

// "Apple M2 Pro (Metal)", "NVIDIA L4", "CPU": where the detector runs.
/** A chip saying where the detector runs: GPU (CUDA or Apple) or CPU. */
function deviceChip(caps) {
  const c = caps?.compute;
  const kind = c?.device ? String(c.device).split(':')[0] : null;
  const gpu = kind === 'cuda' || kind === 'mps';
  const text = !kind ? (caps?.live === false ? 'No detector' : 'Device unknown') : gpu ? 'GPU' : 'CPU';
  const name = deviceLabel(c);
  const title = !kind
    ? (caps?.live === false ? 'The detector is not installed in this server' : 'The server did not report its device (an inference service may still be starting)')
    : `Detector runs on ${name}${gpu ? '' : '. A GPU (NVIDIA, or Apple M-series with scripts/mac-inference.sh) makes the overlay much faster.'}`;
  return el('span', { class: `device-chip ${gpu ? 'gpu' : kind ? 'cpu' : 'none'}`, title },
    icon('cpu'), el('b', {}, text), name && name !== text ? el('small', {}, name.replace(/ \(inference service\)$/, '')) : null);
}

function deviceLabel(c) {
  if (!c || !c.device) return null;
  const kind = String(c.device).split(':')[0];
  const gpu = (c.gpus || [])[0];
  const name = kind === 'cpu' ? 'CPU' : gpu ? gpu.name : kind.toUpperCase();
  return c.inference === 'remote' ? `${name} (inference service)` : name;
}
