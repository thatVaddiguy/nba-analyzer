// Live overlay: stream frames (camera, screen/tab share, video file or a
// server-side stream URL) to the server and draw tracking + stats on top.

import { applyH, fitHomography, inv3 } from './calibrate.js';
import { courtLines } from './court.js';
import { convexHull, pointSegmentDistance } from './model.js';
import { api, el, modal, rgba, toast } from './util.js';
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
    show: { boxes: true, labels: 'speed', lines: true, rings: true, lanes: false, trails: true, radar: true, hull: false },
    trails: new Map(), auto: caps.autocal !== false,
  };
  let alive = true;

  const video = el('video', { muted: true, playsinline: true, autoplay: true, class: 'live-video' });
  video.muted = true;
  const view = el('canvas', { class: 'live-view' });
  const overlay = el('canvas', { class: 'live-overlay' });
  const radar = el('canvas', { class: 'radar', width: 280, height: 160 });
  const banner = el('div', { class: 'live-banner' });
  const stage = el('div', { class: 'live-stage' }, video, view, overlay, radar, banner);
  const side = el('aside', { class: 'side live-side' });
  const controls = el('div', { class: 'controls live-controls' });
  root.replaceChildren(el('div', { class: 'replay live' },
    el('header', { class: 'topbar' },
      el('a', { class: 'brand', href: '#/' }, el('span', { class: 'logo' }, '◉'), 'court-replay'),
      el('div', { class: 'clip-title' }, 'Live overlay'),
      el('div', { class: 'top-actions' }, el('span', { class: 'status-dot', id: 'live-status' }, 'offline'))),
    el('div', { class: 'replay-body' }, el('div', { class: 'replay-main' }, stage, controls), side)));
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
          if (msg.recalibrated.after !== 'check') toast(`${why} automatically (score ${msg.recalibrated.score.toFixed(2)})`, 'ok', 2500);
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
    S.source = { label, stop: () => stream.getTracks().forEach((t) => t.stop()) };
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
      S.source = { label: f.name, stop: () => { video.pause(); URL.revokeObjectURL(video.src); } };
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
    send({ type: 'stream', every: 1, ...payload });
    S.source = { label, stop: () => send({ type: 'stop_stream' }) };
    renderControls(); renderSide();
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
        el('div', { class: 'vp-actions' }, el('button', { class: 'btn small primary', onclick: () => { close(); playStored(v.id, v.filename); } }, '▶ Play with overlay'))))))
      : el('p', { class: 'note' }, 'No stored videos yet. Paste a YouTube link with “▶ YouTube”, or upload footage from the library.'));
  }
  function youtubeDialog(initial = '') {
    const input = el('input', { type: 'url', class: 'vp-input', placeholder: 'https://www.youtube.com/watch?v=…', value: initial });
    const ok = () => { const u = input.value.trim(); if (YT_RE.test(u)) return u; toast('Paste a YouTube video link', 'error'); return null; };
    const close = modal('YouTube link', el('div', {},
      input,
      el('p', { class: 'note' }, 'Download & keep saves the video on this server (listed under Videos in the library, delete it there any time) and plays it with the overlay. Stream plays it without saving, which is the only option for a live broadcast. Only use footage you have the rights to.')),
    [el('button', { class: 'btn ghost', onclick: () => { const u = ok(); if (u) { close(); serverStream({ url: u }, 'YouTube'); } } }, 'Stream without saving'),
      el('button', { class: 'btn primary', onclick: () => { const u = ok(); if (u) { close(); downloadThenPlay(u); } } }, '⤓ Download & keep')]);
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
  }

  // ------------------------------------------------------------ frame loop
  function pumpFrame() {
    if (S.serverStream || !S.source || S.calibrating || S.waiting) return;
    if (!S.ws || S.ws.readyState !== 1 || video.readyState < 2 || !video.videoWidth) return;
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
    banner.textContent = S.notice && !S.calibrating ? S.notice : !S.source ? 'Pick a source below to start.' : S.calibrating ? 'Calibrating: pick a landmark on the right, click it in the picture. 4+ points, spread out.' :
      S.result && !S.result.calibrated && S.auto ? 'Looking for the court lines… (or press “Calibrate” to click them)' :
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
    const Hi = r.H ? inv3(r.H) : null;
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
    radar.style.display = S.show.radar && S.result?.calibrated ? 'block' : 'none';
    if (radar.style.display === 'none') return;
    const c = radar.getContext('2d');
    const W = radar.width; const H = radar.height;
    const s = Math.min((W - 12) / 94, (H - 12) / 50);
    const X = (x) => W / 2 + x * s; const Y = (y) => H / 2 + y * s;
    c.clearRect(0, 0, W, H);
    c.fillStyle = 'rgba(12,17,24,0.85)'; c.fillRect(0, 0, W, H);
    c.fillStyle = '#b97f48'; c.fillRect(X(-47), Y(-25), 94 * s, 50 * s);
    c.strokeStyle = 'rgba(255,255,255,0.8)'; c.lineWidth = 1;
    for (const line of courtLines()) {
      c.beginPath();
      (line.closed ? [...line.pts, line.pts[0]] : line.pts).forEach(([x, y], i) => (i ? c.lineTo(X(x), Y(y)) : c.moveTo(X(x), Y(y))));
      c.stroke();
    }
    const r = S.result;
    for (const p of r.players) {
      c.fillStyle = colour(p.team);
      c.beginPath(); c.arc(X(p.x), Y(p.y), S.selected === p.id ? 6 : 4.5, 0, 2 * Math.PI); c.fill();
      c.strokeStyle = r.owner === p.id ? '#ff8c1a' : '#fff'; c.lineWidth = r.owner === p.id ? 2.5 : 1; c.stroke();
    }
    if (r.ball && r.ball.x !== undefined) { c.fillStyle = '#ff8c1a'; c.beginPath(); c.arc(X(r.ball.x), Y(r.ball.y), 3, 0, 2 * Math.PI); c.fill(); }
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
    if (S.serverStream) { S.paused = false; send({ type: 'resume' }); }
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
  function renderControls() {
    const chip = (label, key, cycle) => el('button', {
      class: `chip ${cycle ? (S.show[key] !== 'off' ? 'on' : '') : S.show[key] ? 'on' : ''}`,
      onclick: () => { S.show[key] = cycle ? cycle[(cycle.indexOf(S.show[key]) + 1) % cycle.length] : !S.show[key]; renderControls(); },
    }, cycle ? `${label}: ${S.show[key]}` : label);
    controls.replaceChildren(
      el('div', { class: 'transport' },
        el('button', { class: 'btn', onclick: camera }, '📷 Camera'),
        el('button', { class: 'btn', onclick: screen, title: 'Share a browser tab or window playing a live game' }, '🖥 Screen / tab'),
        el('button', { class: 'btn', onclick: file }, '🎞 Video file'),
        el('button', { class: 'btn', onclick: () => youtubeDialog(), title: 'Download a YouTube video (or stream it) and overlay it' }, '▶ YouTube'),
        el('button', { class: 'btn', onclick: storedDialog, title: 'Videos stored on the server (YouTube downloads and uploads)' }, '▤ Stored video'),
        el('button', { class: 'btn', onclick: streamUrl, title: 'RTSP / RTMP / HLS / HTTP stream read by the server' }, '🔗 Stream URL'),
        S.source ? el('button', { class: 'btn ghost', onclick: () => { stopSource(); renderControls(); } }, `■ Stop (${S.source.label})`) : null,
        el('span', { class: 'sep' }),
        S.calibrating ? el('button', { class: 'btn primary', onclick: applyCalibration }, '✓ Apply calibration') :
          el('button', { class: 'btn primary', onclick: startCalibration, disabled: !S.source }, '⌖ Calibrate'),
        caps.autocal ? el('button', {
          class: `btn ${S.auto ? 'on' : ''}`, onclick: () => send({ type: 'autocalibrate', on: !S.auto }),
          title: 'Find the court lines automatically at the start, after camera cuts and every few seconds. A hand calibration still wins.',
        }, S.auto ? '✨ Auto court: on' : '✨ Auto court: off') : null,
        S.calibrating ? el('button', { class: 'btn ghost', onclick: () => { S.calibrating = false; if (S.serverStream && S.paused) { S.paused = false; send({ type: 'resume' }); } renderControls(); renderSide(); } }, 'Cancel') : null,
        el('button', { class: `btn ${S.recording ? 'recording' : ''}`, disabled: !S.source, onclick: () => send({ type: 'record', on: !S.recording }), title: 'Record tracking for the replay viewer' }, S.recording ? '■ Recording' : '● Record'),
        el('button', { class: 'btn', onclick: () => send({ type: 'save', title: `Live ${new Date().toLocaleString()}` }), title: 'Save what was recorded as a clip' }, '💾 Save clip'),
        el('button', { class: 'btn ghost', onclick: () => send({ type: 'reset' }) }, '↺ Reset stats')),
      el('div', { class: 'layers' },
        chip('Boxes', 'boxes'), chip('Labels', 'labels', ['speed', 'dist', 'id', 'off']), chip('Court lines', 'lines'), chip('Floor rings', 'rings'),
        chip('Trails', 'trails'), chip('Pass lanes', 'lanes'), chip('Spacing', 'hull'), chip('Radar', 'radar')));
  }

  function renderSide() {
    if (S.calibrating) {
      const names = Object.keys(S.calPoints).filter((n) => LM.get(n)?.z === 0);
      side.replaceChildren(el('div', { class: 'side-body' },
        el('h4', {}, 'Calibrate the live picture'),
        el('p', { class: 'note' }, 'The picture is frozen. Choose a landmark, click it in the picture (right-click removes). Green lines preview the fit. The camera may pan afterwards: the server follows it.'),
        el('div', { class: names.length >= 4 ? 'ok' : 'warn' }, `${names.length} floor landmarks placed${names.length >= 4 ? '' : ' (need 4+)'}`),
        el('div', { class: 'lm-list tall' }, landmarks.map((l) => el('button', {
          class: `lm ${l.name === S.calActive ? 'on' : ''} ${l.name in S.calPoints ? 'placed' : ''} ${l.z ? 'rim' : ''}`,
          onclick: () => { S.calActive = l.name; renderSide(); },
        }, l.label)))));
      return;
    }
    const r = S.result;
    const fps = S.fpsTimes.length > 1 ? (S.fpsTimes.length - 1) / ((S.fpsTimes[S.fpsTimes.length - 1] - S.fpsTimes[0]) / 1000) : 0;
    const body = el('div', { class: 'side-body' });
    body.append(el('div', { class: 'perf' },
      el('div', {}, el('b', {}, fps ? fps.toFixed(1) : '–'), el('small', {}, 'overlay fps')),
      el('div', {}, el('b', {}, r ? `${r.proc_ms}` : '–'), el('small', {}, 'ms / frame on server')),
      el('div', {}, el('b', {}, S.serverStream ? '–' : S.latency ? `${Math.round(S.latency)}` : '–'), el('small', {}, 'ms round trip'))));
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
  return () => { alive = false; stopSource(); if (S.ws) S.ws.close(); };
}

// "Apple M2 Pro (Metal)", "NVIDIA L4", "CPU": where the detector runs.
function deviceLabel(c) {
  if (!c || !c.device) return null;
  const kind = String(c.device).split(':')[0];
  const gpu = (c.gpus || [])[0];
  const name = kind === 'cpu' ? 'CPU' : gpu ? gpu.name : kind.toUpperCase();
  return c.inference === 'remote' ? `${name} (inference service)` : name;
}
