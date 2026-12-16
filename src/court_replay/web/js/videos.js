// Stored videos: paste a YouTube link to download and keep it, follow the
// download, then open it in the live overlay or calibrate it for a full
// replay. Uploads are listed here too. Deleting a video never touches clips
// already extracted from it (they keep their own copy).

import { api, el, fmtDuration, icon, menu, modal, toast } from './util.js';

export const YT_RE = /^https?:\/\/(?:(?:www|m|music)\.)?(?:youtube\.com\/(?:watch\?|shorts\/|live\/|embed\/)|youtu\.be\/)\S+$/i;

export function fmtBytes(n) {
  if (!n) return '';
  if (n < 1e6) return `${Math.round(n / 1e3)} KB`;
  if (n < 1e9) return `${(n / 1e6).toFixed(n < 1e7 ? 1 : 0)} MB`;
  return `${(n / 1e9).toFixed(2)} GB`;
}

/** Start a download; resolves with the job. */
export async function startDownload(url) {
  const job = await api('/api/videos/youtube', { method: 'POST', json: { url } });
  toast('Downloading. It appears in Videos when it is ready.', 'info');
  return job;
}

/** Poll a job until it finishes; onTick gets each state. */
export async function waitForJob(id, onTick = () => {}) {
  for (;;) {
    const job = await api(`/api/jobs/${encodeURIComponent(id)}`);
    onTick(job);
    if (job.state === 'done' || job.state === 'error') return job;
    await new Promise((r) => setTimeout(r, 800));
  }
}

/**
 * The Videos side panel. `caps` is /api/capabilities. Returns
 * { node, refresh, destroy }.
 */
function calibLabel(v) {
  if (!v.calibrated) return 'not calibrated';
  if (v.auto_keyframes && v.auto_keyframes === v.keyframes) return `court found${v.calibration_score != null ? ` (${v.calibration_score.toFixed(2)})` : ''}`;
  return 'calibrated';
}
/** "5 of 6 shots wide · 4 calibrated" for a video sorted into camera shots. */
function shotsBadge(v) {
  const sh = v.shots;
  if (!sh || !sh.shots) {
    return el('span', { class: 'badge muted', title: 'Camera shots not found yet: use “Find camera shots” in the … menu so the overlay can skip close-ups and replays' }, icon('scan'), 'Shots not sorted');
  }
  if (sh.complete === false) {
    return el('span', { class: 'badge', title: 'Sorting into camera shots in the background. The overlay already skips the close-ups found so far.' },
      icon('scan'), `Sorting shots · ${sh.wide} wide so far, up to ${fmtDuration(sh.sorted_s)}`);
  }
  return el('span', { class: 'badge', title: `${sh.wide_s ?? '?'} s of wide play in ${sh.total_s ?? '?'} s. Overlay and extraction use the wide shots only.` },
    icon('scan'), `${sh.wide} of ${sh.shots} shot${sh.shots === 1 ? '' : 's'} wide · ${sh.calibrated} calibrated`);
}
function calibBadge(v) {
  const label = calibLabel(v);
  return el('span', { class: `badge ${v.calibrated ? 'ok' : 'muted'}`, title: v.calibrated ? 'The court is mapped: ready for a full replay' : 'Calibrate to extract a full replay' },
    icon(v.calibrated ? 'circle-check' : 'crosshair'), label.charAt(0).toUpperCase() + label.slice(1));
}

const panelJobs = async () => (await api('/api/jobs?active=true')).filter((j) => j.kind === 'youtube' || j.kind === 'autocalibrate' || j.kind === 'wide_cut');

export function videoPanel(caps) {
  const list = el('div', { class: 'vp-list' });
  const jobsBox = el('div', { class: 'vp-jobs' });
  const input = el('input', { type: 'url', placeholder: 'Paste a YouTube link…', class: 'vp-input', autocomplete: 'off', 'aria-label': 'YouTube link' });
  const go = el('button', { class: 'btn primary', type: 'submit', title: 'Download and keep it on this server' }, icon('download'), 'Download');
  const form = el('form', { class: 'vp-form', onsubmit: (e) => { e.preventDefault(); submit(); } },
    el('div', { class: 'input-icon' }, icon('tv-minimal-play'), input), go);
  const node = el('aside', { class: 'video-panel' },
    el('div', { class: 'vp-head' }, el('h2', {}, 'Videos'), el('small', { id: 'vp-total' }, '')),
    caps.youtube === false ? el('div', { class: 'warn' }, caps.youtube_detail || 'YouTube downloads are unavailable.') : form,
    el('p', { class: 'vp-note' }, 'Stored on this server until you delete them. Only use footage you have the rights to.'),
    jobsBox, list);
  let timer = 0;
  let alive = true;
  const seen = new Set();

  async function submit() {
    const url = input.value.trim();
    if (!YT_RE.test(url)) { toast('Paste a YouTube video link (youtube.com/watch?v=…, youtu.be/…, /shorts/…, /live/…)', 'error'); return; }
    go.disabled = true;
    try {
      await startDownload(url);
      input.value = '';
      poll();
    } catch (err) {
      toast(err.message, 'error', 7000);
    } finally {
      go.disabled = false;
    }
  }

  function renderJobs(jobs) {
    jobsBox.replaceChildren(...jobs.map((j) => el('div', { class: `vp-job ${j.state}` },
      el('div', { class: 'vp-job-top' },
        el('b', {}, icon(j.kind === 'autocalibrate' ? 'crosshair' : j.kind === 'wide_cut' ? 'scan' : 'download'), el('span', {}, j.title || j.url || 'YouTube video')),
        j.state === 'error' || j.state === 'cancelled' ? el('button', { class: 'icon-btn small', title: 'Dismiss', onclick: () => { seen.add(`x${j.id}`); poll(); } }, icon('x')) :
          el('button', { class: 'icon-btn small', title: 'Cancel', onclick: () => api(`/api/jobs/${j.id}`, { method: 'DELETE' }).then(poll).catch((err) => toast(err.message, 'error')) }, icon('x'))),
      j.state === 'error' || j.state === 'cancelled' ? el('small', { class: 'err' }, j.message) :
        j.state === 'queued' && j.position > 1 ? el('small', {}, `Waiting: #${j.position} in line`) :
        el('div', {}, el('div', { class: 'progress' }, el('div', { class: 'bar', style: { width: `${Math.round((j.progress || 0) * 100)}%` } })), el('small', {}, j.message)))));
  }

  function renderList(videos) {
    const total = videos.reduce((a, v) => a + (v.size_bytes || 0), 0);
    const t = node.querySelector('#vp-total');
    if (t) t.textContent = videos.length ? `${videos.length} · ${fmtBytes(total)}` : '';
    if (!videos.length) {
      list.replaceChildren(el('div', { class: 'vp-empty' }, icon('film'), el('b', {}, 'No videos yet'), el('span', {}, 'Paste a YouTube link above, or use “Add footage” to upload a file.')));
      return;
    }
    list.replaceChildren(...videos.map((v) => {
      const dur = fmtDuration(v.duration);
      const more = el('button', { class: 'icon-btn small', title: 'More actions', 'aria-label': 'More actions', 'aria-haspopup': 'menu',
        onclick: (e) => menu(more, [
          { icon: 'radio', label: 'Open in the live overlay', onClick: () => { location.hash = `#/live/video/${encodeURIComponent(v.id)}`; } },
          { icon: 'crosshair', label: 'Calibrate for a full replay', onClick: () => { location.hash = `#/calibrate/${encodeURIComponent(v.id)}`; } },
          { icon: 'crosshair', label: v.shots ? 'Find camera shots again' : 'Find camera shots (skip close-ups)', hint: v.shots ? '' : 'Needed for “Wide shots only”', onClick: () => findShots(v) },
          v.shots && v.shots.wide ? { icon: 'scan', label: 'Save wide shots as new video', hint: `${v.shots.wide} wide shot${v.shots.wide === 1 ? '' : 's'}, ${v.shots.wide_s ?? '?'} s`, onClick: () => wideCut(v) } : null,
          v.source_url ? { icon: 'external-link', label: 'Open on YouTube', onClick: () => window.open(v.source_url, '_blank', 'noopener') } : null,
          { sep: true },
          { icon: 'trash-2', label: 'Delete this video', danger: true, onClick: () => confirmDelete(v) },
        ], { key: `vp-${v.id}`, align: 'end', focus: e.detail === 0 }) }, icon('ellipsis'));
      return el('div', { class: 'vp-item' },
        el('a', { class: 'vp-thumb', href: `#/live/video/${encodeURIComponent(v.id)}`, title: 'Open in the live overlay' },
          el('img', { src: `/api/videos/${encodeURIComponent(v.id)}/frame/0.jpg`, alt: '', loading: 'lazy', onerror: (e) => e.target.remove() }),
          icon('film', { class: 'vp-thumb-fallback' }),
          dur ? el('span', { class: 'vp-dur' }, dur) : null),
        el('div', { class: 'vp-info' },
          el('div', { class: 'vp-title', title: v.filename || v.id }, v.filename || v.id),
          el('small', { class: 'vp-meta' }, [v.source === 'youtube' ? 'YouTube' : 'Upload', v.height ? `${v.height}p` : '', fmtBytes(v.size_bytes)].filter(Boolean).join(' · ')),
          el('div', { class: 'vp-badges' }, calibBadge(v), shotsBadge(v))),
        el('div', { class: 'vp-actions' },
          el('a', { class: 'btn xs', href: `#/live/video/${encodeURIComponent(v.id)}`, title: 'Play it in real time with the tracking overlay and live stats' }, icon('radio'), 'Overlay'),
          el('a', { class: 'btn xs', href: `#/calibrate/${encodeURIComponent(v.id)}`, title: 'Calibrate, then extract a full replay with box score and shot chart' }, icon('crosshair'), 'Full replay'),
          v.source_url ? el('a', { class: 'icon-btn small', href: v.source_url, target: '_blank', rel: 'noopener', title: 'Open on YouTube', 'aria-label': 'Open on YouTube' }, icon('external-link')) : null,
          el('span', { class: 'grow' }),
          more));
    }));
  }

  async function findShots(v) {
    try {
      await api(`/api/videos/${encodeURIComponent(v.id)}/autocalibrate`, { method: 'POST', json: {} });
      toast('Sorting the video into camera shots and finding the court in each wide one. This takes a few times the video length on CPU.', 'info', 7000);
      poll();
    } catch (err) { toast(err.message, 'error', 7000); }
  }

  async function wideCut(v) {
    try {
      await api(`/api/videos/${encodeURIComponent(v.id)}/wide_cut`, { method: 'POST' });
      toast('Cutting the wide shots. The new video appears in Videos when it is ready.', 'info');
      poll();
    } catch (err) { toast(err.message, 'error', 7000); }
  }

  function confirmDelete(v) {
    const close = modal('Delete video?',
      el('p', {}, `“${v.filename || v.id}” (${fmtBytes(v.size_bytes)}) will be removed from this server. Clips already extracted from it are kept.`),
      [el('button', { class: 'btn ghost', onclick: () => close() }, 'Cancel'),
        el('button', {
          class: 'btn danger',
          onclick: async () => {
            close();
            try {
              await api(`/api/videos/${encodeURIComponent(v.id)}`, { method: 'DELETE' });
              toast('Video deleted', 'ok');
              refresh();
            } catch (err) { toast(err.message, 'error'); }
          },
        }, icon('trash-2'), 'Delete')]);
  }

  async function refresh() {
    try { renderList(await api('/api/videos')); } catch (err) { toast(err.message, 'error'); }
  }

  async function poll() {
    clearTimeout(timer);
    if (!alive) return;
    let jobs = [];
    try { jobs = await panelJobs(); } catch { /* server restarting */ }
    let finished = false;
    for (const j of jobs) {
      if (j.state === 'done' && !seen.has(j.id)) {
        seen.add(j.id); finished = true;
        toast(j.kind === 'youtube' || j.kind === 'wide_cut' ? `${j.message}: ${j.title || 'video'}` : `${j.title || 'Video'}: ${j.message}`, 'ok', 6000);
      }
    }
    renderJobs(jobs.filter((j) => j.state !== 'done' && !seen.has(`x${j.id}`)));
    if (finished) refresh();
    if (jobs.some((j) => j.state === 'queued' || j.state === 'running')) timer = setTimeout(poll, 1000);
  }

  // Jobs that finished before the page opened shouldn't toast again.
  panelJobs().then((jobs) => { jobs.filter((j) => j.state === 'done').forEach((j) => seen.add(j.id)); poll(); }).catch(() => {});
  refresh();
  return { node, refresh, destroy: () => { alive = false; clearTimeout(timer); } };
}
