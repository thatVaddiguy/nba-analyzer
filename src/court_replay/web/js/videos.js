// Stored videos: paste a YouTube link to download and keep it, follow the
// download, then open it in the live overlay or calibrate it for a full
// replay. Uploads are listed here too. Deleting a video never touches clips
// already extracted from it (they keep their own copy).

import { api, el, fmtTime, modal, toast } from './util.js';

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

const panelJobs = async () => (await api('/api/jobs?active=true')).filter((j) => j.kind === 'youtube' || j.kind === 'autocalibrate');

export function videoPanel(caps) {
  const list = el('div', { class: 'vp-list' });
  const jobsBox = el('div', { class: 'vp-jobs' });
  const input = el('input', { type: 'url', placeholder: 'Paste a YouTube link…', class: 'vp-input', autocomplete: 'off' });
  const go = el('button', { class: 'btn primary', type: 'submit' }, '⤓ Download');
  const form = el('form', { class: 'vp-form', onsubmit: (e) => { e.preventDefault(); submit(); } }, input, go);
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
        el('b', {}, (j.kind === 'autocalibrate' ? '⌖ ' : '') + (j.title || j.url || 'YouTube video')),
        j.state === 'error' || j.state === 'cancelled' ? el('button', { class: 'icon-btn', title: 'Dismiss', onclick: () => { seen.add(`x${j.id}`); poll(); } }, '✕') :
          el('button', { class: 'icon-btn', title: 'Cancel', onclick: () => api(`/api/jobs/${j.id}`, { method: 'DELETE' }).then(poll).catch((err) => toast(err.message, 'error')) }, '✕')),
      j.state === 'error' || j.state === 'cancelled' ? el('small', { class: 'err' }, j.message) :
        j.state === 'queued' && j.position > 1 ? el('small', {}, `Waiting: #${j.position} in line`) :
        el('div', {}, el('div', { class: 'progress' }, el('div', { class: 'bar', style: { width: `${Math.round((j.progress || 0) * 100)}%` } })), el('small', {}, j.message)))));
  }

  function renderList(videos) {
    const total = videos.reduce((a, v) => a + (v.size_bytes || 0), 0);
    const t = node.querySelector('#vp-total');
    if (t) t.textContent = videos.length ? `${videos.length} · ${fmtBytes(total)}` : '';
    if (!videos.length) {
      list.replaceChildren(el('div', { class: 'vp-empty' }, 'No videos yet. Paste a link above, or use “Broadcast footage” to upload a file.'));
      return;
    }
    list.replaceChildren(...videos.map((v) => el('div', { class: 'vp-item' },
      el('a', { class: 'vp-thumb', href: `#/live/video/${encodeURIComponent(v.id)}`, title: 'Open in the live overlay' },
        el('img', { src: `/api/videos/${encodeURIComponent(v.id)}/frame/0.jpg`, alt: '', loading: 'lazy' }),
        el('span', { class: 'vp-dur' }, fmtTime(v.duration))),
      el('div', { class: 'vp-info' },
        el('div', { class: 'vp-title', title: v.filename || v.id }, v.filename || v.id),
        el('small', {}, [v.source === 'youtube' ? 'YouTube' : 'Upload', `${v.height}p`, fmtBytes(v.size_bytes), calibLabel(v)].filter(Boolean).join(' · ')),
        el('div', { class: 'vp-actions' },
          el('a', { class: 'btn small', href: `#/live/video/${encodeURIComponent(v.id)}`, title: 'Play it in real time with the tracking overlay and live stats' }, '● Overlay'),
          el('a', { class: 'btn small', href: `#/calibrate/${encodeURIComponent(v.id)}`, title: 'Calibrate, then extract a full replay with box score and shot chart' }, '⌖ Full replay'),
          v.source_url ? el('a', { class: 'icon-btn', href: v.source_url, target: '_blank', rel: 'noopener', title: 'Open on YouTube' }, '↗') : null,
          el('button', {
            class: 'icon-btn', title: 'Delete this video',
            onclick: () => confirmDelete(v),
          }, '🗑'))))));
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
        }, 'Delete')]);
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
        toast(j.kind === 'youtube' ? `${j.message}: ${j.title || 'video'}` : `${j.title || 'Video'}: ${j.message}`, 'ok', 6000);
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
