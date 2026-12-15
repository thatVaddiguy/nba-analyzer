// Small DOM + fetch helpers shared by every page.

export async function api(path, opts = {}) {
  const init = { ...opts };
  if (opts.json !== undefined) {
    init.body = JSON.stringify(opts.json);
    init.headers = { 'Content-Type': 'application/json', ...(opts.headers || {}) };
    delete init.json;
  }
  const res = await fetch(path, init);
  if (!res.ok) {
    let detail = res.statusText;
    try { detail = (await res.json()).detail || detail; } catch { /* not json */ }
    throw new Error(typeof detail === 'string' ? detail : JSON.stringify(detail));
  }
  const type = res.headers.get('content-type') || '';
  if (type.includes('json')) return res.json();
  return res.arrayBuffer();
}

export function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === undefined || v === null || v === false) continue;
    if (k === 'class') node.className = v;
    else if (k === 'style' && typeof v === 'object') Object.assign(node.style, v);
    else if (k.startsWith('on') && typeof v === 'function') node.addEventListener(k.slice(2), v);
    else if (k === 'html') node.innerHTML = v;
    else node.setAttribute(k, v === true ? '' : v);
  }
  for (const c of children.flat()) {
    if (c === null || c === undefined || c === false) continue;
    node.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return node;
}

export function fmtClock(sec) {
  if (sec === null || sec === undefined || !Number.isFinite(sec)) return '--:--';
  const s = Math.max(0, sec);
  const m = Math.floor(s / 60);
  const r = s - m * 60;
  return s < 60 ? `${r.toFixed(1)}` : `${m}:${String(Math.floor(r)).padStart(2, '0')}`;
}

export function fmtTime(sec) {
  const m = Math.floor(sec / 60);
  const s = sec - m * 60;
  return `${m}:${s.toFixed(1).padStart(4, '0')}`;
}

let toastBox;
export function toast(msg, kind = 'info', ms = 3200) {
  if (!toastBox) { toastBox = el('div', { class: 'toasts' }); document.body.append(toastBox); }
  const t = el('div', { class: `toast ${kind}` }, msg);
  toastBox.append(t);
  setTimeout(() => t.classList.add('out'), ms);
  setTimeout(() => t.remove(), ms + 400);
}

export function hexToRgb(hex) {
  const n = parseInt(hex.slice(1), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

export function rgba(hex, a) {
  const [r, g, b] = hexToRgb(hex);
  return `rgba(${r},${g},${b},${a})`;
}

export function lighten(hex, f) {
  const [r, g, b] = hexToRgb(hex);
  const m = (v) => Math.round(v + (255 - v) * f);
  return `rgb(${m(r)},${m(g)},${m(b)})`;
}

export function textOn(hex) {
  const [r, g, b] = hexToRgb(hex).map((v) => { v /= 255; return v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4; });
  const L = 0.2126 * r + 0.7152 * g + 0.0722 * b;
  return L > 0.4 ? '#111' : '#fff';
}

export function modal(title, body, actions = []) {
  const onEsc = (e) => {
    // Only the topmost dialog handles Escape.
    if (e.key === 'Escape' && wrap === [...document.querySelectorAll('.modal-wrap')].pop()) { e.stopImmediatePropagation(); e.preventDefault(); close(); }
  };
  const close = () => { wrap.remove(); document.removeEventListener('keydown', onEsc, true); };
  const wrap = el('div', { class: 'modal-wrap', onclick: (e) => { if (e.target === wrap) close(); } },
    el('div', { class: 'modal' },
      el('div', { class: 'modal-head' }, el('h3', {}, title), el('button', { class: 'icon-btn', onclick: close, title: 'Close' }, '✕')),
      el('div', { class: 'modal-body' }, body),
      actions.length ? el('div', { class: 'modal-actions' }, actions) : null));
  document.body.append(wrap);
  document.addEventListener('keydown', onEsc, true);
  wrap.close = close;
  return close;
}
