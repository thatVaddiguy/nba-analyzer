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
  if (sec === null || sec === undefined || !Number.isFinite(sec)) return '—';
  const m = Math.floor(sec / 60);
  const s = sec - m * 60;
  return `${m}:${s.toFixed(1).padStart(4, '0')}`;
}

/** A video length such as "1:05" / "1:02:03", or '' when it is unknown. */
export function fmtDuration(sec) {
  if (sec === null || sec === undefined || !Number.isFinite(sec) || sec <= 0) return '';
  const s = Math.round(sec);
  const h = Math.floor(s / 3600); const m = Math.floor((s % 3600) / 60); const r = s % 60;
  return h ? `${h}:${String(m).padStart(2, '0')}:${String(r).padStart(2, '0')}` : `${m}:${String(r).padStart(2, '0')}`;
}

const SVG_NS = 'http://www.w3.org/2000/svg';
/**
 * A Lucide icon from the bundled sprite (vendor/icons.svg). Names are listed
 * in vendor/icons.txt; rebuild the sprite with scripts/build_icons.py.
 */
export function icon(name, attrs = {}) {
  const svg = document.createElementNS(SVG_NS, 'svg');
  svg.setAttribute('class', `icon${attrs.class ? ` ${attrs.class}` : ''}`);
  svg.setAttribute('aria-hidden', 'true');
  svg.setAttribute('focusable', 'false');
  if (attrs.size) { svg.setAttribute('width', attrs.size); svg.setAttribute('height', attrs.size); }
  const use = document.createElementNS(SVG_NS, 'use');
  use.setAttribute('href', `/vendor/icons.svg#i-${name}`);
  svg.append(use);
  return svg;
}

/** The brand link shown at the left of every top bar. */
export function brand() {
  return el('a', { class: 'brand', href: '#/', title: 'Library' }, el('span', { class: 'brand-mark' }, icon('basketball')), el('span', { class: 'brand-name' }, 'court-replay'));
}

const TOAST_ICONS = { ok: 'circle-check', error: 'triangle-alert', info: 'info' };
let toastBox;
export function toast(msg, kind = 'info', ms = 3200) {
  if (!toastBox) { toastBox = el('div', { class: 'toasts', role: 'status', 'aria-live': 'polite' }); document.body.append(toastBox); }
  const t = el('div', { class: `toast ${kind}` }, icon(TOAST_ICONS[kind] || 'info'), el('span', {}, msg));
  toastBox.append(t);
  while (toastBox.childElementCount > 3) toastBox.firstElementChild.remove();
  setTimeout(() => t.classList.add('out'), ms);
  setTimeout(() => t.remove(), ms + 400);
}

// ------------------------------------------------------------ menus
/**
 * A floating menu / popover anchored to `anchor`. `items` is an array (or a
 * function returning one, re-read by update()) of:
 *   { label, icon, onClick, checked, hint, kbd, disabled, danger, keep }  a row
 *     (`checked` true/false shows a check column; `keep` leaves the menu open)
 *   { heading: 'Text' }                                                 a group title
 *   { sep: true }                                                       a divider
 *   { label, options: [[value, text]...], value, onPick, kbd }          a segmented row
 *   { node: Element }                                                   custom content
 * Only one menu is open at a time; opening the same `key` again closes it.
 * `focus` moves keyboard focus into the menu (pass it when opened by keyboard).
 */
let openMenuHandle = null;
export function menu(anchor, items, { key = null, align = 'start', placement = 'auto', className = '', focus = false } = {}) {
  if (openMenuHandle) {
    const same = key && openMenuHandle.key === key;
    openMenuHandle.close();
    if (same) return null;
  }
  const node = el('div', { class: `menu ${className}`, role: 'menu' });
  const read = () => (typeof items === 'function' ? items() : items);
  const handle = { key, node, close, update, anchor };
  function row(it) {
    if (it.sep) return el('div', { class: 'menu-sep', role: 'separator' });
    if (it.heading) return el('div', { class: 'menu-heading' }, it.heading);
    if (it.node) return it.node;
    if (it.options) {
      return el('div', { class: 'menu-seg-row' },
        el('div', { class: 'menu-seg-label' }, it.icon ? icon(it.icon) : null, el('span', {}, it.label), it.kbd ? el('kbd', {}, it.kbd) : null),
        el('div', { class: 'segmented small' }, it.options.map(([v, text]) => el('button', {
          type: 'button', class: v === it.value ? 'on' : '', 'aria-pressed': v === it.value ? 'true' : 'false',
          onclick: (e) => { e.stopPropagation(); it.onPick(v); update(); },
        }, text))));
    }
    const hasCheck = it.checked !== undefined;
    return el('button', {
      type: 'button', role: hasCheck ? 'menuitemcheckbox' : 'menuitem', class: `menu-item${it.danger ? ' danger' : ''}${it.checked ? ' checked' : ''}`,
      'aria-checked': hasCheck ? String(!!it.checked) : null, disabled: it.disabled, title: it.title,
      onclick: (e) => {
        e.stopPropagation();
        if (!it.keep && !hasCheck) close();
        it.onClick?.(e);
        if (hasCheck || it.keep) update();
      },
    },
    hasCheck ? el('span', { class: 'menu-check' }, it.checked ? icon('check') : null) : null,
    it.icon ? icon(it.icon, { class: 'menu-icon' }) : null,
    el('span', { class: 'menu-label' }, it.label, it.hint ? el('small', {}, it.hint) : null),
    it.kbd ? el('kbd', {}, it.kbd) : null);
  }
  function update() {
    if (!node.isConnected) return;
    node.replaceChildren(...read().filter(Boolean).map(row));
    position();
  }
  function position() {
    const a = (handle.anchor.isConnected ? handle.anchor : null)?.getBoundingClientRect() || handle.rect;
    if (!a) return;
    handle.rect = a;
    const m = node.getBoundingClientRect();
    const vw = window.innerWidth; const vh = window.innerHeight;
    const below = vh - a.bottom; const above = a.top;
    const up = placement === 'top' || (placement === 'auto' && below < m.height + 12 && above > below);
    let top = up ? a.top - m.height - 6 : a.bottom + 6;
    top = Math.max(8, Math.min(top, vh - m.height - 8));
    let left = align === 'end' ? a.right - m.width : a.left;
    left = Math.max(8, Math.min(left, vw - m.width - 8));
    node.style.top = `${top}px`;
    node.style.left = `${left}px`;
    node.style.maxHeight = `${vh - 16}px`;
  }
  const onDown = (e) => { if (!node.contains(e.target) && !handle.anchor.contains(e.target)) close(); };
  const onKey = (e) => { if (e.key === 'Escape') { e.stopImmediatePropagation(); close(); handle.anchor.focus?.(); } };
  function close() {
    node.remove();
    document.removeEventListener('pointerdown', onDown, true);
    document.removeEventListener('keydown', onKey, true);
    window.removeEventListener('resize', close);
    window.removeEventListener('hashchange', close);
    handle.anchor.setAttribute?.('aria-expanded', 'false');
    handle.anchor.classList?.remove('open');
    if (openMenuHandle === handle) openMenuHandle = null;
  }
  document.body.append(node);
  anchor.setAttribute('aria-expanded', 'true');
  anchor.classList.add('open');
  update();
  if (focus) node.querySelector('button:not([disabled])')?.focus({ preventScroll: true });
  setTimeout(() => {
    document.addEventListener('pointerdown', onDown, true);
    document.addEventListener('keydown', onKey, true);
  });
  window.addEventListener('resize', close);
  window.addEventListener('hashchange', close);
  openMenuHandle = handle;
  return handle;
}
/** The open menu with this key, if any (to refresh it after outside changes). */
export function openMenu(key) {
  return openMenuHandle && openMenuHandle.key === key ? openMenuHandle : null;
}
/** Re-anchor an open menu to a freshly rendered button. */
export function reanchorMenu(key, anchor) {
  const h = openMenu(key);
  if (h) { h.anchor = anchor; anchor.classList.add('open'); anchor.setAttribute('aria-expanded', 'true'); h.update(); }
}

/** A button that opens a menu (see menu()). `content` like menu()'s items. */
export function menuButton({ label, iconName, cls = 'btn', title, key, align, items, caret = true }) {
  const b = el('button', { type: 'button', class: `${cls} has-menu`, title, 'aria-haspopup': 'menu', 'aria-expanded': 'false',
    onclick: (e) => menu(b, items, { key: key || label, align, focus: e.detail === 0 }) },
  iconName ? icon(iconName) : null, label ? el('span', {}, label) : null, caret ? icon('chevron-down', { class: 'caret' }) : null);
  return b;
}

/** A one-off hint card ("tip") shown until dismissed; remembered in localStorage. */
export function tip(storageKey, content, cls = '') {
  if (localStorage.getItem(storageKey)) return null;
  const node = el('div', { class: `tip ${cls}`, role: 'note' },
    icon('info', { class: 'tip-icon' }), el('div', { class: 'tip-body' }, content),
    el('button', { type: 'button', class: 'icon-btn small', title: 'Dismiss', onclick: () => { localStorage.setItem(storageKey, '1'); node.remove(); } }, icon('x')));
  return node;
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
    el('div', { class: 'modal', role: 'dialog', 'aria-modal': 'true' },
      el('div', { class: 'modal-head' }, el('h3', {}, title), el('button', { class: 'icon-btn', onclick: close, title: 'Close', 'aria-label': 'Close' }, icon('x'))),
      el('div', { class: 'modal-body' }, body),
      actions.length ? el('div', { class: 'modal-actions' }, actions) : null));
  document.body.append(wrap);
  document.addEventListener('keydown', onEsc, true);
  wrap.close = close;
  return close;
}
