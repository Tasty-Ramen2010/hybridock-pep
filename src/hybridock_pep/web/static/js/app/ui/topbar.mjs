// topbar.js — the navigation bar: name, Predict / Compare / Score, Guided / Expert, status, History, Help, and one
// avatar menu for appearance, accent colour and your name. On a phone the three destinations become a tab bar.
// Built once; store changes update the pieces in place (so keyboard focus is never lost).

import { h } from './dom.mjs';
import { icon, logo } from './icons.mjs';
import { ACCENTS, backend } from '../config.mjs';
import { initials } from '../jobs.mjs';
import { adapter } from '../adapter.mjs';
import { openHistory } from './history.mjs';
import { openHelp } from './help.mjs';
import { createRamMeter } from './ram-meter.mjs';
import { decode } from './ascii-text.mjs';

const DESTINATIONS = [
  { id: 'predict', label: 'Predict', icon: 'zap' },
  { id: 'compare', label: 'Compare', icon: 'columns' },
  { id: 'score', label: 'Score', icon: 'badge' },
  { id: 'viewer', label: 'Viewer', icon: 'cube' },
  { id: 'guide', label: 'Guide', icon: 'book' },
];

export function mountTopbar(ctx) {
  const { store, go } = ctx;
  const root = document.getElementById('topbar');

  const modeBtn = (id, label) => h('button', { type: 'button', onClick: () => store.set({ mode: id }) }, label);
  const guided = modeBtn('guided', 'Guided');
  const expert = modeBtn('expert', 'Expert');
  const modeSeg = h('div', { class: 'seg', role: 'group', 'aria-label': 'Detail level' }, guided, expert);

  // night mode: one tap in the bar (it used to live only inside the avatar menu, where nobody looked)
  const themeBtn = h('button', { class: 'btn icon', type: 'button', onClick: () => store.set({ theme: store.get().theme === 'dark' ? 'light' : 'dark' }) });

  const runPill = h('button', { class: 'btn sm primary', type: 'button', hidden: true, 'aria-label': 'Run in progress', onClick: () => go('/running') }, icon('play', 14), h('span', { class: 'label' }, 'Running'));

  // ---- the three destinations: links in the bar on a desktop, a tab bar on a phone ----
  const navLink = (d, withIcon) => h('a', { href: `#/${d.id}`, 'data-nav': d.id }, withIcon ? icon(d.icon, 24) : null, d.label);
  const links = h('nav', { class: 'nav-links', 'aria-label': 'Sections' }, DESTINATIONS.map((d, i) => { const a = navLink(d, false); a.title = `${d.label} (${i + 1})`; a.addEventListener('pointerenter', () => decode(a, { duration: 320 })); return a; }));
  document.getElementById('tabbar')?.remove();
  const tabbar = h('nav', { class: 'tabbar', id: 'tabbar', 'aria-label': 'Sections (tab bar)' }, DESTINATIONS.map((d) => navLink(d, true)));
  document.body.append(tabbar);
  function markCurrent() {
    const name = location.hash.replace(/^#\/?/, '').split('/')[0];
    for (const a of document.querySelectorAll('[data-nav]')) {
      if (a.dataset.nav === name) a.setAttribute('aria-current', 'page'); else a.removeAttribute('aria-current');
    }
  }
  addEventListener('hashchange', markCurrent);

  // ---- the avatar menu: appearance, accent colour, name ----
  const lightBtn = h('button', { type: 'button', 'aria-label': 'Light appearance', onClick: () => store.set({ theme: 'light' }) }, 'Light');
  const darkBtn = h('button', { type: 'button', 'aria-label': 'Dark appearance', onClick: () => store.set({ theme: 'dark' }) }, 'Dark');
  const themeSeg = h('div', { class: 'seg', role: 'group', 'aria-label': 'Appearance' }, lightBtn, darkBtn);
  const lookSeg = h('div', { class: 'seg', role: 'group', 'aria-label': 'Look' },
    h('button', { type: 'button', 'data-look': 'std', onClick: () => store.set({ look: 'std' }) }, 'Toon'),
    h('button', { type: 'button', 'data-look': 'ascii', onClick: () => store.set({ look: 'ascii' }) }, 'ASCII'));
  const swatchBtns = ACCENTS.map((a) => h('button', { class: 'swatch', type: 'button', 'aria-label': a.name, title: a.name, onClick: () => store.set({ accent: a.id }) }));
  const nameInput = h('input', { class: 'field', id: 'user-name', type: 'text', 'aria-label': 'Your name', placeholder: 'Shown on your avatar', maxlength: '40', onInput: (e) => store.set({ userName: e.target.value.trim() }) });
  const menuPop = h('div', { class: 'popover glass', hidden: true, role: 'group', 'aria-label': 'Appearance and name' },
    h('div', { class: 'menu-row' }, h('span', { class: 'small' }, 'Appearance'), themeSeg),
    h('div', { class: 'menu-row' }, h('span', { class: 'small' }, 'Look (A)'), lookSeg),
    h('div', { class: 'menu-row' }, h('span', { class: 'small' }, 'Accent colour'), h('div', { class: 'swatches', role: 'group', 'aria-label': 'Accent colour' }, swatchBtns)),
    h('div', { class: 'menu-row' }, h('label', { class: 'small', for: 'user-name' }, 'Your name'), nameInput),
    h('div', { class: 'menu-links' },
      h('button', { class: 'btn', type: 'button', onClick: () => { closePops(); openHistory(ctx); } }, icon('history', 16), 'History'),
      h('button', { class: 'btn', type: 'button', onClick: () => { closePops(); openHelp(); } }, icon('help', 16), 'Help')));
  const avatar = h('button', { class: 'avatar', type: 'button', 'aria-label': 'Appearance and name', 'aria-expanded': 'false', 'aria-haspopup': 'true', onClick: () => togglePop(menuPop, avatar) });

  let envPop = null, envBtn = null; // set below when the live server is connected
  const meter = createRamMeter();
  let memLine = null, runLine = null;
  // status: "Demo mode" badge, or one small chip for the live server: CPU or GPU, and the memory dot (see ram-meter.mjs).
  // Details (the machine, memory in numbers, anything that needs fixing) are one click away in a small popover.
  const statusEl = (() => {
    if (adapter.kind === 'demo') return h('span', { class: 'badge-demo', title: 'Results in this build are simulated' }, 'Demo mode');
    const env = adapter.env;
    const label = (text) => [h('span', { class: 'visually-hidden' }, 'Live, '), h('span', { class: 'chip-text' }, text)];
    if (!env) return h('span', { class: 'chip' }, h('i', { class: 'dot', style: { background: 'var(--warn)', marginRight: 0 } }), ...label('Server not reached'));
    const gpu = env.checks?.gpu;
    const kind = gpu?.ok ? 'GPU' : 'CPU';
    const text = !env.ready ? 'Setup needed' : backend.remote ? `Live · ${kind}` : kind;
    const machine = gpu?.ok ? gpu.detail : 'CPU only (no GPU found)';
    const broken = Object.values(env.checks || {}).filter((c) => !c.ok && !/optional/i.test(c.detail));
    memLine = h('span', { class: 'small' }, 'Checking memory…');
    runLine = h('span', { class: 'small muted', hidden: true });
    envPop = h('div', { class: 'popover glass', hidden: true, role: 'group', 'aria-label': 'This computer', style: { minWidth: '260px' } },
      h('b', { class: 'env-machine' }, machine),
      h('div', { class: 'env-memory' }, h('span', { class: 'small muted' }, 'Memory'), memLine, runLine),
      broken.length
        ? h('ul', { class: 'env-list' }, broken.map((c) => h('li', { class: 'env-row' }, h('i', { class: 'dot', style: { background: 'var(--warn)' } }), h('span', {}, h('b', {}, `${c.detail} is missing`), c.fix ? h('small', { class: 'tech' }, c.fix) : null))))
        : h('span', { class: 'small muted' }, 'Everything the app needs is ready.'));
    new MutationObserver(() => meter.setPopOpen(!envPop.hidden)).observe(envPop, { attributes: true, attributeFilter: ['hidden'] }); // the warning bubble steps aside while the details are open
    envBtn = h('button', { class: 'chip status-chip', type: 'button', 'aria-expanded': 'false', title: machine, onClick: () => togglePop(envPop, envBtn) },
      meter.el, ...label(text));
    if (!env.ready) envBtn.dataset.setup = 'needed';
    return h('div', { class: 'rel' }, envBtn, envPop, meter.bubble);
  })();
  const allPops = () => [[menuPop, avatar], ...(envPop ? [[envPop, envBtn]] : [])];
  const closePops = () => { for (const [p, b] of allPops()) { p.hidden = true; b.setAttribute('aria-expanded', 'false'); } };

  function togglePop(pop, btn) {
    const open = pop.hidden;
    for (const [p, b] of allPops()) { p.hidden = true; b.setAttribute('aria-expanded', 'false'); }
    pop.hidden = !open;
    btn.setAttribute('aria-expanded', String(open));
    if (open && pop === menuPop) nameInput.focus({ preventScroll: true });
  }
  document.addEventListener('click', (e) => { if (!root.contains(e.target) || !e.target.closest('.rel')) for (const [p, b] of allPops()) { p.hidden = true; b.setAttribute('aria-expanded', 'false'); } });
  document.addEventListener('keydown', (e) => { if (e.key === 'Escape') for (const [p, b] of allPops()) { p.hidden = true; b.setAttribute('aria-expanded', 'false'); } });

  root.replaceChildren(
    h('button', { class: 'brand', type: 'button', onClick: () => go('/'), 'aria-label': 'HybriDock-Pep home' }, logo(20), h('span', { class: 'brand-text' }, 'HybriDock-Pep')),
    links,
    h('div', { class: 'topbar-actions' },
      runPill,
      modeSeg,
      statusEl,
      themeBtn,
      h('button', { class: 'btn icon bar-only', type: 'button', 'aria-label': 'History', title: 'History', onClick: () => openHistory(ctx) }, icon('history', 18)),
      h('button', { class: 'btn icon bar-only', type: 'button', 'aria-label': 'Help', title: 'Help', onClick: () => openHelp() }, icon('help', 18)),
      h('div', { class: 'rel' }, avatar, menuPop)),
  );
  // Keys (when you are not typing): 1-5 jump to a section, H home, T night mode, A ASCII look, ? help.
  addEventListener('keydown', (e) => {
    if (e.metaKey || e.ctrlKey || e.altKey || e.defaultPrevented) return;
    if (e.target.closest?.('input, textarea, select, [contenteditable]') || document.querySelector('[role="dialog"]')) return;
    const d = DESTINATIONS[Number(e.key) - 1];
    if (d) go(`/${d.id}`);
    else if (e.key === 'h') go('/');
    else if (e.key === 't') themeBtn.click();
    else if (e.key === 'a') store.set({ look: store.get().look === 'ascii' ? 'std' : 'ascii' });
    else if (e.key === '?') openHelp();
  });
  addEventListener('scroll', () => root.classList.toggle('scrolled', scrollY > 4), { passive: true });
  markCurrent();

  function update() {
    const s = store.get();
    guided.setAttribute('aria-pressed', String(s.mode === 'guided'));
    expert.setAttribute('aria-pressed', String(s.mode === 'expert'));
    lookSeg.querySelectorAll('button').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.look === s.look)));
    lightBtn.setAttribute('aria-pressed', String(s.theme !== 'dark'));
    darkBtn.setAttribute('aria-pressed', String(s.theme === 'dark'));
    swatchBtns.forEach((b, i) => {
      const a = ACCENTS[i];
      b.style.background = a[s.theme];
      b.setAttribute('aria-pressed', String(s.accent === a.id));
    });
    const dark = s.theme === 'dark';
    themeBtn.replaceChildren(icon(dark ? 'sun' : 'moon', 18));
    themeBtn.setAttribute('aria-label', dark ? 'Switch to light mode' : 'Switch to night mode');
    themeBtn.title = dark ? 'Light mode' : 'Night mode';
    avatar.replaceChildren(s.userName ? initials(s.userName) : icon('user', 16));
    if (document.activeElement !== nameInput) nameInput.value = s.userName;
    runPill.hidden = s.run.status !== 'running';
    const nowRunning = s.run.status === 'running';
    meter.setRunning(nowRunning);
    if (nowRunning !== wasRunning) { wasRunning = nowRunning; poll(); pollSoon(); } // a run started or ended: look now and change the pace
  }
  // ---- the memory meter's numbers: every 1.5 s while a run goes, every 8 s otherwise, and not at all while the tab is hidden ----
  let pollTimer = null, polling = false, wasRunning = false;
  async function poll() {
    if (polling || adapter.kind !== 'live' || !adapter.env || document.hidden) return;
    polling = true;
    try {
      const m = await adapter.memory();
      const lvl = meter.apply(m);
      if (envBtn) envBtn.setAttribute('aria-label', `${envBtn.title}. ${meter.describe() ? `Memory ${meter.describe()}.` : ''}${lvl.id === 'low' || lvl.id === 'full' ? ' Memory is low.' : ''}`.trim());
      if (memLine) {
        memLine.textContent = meter.describe() || 'Not available on this computer';
        const g = meter.runGb();
        runLine.hidden = g == null; runLine.textContent = g == null ? '' : `This prediction is using about ${g < 10 ? g.toFixed(1) : Math.round(g)} GB.`;
      }
    } catch { meter.apply(null); }
    polling = false;
  }
  function pollSoon() {
    clearTimeout(pollTimer);
    const running = store.get().run.status === 'running';
    pollTimer = setTimeout(async () => { await poll(); pollSoon(); }, running ? 1500 : 8000);
  }
  document.addEventListener('visibilitychange', () => { if (!document.hidden) poll(); });
  store.subscribe(update);
  update();
  poll();
  pollSoon();
}
