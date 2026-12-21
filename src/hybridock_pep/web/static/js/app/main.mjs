// main.js — start-up and the tiny router. Each screen is a module that returns { el, destroy }.
//
//   #/            Home            #/predict   Predict binding (4-step setup)
//   #/compare     Compare two proteins        #/score     Score a structure
//   #/running     a run in progress           #/results/<id>   a finished run

import { Stage } from './stage/stage.mjs';
import { adapter, initAdapter } from './adapter.mjs';
import { createStore } from './state.mjs';
import { createRunner } from './runner.mjs';
import { startIntro } from './ui/intro.mjs';
import { mountCursorAscii } from './ui/cursor-ascii.mjs';
import { decode } from './ui/ascii-text.mjs';
import { ACCENTS, TYPICAL_ERROR, assetUrl } from './config.mjs';
import { mountTopbar } from './ui/topbar.mjs';
import { toast } from './ui/toast.mjs';
import { h } from './ui/dom.mjs';
import { fetchRetry } from './structures.mjs';
import { seedHistory } from './seed.mjs';
import { mountHome } from './ui/home.mjs';
import { mountSetup } from './ui/setup.mjs';
import { mountRunning } from './ui/running.mjs';
import { mountResults } from './ui/results.mjs';
import { mountCompare } from './ui/compare.mjs';
import { mountScore } from './ui/score.mjs';
import { mountGuide } from './ui/guide.mjs';
import { mountViewerScreen } from './ui/viewer-screen.mjs';

const store = createStore();
const stage = new Stage(document.getElementById('stage'));
const main = document.getElementById('main');

const go = (path) => { location.hash = '#' + path; };
const runner = createRunner({ store, go });
const ctx = { store, stage, adapter, go, toast, runner, main };

const SCREENS = {
  '': { mount: mountHome, title: 'HybriDock-Pep' },
  predict: { mount: mountSetup, title: 'Predict binding' },
  compare: { mount: mountCompare, title: 'Compare two proteins' },
  score: { mount: mountScore, title: 'Score a structure' },
  viewer: { mount: mountViewerScreen, title: 'Viewer' },
  guide: { mount: mountGuide, title: 'Guide' },
  running: { mount: mountRunning, title: 'Running…' },
  results: { mount: mountResults, title: 'Results' },
};

// ---- light/dark, Guided/Expert and the accent colour all come from three attributes/variables ----
function applyAppearance() {
  const { theme, mode, accent } = store.get();
  const root = document.documentElement;
  root.dataset.theme = theme;
  root.dataset.mode = mode;
  root.dataset.look = store.get().look;
  const a = ACCENTS.find((x) => x.id === accent) || ACCENTS[0];
  root.style.setProperty('--accent', a[theme]);
  root.style.setProperty('--link', theme === 'dark' ? a.linkDark : a.linkLight);
  stage.refreshTheme();
}
let lastLook = '';
store.subscribe((s) => {
  const look = `${s.theme}|${s.mode}|${s.accent}|${s.look}`;
  if (look !== lastLook) { const reRender = lastLook && lastLook.split('|')[3] !== s.look; lastLook = look; applyAppearance(); if (reRender && current) render(); } // another look: redraw this screen
});

// ---- router ----
let current = null;
let routeToken = 0;
let firstRender = true; // on page load, leave focus alone so the first Tab reaches the skip link and the top bar

function parseHash() {
  const [name = '', param, sub] = location.hash.replace(/^#\/?/, '').split('/');
  return { name, param, sub };
}

async function render() {
  const { name, param, sub } = parseHash();
  const def = SCREENS[name] || SCREENS[''];
  const token = ++routeToken;
  current?.destroy?.();
  stage.editBox(null);
  stage.setBox(null);
  stage.setVisible(true); // a screen may have parked it for its own viewer
  current = def.mount({ ...ctx, param, sub });
  main.replaceChildren(current.el);
  current.el.dataset.path = `~/hybridock-pep/${name || 'home'}${param ? '/' + param : ''}`; // the terminal prompt line above every screen
  document.title = name in SCREENS && name !== '' ? `${def.title} · HybriDock-Pep` : 'HybriDock-Pep: see how a peptide binds a protein';
  stage.setSlot(current.el.querySelector('[data-stage-slot]'));
  window.scrollTo(0, 0);
  if (!firstRender) main.focus({ preventScroll: true }); // after in-app navigation, move focus to the new screen
  firstRender = false;
  current.el.querySelectorAll('h1, .eyebrow, .section-head h2').forEach((n, i) => decode(n, { delay: 80 * i, duration: 600 })); // headings decode in
  void token;
}

/** The server's /api/examples carry validated sites and the real receptor file; prefer them over my derived defaults. */
function applyBackendExamples(proteins) {
  for (const ex of adapter.examples || []) {
    const p = proteins.find((x) => x.backendExample === ex.id);
    if (!p) continue;
    Object.assign(p, {
      receptorPath: ex.receptor_path, site: { x: ex.site[0], y: ex.site[1], z: ex.site[2] }, box: ex.box,
      examplePeptide: ex.peptide, siteNote: p.siteNote, expect: ex.expect, blurb: ex.blurb, exampleNote: ex.note,
    });
  }
}

const intro = document.documentElement.classList.contains('intro-on') ? startIntro() : null;
mountCursorAscii();

async function boot() {
  try { sessionStorage.removeItem('hp-retry'); } catch { /* storage unavailable */ } // the page started: re-arm the one-time retry
  await initAdapter();
  ctx.adapter = adapter;
  try {
    const res = await fetchRetry(assetUrl('data/proteins.json'));
    const proteins = await res.json();
    if (adapter.kind === 'live') applyBackendExamples(proteins);
    store.set({ proteins });
  } catch {
    toast('Couldn’t load the protein list. Run HybriDock-Pep from a web server (see README).', 8000);
  }
  if (!store.get().historySeeded) store.set({ history: adapter.kind === 'demo' ? seedHistory(store.get().proteins) : [], historySeeded: true });
  applyAppearance();
  mountTopbar(ctx);
  intro?.brand(document.querySelector('.brand-text'));
  main.after(h('footer', { class: 'site-foot' },
    h('p', {}, `ΔG is an estimate: typically ±${TYPICAL_ERROR} kcal/mol.`),
    h('nav', { 'aria-label': 'More' }, h('a', { href: '#/guide' }, 'Guide'), h('a', { href: 'https://github.com/Tasty-Ramen2010/hybridock-pep', target: '_blank', rel: 'noopener noreferrer' }, 'Project on GitHub'))));
  addEventListener('hashchange', render);
  render();
  intro?.bootDone();
  resumeActiveRun();
}

/**
 * A real run takes minutes to hours and the server keeps working when the tab is closed or reloaded. The id of the run
 * in progress is saved when it starts, so on the next load pick it up again (and save its result to History).
 */
async function resumeActiveRun() {
  const a = store.get().activeRun;
  if (!a) return;
  if (adapter.kind !== 'live') { store.set({ activeRun: null }); return; }
  let snap;
  try { snap = await adapter.jobSnapshot(a.jobId); } catch { return; } // server unreachable right now: keep it for next time
  if (!snap) {
    store.set({ activeRun: null });
    toast('The run you started earlier is no longer on the server (it was restarted), so there is no result to show.', 8000);
    return;
  }
  toast(snap.state === 'running' ? 'Picking up the run you started earlier…' : 'Fetching the result of the run you started earlier…', 5000);
  runner.start(a.kind, a.job, { backTo: a.backTo, resume: { jobId: a.jobId, startedAt: a.startedAt } });
}

// Handy for debugging in the browser console.
window.hybridock = ctx;
boot();
