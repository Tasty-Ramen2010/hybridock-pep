// home.js — the dashboard. The "Try an example" card is the hero: the floating protein sits right on it.

import { h } from './dom.mjs';
import { icon } from './icons.mjs';
import { loadProtein } from '../structures.mjs';
import { fmt, fmtSigned } from '../interpret.mjs';
import { EXAMPLE, EXPERT_DEFAULTS, TYPICAL_ERROR, assetUrl, backend } from '../config.mjs';
import { dockJob, findProtein } from '../jobs.mjs';
import { namedPeptide } from '../peptides.mjs';
import { freshCompare, freshScore, freshSetup } from '../state.mjs';
import { adapter, adapterFor, demoAdapter, estimateTrusted, firstRunPending, noGpu } from '../adapter.mjs';
import { fmtDate, fmtDuration, saveBlob } from './dom.mjs';
import { openHistory } from './history.mjs';
import { toast } from './toast.mjs';
import { createMolViewer } from '../stage/viewer.mjs';

export function mountHome(ctx) {
  const { store, stage, go, runner } = ctx;
  let alive = true;

  const stats = [
    { label: 'Mean absolute error', tech: 'kcal/mol, leakage-free CV', ref: h('span') },
    { label: 'PDBbind peptide complexes', tech: 'n = 865, 60% identity clusters', ref: h('span') },
    { label: 'Typical error of one ΔG', tech: 'kcal/mol', ref: h('span') },
    { label: 'Your predictions', tech: 'saved in this browser', ref: h('span') },
  ];
  const statsNote = h('p', { class: 'stats-note' });

  const startNew = (reset, path) => () => { store.set(reset()); go(path); };

  // Recent predictions: the last four runs, each reopenable and (for a dock run) downloadable.
  // Runs are saved automatically in this browser; "See all" opens the full History drawer.
  const recentList = h('ul', { class: 'recent-list' });
  const recentSection = h('section', { class: 'recent', 'aria-labelledby': 'recent-title', hidden: true },
    h('div', { class: 'section-head' },
      h('h2', { id: 'recent-title' }, 'Recent predictions'),
      h('button', { class: 'btn sm ghost', type: 'button', onClick: () => openHistory(ctx) }, 'See all')),
    recentList);

  async function downloadRanked(entry) {
    try {
      let result = entry.result;
      if (!result && entry.demo && entry.job) result = await demoAdapter.runDock(entry.job, { instant: true });
      if (!result?.poses?.length) throw new Error('This run’s pose list wasn’t saved, so there is nothing to download.');
      const file = await adapterFor(result).download(result, 'ranked_csv');
      saveBlob(file.blob, file.filename);
    } catch (err) { toast(err.message, 6000); }
  }

  function renderRecent(hist) {
    recentSection.hidden = !hist.length;
    recentList.replaceChildren(...hist.slice(0, 4).map((e) => h('li', { class: 'recent-card' },
      h('button', { class: 'recent-open', type: 'button', onClick: () => go(`/results/${e.id}`) },
        h('span', { class: 'name' }, e.name),
        h('span', { class: 'when' }, fmtDate(e.createdAt), e.demo && ' ', e.demo && h('span', { class: 'badge-demo' }, 'Demo')),
        h('span', { class: 'val nums' }, e.headline.label === 'ΔΔG' ? fmtSigned(e.headline.value) : fmt(e.headline.value), h('small', {}, `${e.headline.label} kcal/mol`))),
      e.kind === 'dock' && h('button', { class: 'btn sm ghost recent-dl', type: 'button', 'aria-label': `Download the ranked list for ${e.name}`, onClick: () => downloadRanked(e) }, 'Download'))));
  }

  // The example: the p53 peptide on MDM2 in demo mode; with the live server, its own validated example (a known binder).
  const live = adapter.kind === 'live';
  const proteins = store.get().proteins;
  const backendEx = live ? adapter.examples?.[0] : null;
  const exProtein = (backendEx && proteins.find((p) => p.backendExample === backendEx.id)) || findProtein(proteins, EXAMPLE.proteinKey);
  const exPeptide = backendEx && exProtein?.backendExample ? backendEx.peptide : EXAMPLE.peptide;
  const exJob = () => dockJob({
    proteinRef: exProtein, peptide: exPeptide, siteMode: 'known', site: exProtein.site, box: exProtein.box,
    thorough: 'quick', expert: { ...EXPERT_DEFAULTS },
  });
  const firstRun = () => (firstRunPending(adapter.env) ? ' The first prediction on this computer also downloads about 2.5 GB of model files, once.' : '');
  const timeNote = h('p', { class: 'small muted' }, live ? `A real quick run (25 poses).${firstRun()}` : 'Takes about 7 seconds in demo mode.');

  let exEstimate = null;
  function runExample() {
    if (!exProtein) return;
    runner.start('dock', { ...exJob(), estimateSeconds: exEstimate }, { backTo: '/' });
  }
  if (live && exProtein) {
    adapter.preview(exJob()).then(({ estimateSeconds }) => {
      exEstimate = estimateSeconds;
      if (noGpu(adapter.env)) timeNote.textContent = `A real quick run (25 poses). This machine has no GPU, so allow tens of minutes.${firstRun()}`;
      else if (estimateSeconds && estimateTrusted(adapter.env)) timeNote.textContent = `A real quick run (25 poses): roughly ${fmtDuration(estimateSeconds)} (an estimate for ${backend.remote ? 'the team’s computer' : 'this computer'}).${firstRun()}`;
    }).catch(() => {});
  }

  // The example, said in words first (a row of letters means nothing to someone new): its name, its letters, the protein.
  const named = namedPeptide(exPeptide);
  const exLine = h('p', { class: 'example-line' },
    h('span', { class: 'eyebrow' }, 'Example'),
    h('b', {}, named?.name || 'Peptide'), h('span', { class: 'mono pep' }, exPeptide), h('span', { class: 'muted' }, 'on'), h('b', {}, exProtein?.name || 'a protein'),
    !live && h('span', { class: 'badge-demo' }, 'Demo'));
  const exNote = live && backendEx
    ? h('p', { class: 'small muted' }, h('span', { class: 'chip' }, 'Known binder'), ' ', backendEx.blurb, backendEx.expect ? ` Expect around ${backendEx.expect.replace(/^around\s+/i, '')}.` : '')
    : h('p', { class: 'small muted' }, `${named ? `${named.about} ` : ''}Each letter is one amino acid. Pressing Run example shows a simulated result.`);

  // A live server that is missing something: say exactly what and how to fix it, instead of letting the first run fail.
  const MISSING = ['cli', 'vina', 'receptor_prep', 'scorer', 'models'];
  const broken = live && adapter.env ? MISSING.map((k) => [k, adapter.env.checks?.[k]]).filter(([, c]) => c && !c.ok) : [];
  const setupNotice = broken.length ? h('div', { class: 'notice', role: 'status' },
    h('b', {}, 'Setup isn’t finished on this computer.'),
    h('ul', {}, broken.map(([, c]) => h('li', {}, c.detail, ' is missing. Fix: ', h('code', { class: 'mono' }, c.fix)))),
    h('a', { class: 'tap', href: '#/guide/troubleshooting' }, 'Open the install guide')) : null;

  // The page came from a HybriDock-Pep server that is not answering (still starting, busy, or stopped): say so, never fall back to pretend results.
  const offlineNotice = live && !adapter.env ? h('div', { class: 'notice', role: 'alert' },
    h('b', {}, 'HybriDock-Pep isn’t answering. '), 'It may still be starting, or the window that runs it was closed. Wait a few seconds, then ',
    h('button', { class: 'btn sm', type: 'button', onClick: () => location.reload() }, 'Try again'), '.') : null;

  // On the public demo site (no app behind it): say so once, plainly, with the two commands that give the real thing.
  const INSTALL = 'git clone --recurse-submodules https://github.com/Tasty-Ramen2010/hybridock-pep.git\ncd hybridock-pep\n./install.sh';
  const copyInstall = h('button', { class: 'btn sm', type: 'button', 'aria-label': 'Copy the install commands', onClick: async () => {
    try { await navigator.clipboard.writeText(INSTALL); toast('Copied. Paste it into a terminal.'); } catch { toast('Couldn’t copy. Select the text and copy it by hand.'); }
  } }, icon('copy', 15), 'Copy');
  const demoNotice = live ? null : h('div', { class: 'notice get-app', role: 'note' },
    h('b', {}, backend.offline ? 'The live computer is offline right now. ' : 'This is the preview. '),
    backend.offline ? 'Until it is back, results here are simulated and marked Demo. Reload in a few minutes, or install the app on your own computer (about 30 minutes, once):'
      : 'Results here are simulated and marked Demo. For real predictions, install the app on your computer (about 30 minutes, once):',
    h('div', { class: 'cmd-wrap' }, h('pre', { class: 'cmd', tabindex: '0', 'aria-label': 'Install commands' }, INSTALL), copyInstall),
    h('p', { class: 'small' }, 'Then start it any time with ', h('code', { class: 'mono' }, './launch_web.sh'), '. Nothing to install? ',
      h('a', { class: 'tap', href: 'https://colab.research.google.com/github/Tasty-Ramen2010/hybridock-pep/blob/master/notebooks/HybriDock_Pep_Colab.ipynb', target: '_blank', rel: 'noopener noreferrer' }, 'Open it in Google Colab'),
      ', or see ', h('a', { class: 'tap', href: '#/guide/get-started' }, 'every way to run it'), '.'));

  const heroCanvas = h('div', { class: 'hero-canvas', 'aria-hidden': 'true' });
  const heroLabel = h('p', { class: 'hero-caption mono' }, 'MDM2 · p53 peptide · PDB 1YCR');
  const method = [
    ['01', 'Sample', 'A diffusion model proposes peptide poses inside the binding site you define.'],
    ['02', 'Clean up', 'Clashes are filtered and poses clustered into distinct binding modes.'],
    ['03', 'Score', 'Geometry features and a learned affinity model give ΔG with a 95% interval.'],
    ['04', 'Interpret', 'Contacts, hydrogen bonds and salt bridges, plus ΔΔG between two proteins.'],
  ];

  const el = h('section', { class: 'screen home', 'aria-labelledby': 'home-title' },
    h('article', { class: 'hero-card' },
      heroCanvas,
      h('div', { class: 'hero-copy' },
        h('p', { class: 'eyebrow' }, 'Protein–peptide docking and affinity'),
        h('h1', { class: 'display home-title', id: 'home-title' }, 'Dock a peptide. Get a calibrated ΔG.'),
        h('p', { class: 'lede' }, 'Diffusion-based pose sampling with a peptide-specific affinity model: MAE 1.35 kcal/mol on a leakage-free split of 865 PDBbind complexes.'),
        h('div', { class: 'row' },
          h('button', { class: 'btn primary lg', type: 'button', onClick: startNew(() => ({ setup: freshSetup() }), '/predict') }, 'New prediction'),
          h('button', { class: 'btn ghost lg', type: 'button', onClick: runExample }, 'Run example', icon('chevron', 16))),
        exLine,
        exNote,
        timeNote,
        offlineNotice,
        setupNotice,
        demoNotice),
      heroLabel,
      h('div', { class: 'hero-slot stage-slot', 'data-stage-slot': '' })),

    h('div', { class: 'stats reveal', role: 'list' },
      stats.map((s) => h('div', { class: 'stat', role: 'listitem' },
        h('div', { class: 'value nums' }, s.ref),
        h('div', { class: 'label' }, s.label, s.tech && h('span', { class: 'tech' }, s.tech)))),
      statsNote),

    h('section', { class: 'method reveal', 'aria-labelledby': 'method-title' },
      h('h2', { id: 'method-title' }, 'From sequence to binding mode'),
      h('ol', { class: 'method-steps' }, method.map(([n, t, d]) => h('li', {}, h('span', { class: 'n mono' }, n), h('h3', {}, t), h('p', {}, d))))),

    recentSection,

    h('div', { class: 'section-head reveal' }, h('h2', {}, 'Start something new')),
    h('div', { class: 'start-row reveal' },
      startCard('Predict binding', 'Dock a peptide to a protein and get a binding strength.', 'Docking + ΔG', 'Start predicting', startNew(() => ({ setup: freshSetup() }), '/predict'), true),
      startCard('Compare two proteins', 'See which of two proteins a peptide prefers.', 'Selectivity, ΔΔG', 'Compare proteins', startNew(() => ({ compare: freshCompare() }), '/compare')),
      startCard('Score a structure', 'Already have a bound pose? Score it directly.', 'Score an existing pose', 'Score a structure', startNew(() => ({ score: freshScore() }), '/score'))),
  );

  // Sections fade up as they scroll into view (skipped for reduced motion, and without IntersectionObserver).
  const still = matchMedia('(prefers-reduced-motion: reduce)').matches || !('IntersectionObserver' in window);
  const io = still ? null : new IntersectionObserver((es) => es.forEach((e) => { if (e.isIntersecting) { e.target.classList.add('in'); io.unobserve(e.target); } }), { threshold: 0.12 });
  el.querySelectorAll('.reveal').forEach((n) => (io ? io.observe(n) : n.classList.add('in')));

  // Each card carries a real button (that is what people look for); a click anywhere else on the card presses it too.
  function startCard(title, text, tech, buttonLabel, onClick, primary = false) {
    const btn = h('button', { class: 'btn', type: 'button', onClick }, buttonLabel, icon('chevron', 16));
    return h('article', { class: `start-card${primary ? ' dark' : ''}`, onClick: (e) => { if (!e.target.closest('button')) btn.click(); } },
      h('h3', {}, title), h('p', {}, text), h('span', { class: 'tech' }, tech), btn);
  }

  function update() {
    const s = store.get(), hist = s.history || [];
    stats[0].ref.textContent = '1.35';
    stats[1].ref.textContent = '865';
    stats[2].ref.textContent = `±${TYPICAL_ERROR}`;
    stats[3].ref.textContent = String(Math.max(s.runsTotal || 0, hist.length));
    statsNote.textContent = hist.some((e) => e.demo) ? 'These numbers include simulated Demo runs.' : '';
    renderRecent(hist);
  }
  const unsub = store.subscribe(update);
  update();

  // The hero model: MDM2 with its p53 peptide, drawn like PyMOL and slowly turning. If the 3D viewer can't start
  // (no WebGL), the old floating canvas stays as it was.
  let mol = null;
  const getText = (f) => fetch(assetUrl(`data/pdb/${f}`)).then((r) => { if (!r.ok) throw new Error(f); return r.text(); });
  (async () => {
    mol = await createMolViewer(heroCanvas);
    if (!mol || !alive) { mol?.destroy(); mol = null; if (alive) startCanvasStage(); return; }
    stage.setVisible(false);
    el.classList.add('has-viewer');
    const [rec, pep] = await Promise.all([getText('1YCR.pdb'), getText('1YCR_peptide.pdb')]);
    if (!alive) return;
    mol.setReceptor(rec);
    mol.setPeptide(pep, { focus: true });
    mol.setStyle('peptide', 'ballstick');
    mol.v.zoom(0.78, 0); // a little air around the model, so it clears the copy
    mol.v.render();
    requestAnimationFrame(() => el.classList.add('ready'));
    if (!matchMedia('(prefers-reduced-motion: reduce)').matches) {
      mol.spin(true);
      heroCanvas.addEventListener('pointerenter', () => mol.spin(false));
      heroCanvas.addEventListener('pointerleave', () => mol.spin(true));
    }
  })().catch(() => { if (alive && !mol) startCanvasStage(); });

  function startCanvasStage() {
    stage.setPeptide(exPeptide.length);
    stage.setDockPose(null);
    stage.setPeptideMode('float');
    if (exProtein) loadProtein(exProtein).then(({ structure }) => { if (alive) stage.setProtein(structure); }).catch(() => {});
  }

  return { el, destroy() { alive = false; unsub(); io?.disconnect(); mol?.spin(false); mol?.destroy(); } };
}
