// viewer-screen.mjs — the dedicated viewer (#/viewer): one big, draggable view of a protein–peptide complex.
// Pick a complex (the built-in MDM2/p53 example, or any finished run in History) and a pose. Drag to rotate,
// double-click to reset. The standard look uses the 3Dmol viewer; the ASCII look draws the same complex as characters.

import { h } from './dom.mjs';
import { parsePDB } from '../pdb.mjs';
import { assetUrl } from '../config.mjs';
import { loadProtein } from '../structures.mjs';
import { adapterFor } from '../adapter.mjs';
import { createMolViewer } from '../stage/viewer.mjs';
import { Mol3D } from '../stage/mol3d.mjs';

const getText = async (f) => { const r = await fetch(assetUrl(f)); if (!r.ok) throw new Error(f); return r.text(); };

export async function loadExample() {
  const [rec, pep] = await Promise.all([getText('data/pdb/1YCR.pdb'), getText('data/pdb/1YCR_peptide.pdb')]);
  return { receptorText: rec, peptideText: pep, seq: 'ETFSDLWKLLPE', title: 'MDM2 + p53 peptide (1YCR)' };
}

export function mountViewerScreen(ctx) {
  const { store, go, param, stage } = ctx;
  stage.setVisible(false); // this screen has its own 3D view
  let alive = true, view = null;
  const look = store.get().look;
  const host = h('div', { class: 'viewer-full' });
  const status = h('p', { class: 'viewer-hint' }, 'drag to rotate · double-click to reset');
  const history = (store.get().history || []).filter((e) => e.kind === 'dock' && e.poses?.length);
  const options = [{ id: 'example', label: 'MDM2 + p53 peptide (example)' }, ...history.map((e) => ({ id: e.id, label: `${e.name}${e.demo ? ' (demo)' : ''}` }))];
  const sel = h('select', { class: 'vsel', 'aria-label': 'Complex', onChange: (e) => go(`/viewer/${e.target.value}`) }, options.map((o) => h('option', { value: o.id, selected: o.id === (param || 'example') }, o.label)));
  const poseSel = h('select', { class: 'vsel', 'aria-label': 'Pose', hidden: true });
  const resetBtn = h('button', { class: 'btn sm', type: 'button', onClick: () => (view?.reset ? view.reset() : view?.v?.zoomTo?.()) }, 'Reset view');
  const el = h('section', { class: 'screen viewer-screen', 'aria-labelledby': 'viewer-title' },
    h('div', { class: 'vscreen-bar' }, h('h1', { id: 'viewer-title' }, 'Viewer'), h('div', { class: 'row' }, sel, poseSel, resetBtn)),
    host, status);

  async function show(spec) { // spec: { receptorText, peptideText, seq, title }
    if (!alive) return;
    view?.destroy?.(); host.replaceChildren(); view = null;
    if (look === 'ascii') {
      const rec = parsePDB(spec.receptorText), pep = parsePDB(spec.peptideText);
      const m = new Mol3D(host, { look: 'ascii', spin: true });
      m.setReceptor(rec.ca);
      m.setPeptides([{ pts: Float32Array.from(pep.ca.flatMap((a) => [a.x, a.y, a.z])), seq: spec.seq, layer: 'pep' }]);
      view = m;
    } else {
      const v = await createMolViewer(host);
      if (!v) { status.textContent = '3D needs WebGL, which this browser does not have. Switch to the ASCII look (press A).'; return; }
      v.setReceptor(spec.receptorText); v.setPeptide(spec.peptideText, { focus: true }); v.setStyle('peptide', 'ballstick');
      view = v;
    }
  }

  (async () => {
    try {
      if (!param || param === 'example') return show(await loadExample());
      const result = history.find((e) => e.id === param);
      if (!result) return show(await loadExample());
      const { text } = await loadProtein(result.protein);
      const adapter = adapterFor(result);
      const fill = async (rank) => show({ receptorText: text, peptideText: await adapter.loadPoseText(result, rank), seq: result.peptide, title: result.name });
      poseSel.hidden = false;
      poseSel.replaceChildren(...result.poses.slice(0, 20).map((p) => h('option', { value: p.rank }, `pose ${p.rank} · ΔG ${p.deltaG}`)));
      poseSel.addEventListener('change', () => fill(Number(poseSel.value)));
      await fill(result.poses[0].rank);
    } catch (err) { status.textContent = `Couldn't load that complex (${err.message}).`; }
  })();

  return { el, destroy() { alive = false; view?.destroy?.(); } };
}
