// viewer-panel.js — the 3D molecule viewer on the results page: the canvas it draws in, its toolbar,
// its legend, and the wiring that swaps poses.
//
// It owns no chemistry. Styles and colours go to stage/viewer.js (3Dmol.js); the contact residues and
// the dashed H-bonds/salt bridges come from the server, which computes them from the real pose file.
//
//   const panel = await mountViewer({ result, adapter, toast });
//   if (!panel) { /* 3Dmol or WebGL unavailable: keep the canvas stage */ }
//   panel.selectPose(3);

import { h, fill, saveBlob } from './dom.mjs';
import { icon } from './icons.mjs';
import { createMolViewer, COLOR_MODES, STYLES, RES_CLASS_LABEL, DEFAULT_STYLE, DEFAULT_COLOR_MODE, POCKET_SHELL } from '../stage/viewer.mjs';
import { loadProtein } from '../structures.mjs';

const SWATCHES = {
  chain: [['#8593a8', 'Receptor'], ['#ff9500', 'Peptide pose']],
  element: [['#909090', 'Carbon'], ['#3050f8', 'Nitrogen'], ['#ff0d0d', 'Oxygen'], ['#ffff30', 'Sulfur']],
  restype: Object.entries({ chg: '#2f6fd0', pol: '#19a08c', aro: '#9a5bc0', hyd: '#c8973f' }).map(([k, c]) => [c, RES_CLASS_LABEL[k]]),
  ss: [['#d9534f', 'Helix'], ['#3f7fc1', 'Sheet'], ['#9aa0aa', 'Loop']],
  contact: [['#ff6a00', 'Touches the peptide'], ['#b9bfc8', 'Rest of the receptor'], ['#ff9500', 'Peptide pose']],
};

const dot = (color, label) => h('span', {}, h('i', { class: 'dot', style: { background: color } }), label);
const dash = (color, label) => h('span', {}, h('i', { class: 'dot dash', style: { borderTopColor: color } }), label);

/** A labelled <select>: native, so it is keyboard and screen-reader accessible without any extra work. */
function picker(label, options, value, onChange, hint) {
  const sel = h('select', { class: 'vsel', title: hint, onChange: (e) => onChange(e.target.value) },
    ...options.map((o) => h('option', { value: o.id, selected: o.id === value }, o.label)));
  return h('label', { class: 'vfield' }, h('span', {}, label), sel);
}

/** An on/off chip. aria-pressed carries the state, so it reads correctly and works from the keyboard. */
function toggle(label, on, onChange) {
  const btn = h('button', { class: 'chip', type: 'button', 'aria-pressed': String(on) }, label);
  btn.addEventListener('click', () => {
    const next = btn.getAttribute('aria-pressed') !== 'true';
    btn.setAttribute('aria-pressed', String(next));
    onChange(next);
  });
  return btn;
}

/**
 * Build the viewer for one result. Resolves to null when the viewer can't run (no WebGL, or the vendored
 * library is missing), and the caller then keeps the canvas stage exactly as it was.
 */
export async function mountViewer({ result, adapter, toast, onPoseChange }) {
  const canvasHost = h('div', { class: 'viewer-canvas' });
  const viewer = await createMolViewer(canvasHost);
  if (!viewer) return null;

  let alive = true;
  let activeRank = null;
  const legend = h('div', { class: 'legend viewer-legend' });
  const status = h('p', { class: 'viewer-status', 'aria-live': 'polite' });
  const poses = result.poses || [];

  const paintLegend = () => {
    const rows = [...(SWATCHES[viewer.colorMode] || []).map(([c, l]) => dot(c, l))];
    if (viewer.hasCompare()) rows.push(dot('#19a08c', 'Compared pose'));
    if (viewer.showInteractions && viewer.contacts) {
      rows.push(dash('#19a08c', 'H-bond'), dash('#2f6fd0', 'Salt bridge'));
    }
    if (viewer.showBox) rows.push(h('span', {}, h('i', { class: 'dot box' }), `${Math.round(result.box || 30)} Å search box`));
    fill(legend, ...rows);
  };

  // ---- toolbar ----
  const interactionsChip = toggle('Interactions', true, (on) => { viewer.setInteractions(on); paintLegend(); });

  const compareOptions = [{ id: '', label: 'Compare: off' },
    ...poses.map((p) => ({ id: String(p.rank), label: `Compare with pose ${p.rank}` }))];

  const bar = h('div', { class: 'viewer-bar', role: 'group', 'aria-label': '3D view controls' },
    picker('Receptor', STYLES, DEFAULT_STYLE.receptor, (v) => { viewer.setStyle('receptor', v); }, `Sticks, ball & stick, spheres and lines are drawn for the residues within ${POCKET_SHELL} Å of the pose; the rest of the protein stays a faint cartoon so the pose can be seen.`),
    picker('Peptide', STYLES, DEFAULT_STYLE.peptide, (v) => { viewer.setStyle('peptide', v); }),
    picker('Colour', COLOR_MODES, DEFAULT_COLOR_MODE, (v) => { viewer.setColorMode(v); paintLegend(); }),
    poses.length > 1 && picker('Compare', compareOptions, '', (v) => compareWith(v ? Number(v) : null)),
    h('div', { class: 'viewer-bar-tail' },
      interactionsChip,
      toggle('30 Å box', false, (on) => { viewer.setBoxVisible(on); paintLegend(); }),
      h('button', { class: 'btn sm', type: 'button', onClick: () => viewer.focusPocket() }, icon('zap', 15), 'Focus pocket'),
      h('button', { class: 'btn sm', type: 'button', onClick: () => viewer.resetView() }, icon('history', 15), 'Reset view'),
      h('button', { class: 'btn sm', type: 'button', onClick: savePNG }, icon('download', 15), 'Save PNG'),
      h('button', { class: 'btn sm', type: 'button', onClick: toggleFullscreen }, icon('columns', 15), 'Fullscreen')));

  const el = h('div', { class: 'viewer' }, bar, canvasHost, status, legend);

  function savePNG() {
    try {
      const uri = viewer.pngURI();
      const bin = atob(uri.split(',')[1]);
      const bytes = Uint8Array.from(bin, (c) => c.charCodeAt(0));
      saveBlob(new Blob([bytes], { type: 'image/png' }), `${result.name.replace(/[^\w.-]+/g, '_')}_pose${activeRank || 1}.png`);
    } catch { toast('Couldn’t save the picture from this browser.'); }
  }

  function toggleFullscreen() {
    if (document.fullscreenElement) { document.exitFullscreen?.(); return; }
    el.requestFullscreen?.().then(() => viewer.resize()).catch(() => toast('This browser wouldn’t go fullscreen.'));
  }

  const onFs = () => { setTimeout(() => viewer.resize(), 60); };
  document.addEventListener('fullscreenchange', onFs);
  const ro = typeof ResizeObserver !== 'undefined' ? new ResizeObserver(() => viewer.resize()) : null;
  ro?.observe(canvasHost);

  async function compareWith(rank) {
    if (rank == null) { viewer.setComparePose(null); paintLegend(); return; }
    const text = await adapter.loadPoseText(result, rank);
    if (!alive) return;
    if (!text) { toast(`Pose ${rank} isn’t available to compare.`); return; }
    viewer.setComparePose(text);
    paintLegend();
  }

  /**
   * Swap the peptide to this pose, then fetch its contacts and draw them when they arrive. The first pose
   * is framed with the whole complex (a product shot); picking another one glides to the pocket.
   */
  let framed = false;
  async function selectPose(rank) {
    activeRank = rank;
    const text = await adapter.loadPoseText(result, rank);
    if (!alive || activeRank !== rank) return false;
    if (!text) { toast('That pose file isn’t available.'); return false; }
    viewer.setPeptide(text, { focus: framed });
    framed = true;
    status.textContent = poses.length ? `Pose ${rank} of ${poses.length}` : 'Your pose, scored';
    onPoseChange?.(rank);
    const contacts = await adapter.loadContacts?.(result, rank);
    if (!alive || activeRank !== rank) return true;
    viewer.setContacts(contacts || null);
    // Nothing to show is not the same as switched off: say which it is instead of leaving a dead control.
    interactionsChip.disabled = !contacts;
    interactionsChip.title = contacts ? '' : 'The pose file this needs is only on the server during a live run.';
    if (!contacts) status.textContent += ' · interactions need a live run';
    paintLegend();
    return true;
  }

  // ---- first paint ----
  const { text } = await loadProtein(result.protein);
  if (!alive) return null;
  viewer.setReceptor(text);
  if (result.kind === 'dock' && !result.blind && result.site) {
    viewer.setBox({ center: [result.site.x, result.site.y, result.site.z], size: result.box || 30 });
  }
  paintLegend();

  return {
    el,
    selectPose,
    destroy() {
      alive = false;
      ro?.disconnect();
      document.removeEventListener('fullscreenchange', onFs);
      viewer.destroy();
    },
  };
}
