// viewer.mjs — the real molecular viewer used on the results page (3Dmol.js, vendored in static/vendor/).
//
// This is NOT the ambient canvas in stage.mjs. That one stays: it is the floating protein behind every
// screen and the binding-site box editor. This one is a WebGL viewer that mounts into an element, loads
// the receptor once, and swaps only the peptide model when another pose is picked.
//
//   const v = await createMolViewer(el);
//   v.setReceptor(pdbText);           // parsed once per result
//   v.setPeptide(pdbText, { focus: true });
//   v.setStyle('receptor', 'surface'); v.setStyle('peptide', 'ballstick');
//   v.setColorMode('chain');  v.setContacts(data);  v.setBox({center, size});
//
// Everything here is drawing. No contact or interaction geometry is computed in this file: the dashed
// lines and the contact residue list come from the server (/api/jobs/<id>/contacts), which types atoms
// with the same code the scorer uses (scoring/interaction_map.py).

import { assetUrl } from '../config.mjs';

let libPromise = null;

/** Load the vendored 3Dmol.js once. Rejects if the file is missing — the caller then keeps the old stage. */
export function loadViewerLib() {
  if (libPromise) return libPromise;
  libPromise = new Promise((resolve, reject) => {
    if (window['3Dmol']) { resolve(window['3Dmol']); return; }
    const s = document.createElement('script');
    s.src = assetUrl('vendor/3Dmol-min.js');
    s.async = true;
    s.onload = () => (window['3Dmol'] ? resolve(window['3Dmol']) : reject(new Error('3Dmol.js set no global.')));
    s.onerror = () => reject(new Error('Could not load static/vendor/3Dmol-min.js.'));
    document.head.append(s);
  });
  return libPromise;
}

// ---- residue classes -------------------------------------------------------------------------
// A mirror of _restype() in src/hybridock_pep/scoring/interaction_map.py, so "by residue type" colours
// residues into the same four classes the scorer itself types them into. Keep the two in step.
const POS_RES = ['LYS', 'ARG'];
const NEG_RES = ['ASP', 'GLU'];
const POL_RES = ['SER', 'THR', 'ASN', 'GLN', 'TYR', 'HIS', 'CYS'];
const AROM_RES = ['PHE', 'TYR', 'TRP', 'HIS'];

/** 'chg' | 'pol' | 'aro' | 'hyd' — the scorer's own order: charged, then polar, then aromatic, then the rest. */
export function resClass(resn) {
  const r = (resn || '').toUpperCase();
  if (POS_RES.includes(r) || NEG_RES.includes(r)) return 'chg';
  if (POL_RES.includes(r)) return 'pol';
  if (AROM_RES.includes(r)) return 'aro';
  return 'hyd';
}

export const RES_CLASS_LABEL = { chg: 'Charged', pol: 'Polar', aro: 'Aromatic', hyd: 'Hydrophobic' };
const RES_CLASS_COLOR = { chg: '#2f6fd0', pol: '#19a08c', aro: '#9a5bc0', hyd: '#c8973f' };
// PyMOL's "color by chain, heteroatoms by element": carbon takes the chain colour, N/O/S keep theirs.
const CHAIN_COLORS = ['#33ff33', '#cc33cc', '#33cccc', '#ffff33', '#ff9933', '#9999ff'];
const HETERO_COLOR = { N: '#3333ff', O: '#e8503c', S: '#e6c640', H: '#f0f0f0', P: '#ff8000' };
const SS_COLOR = { h: '#d9534f', s: '#3f7fc1', c: '#9aa0aa' };
const PEPTIDE_COLOR = '#e8a090'; // PyMOL salmon
// The default "toon" look: a soft ribbon that shifts colour from N- to C-terminus, and a chunky sunny peptide.
const TOON_STOPS = ['#ff6b8b', '#ff9f6b', '#c08cff', '#5fb4ff'];
const TOON_PEPTIDE = '#ffd23f';
const lerpHex = (a, b, t) => { const p = (h, i) => parseInt(h.slice(1 + i * 2, 3 + i * 2), 16); return '#' + [0, 1, 2].map((i) => Math.round(p(a, i) + (p(b, i) - p(a, i)) * t).toString(16).padStart(2, '0')).join(''); };
const toonAt = (t) => { const x = Math.min(0.999, Math.max(0, t)) * (TOON_STOPS.length - 1), i = Math.floor(x); return lerpHex(TOON_STOPS[i], TOON_STOPS[i + 1], x - i); };
const CONTACT_COLOR = '#ff6a00'; //      a receptor residue the peptide touches
const QUIET_COLOR = '#b9bfc8'; //        everything it does not
const COMPARE_COLOR = '#19a08c'; //      the second pose in "compare two poses"
const SURFACE_STYLE = { opacity: 0.75, colorscheme: 'whiteCarbon' };
const ATOM_STYLES = ['sticks', 'ballstick', 'spheres', 'lines']; // receptor styles drawn only around the pose
export const POCKET_SHELL = 10; //                                  Å around the peptide that get the atom style

export const COLOR_MODES = [
  { id: 'toon', label: 'Toon' },
  { id: 'chain', label: 'Chain' },
  { id: 'element', label: 'Element' },
  { id: 'restype', label: 'Residue type' },
  { id: 'ss', label: 'Structure' },
  { id: 'contact', label: 'Contacts' },
];

/** What the viewer opens with. The toolbar reads the same constant, so the controls cannot drift from it. */
export const DEFAULT_STYLE = { receptor: 'cartoon', peptide: 'ballstick' };
export const DEFAULT_COLOR_MODE = 'toon';

export const STYLES = [
  { id: 'cartoon', label: 'Cartoon' },
  { id: 'surface', label: 'Surface' },
  { id: 'sticks', label: 'Sticks' },
  { id: 'ballstick', label: 'Ball & stick' },
  { id: 'spheres', label: 'Spheres' },
  { id: 'lines', label: 'Lines' },
];

const resKey = (atom) => `${atom.chain || ''}:${atom.resi}`;

/**
 * A pose kept only as its C-alphas (the demo adapter, or History after the server forgot the run) has
 * no bonds, so sticks and lines would draw nothing. Join consecutive C-alphas with CONECT records so
 * every style has something to draw. A file with real atoms is returned untouched.
 */
export function caBonded(pdbText) {
  const atoms = pdbText.split('\n').filter((l) => l.startsWith('ATOM') || l.startsWith('HETATM'));
  if (atoms.length < 2 || !atoms.every((l) => l.slice(12, 16).trim() === 'CA')) return pdbText;
  const serial = (l) => String(parseInt(l.slice(6, 11), 10)).padStart(5);
  const conect = [];
  for (let i = 0; i + 1 < atoms.length; i++) conect.push(`CONECT${serial(atoms[i])}${serial(atoms[i + 1])}`);
  return pdbText.replace(/\nEND\s*$/, '') + '\n' + conect.join('\n') + '\nEND\n';
}

/**
 * Make the viewer. Resolves to null when 3Dmol or WebGL is unavailable, so the caller can fall back
 * to the canvas stage instead of showing an empty box.
 */
export async function createMolViewer(container) {
  let $3Dmol;
  try { $3Dmol = await loadViewerLib(); } catch { return null; }
  let viewer;
  try {
    viewer = $3Dmol.createViewer(container, { backgroundAlpha: 0, antialias: true, cartoonQuality: 6 });
  } catch { return null; }
  if (!viewer) return null;
  container.addEventListener('wheel', (e) => e.stopPropagation(), { capture: true, passive: true }); // no scroll-zoom: the wheel scrolls the page
  return new MolViewer(viewer, $3Dmol, container);
}

class MolViewer {
  constructor(viewer, lib, container) {
    this.v = viewer;
    this.lib = lib;
    this.el = container;
    this.receptor = null; //   3Dmol model, loaded once
    this.peptide = null; //    swapped per pose
    this.ghost = null; //       the compared pose, if any
    this.surfaces = []; //      surface handles, so they can be removed on a style change
    this.shapes = []; //        dashed interaction lines + the box
    this.labels = [];
    this.hoverLabel = null;
    this.contacts = null; //    the server's answer for the pose on screen
    this.style = { ...DEFAULT_STYLE };
    this.colorMode = DEFAULT_COLOR_MODE;
    this.showInteractions = true;
    this.box = null;
    this.showBox = false;
    this._surfToken = 0; // a surface is computed in the background; this drops the ones that arrive too late
    this.onPick = null;
    this._chainOrder = new Map(); // chain id -> the colour it was given, in the order the chains turned up

    this.el.addEventListener('dblclick', () => this.resetView());
    this._bindPicking();
  }

  // ---- models ------------------------------------------------------------------------------
  /** Parse the receptor once. Styles and later poses are applied on top of it without re-parsing. */
  setReceptor(pdbText) {
    if (this.receptor) this.v.removeModel(this.receptor);
    this.receptor = this.v.addModel(pdbText, 'pdb');
    this.v.setViewStyle({ style: 'outline', color: '#14121f', width: 0.045 });
    this._restyle();
    this.v.zoomTo();
    this.v.render();
  }

  /**
   * Swap the peptide pose. `focus` glides the camera back onto the whole complex instead of cutting:
   * a pose switch should read as a change of pose, not a flight into the pocket (that is what the
   * Focus pocket button is for), so the frame stays wide and the move is short.
   */
  setPeptide(pdbText, { focus = false } = {}) {
    if (this.peptide) this.v.removeModel(this.peptide);
    this.peptide = pdbText ? this.v.addModel(caBonded(pdbText), 'pdb') : null;
    this.peptideTrace = !!this.peptide && this.peptide.selectedAtoms({}).every((a) => a.atom === 'CA');
    this.contacts = null; //   the lines belong to the pose that has just left
    this._restyle();
    if (focus) this.v.zoomTo({}, 450);
    this.v.render();
  }

  /** The second pose of a comparison, drawn in its own colour (null clears it). */
  setComparePose(pdbText) {
    if (this.ghost) { this.v.removeModel(this.ghost); this.ghost = null; }
    if (pdbText) {
      this.ghost = this.v.addModel(caBonded(pdbText), 'pdb');
      this.ghostTrace = this.ghost.selectedAtoms({}).every((a) => a.atom === 'CA');
    }
    this._restyle();
    this.v.render();
  }

  hasCompare() { return !!this.ghost; }

  // ---- style and colour --------------------------------------------------------------------
  setStyle(which, style) { this.style[which] = style; this._restyle(); this.v.render(); }

  setColorMode(mode) { this.colorMode = mode; this._restyle(); this.v.render(); }

  /** The server's contact answer for the pose on screen: { residues, bonds }. Null = not available. */
  setContacts(data) {
    this.contacts = data;
    this._contactKeys = new Set((data?.residues || []).map((r) => `${r.chain || ''}:${r.res}`));
    this._restyle();
    this.v.render();
  }

  setInteractions(on) { this.showInteractions = on; this._restyle(); this.v.render(); }

  setBox(box) { this.box = box; this._restyle(); this.v.render(); }

  setBoxVisible(on) { this.showBox = on; this._restyle(); this.v.render(); }

  /** First and last residue number of each chain of the receptor (for the N-to-C colour ramp). */
  _resSpan() {
    if (this._spanOf === this.receptor && this._span) return this._span;
    const span = new Map();
    for (const a of this.receptor?.selectedAtoms({}) || []) {
      const k = a.chain || '', r = span.get(k);
      if (!r) span.set(k, [a.resi, a.resi]); else { r[0] = Math.min(r[0], a.resi); r[1] = Math.max(r[1], a.resi); }
    }
    this._spanOf = this.receptor; this._span = span;
    return span;
  }

  /** A colour function for one model, following the active colour mode. */
  _colorFunc(role) {
    const mode = this.colorMode;
    if (role === 'ghost') return () => COMPARE_COLOR;
    if (mode === 'toon') {
      if (role === 'peptide') return (atom) => (atom.elem === 'N' ? '#6ea8ff' : atom.elem === 'O' ? '#ff6b5e' : TOON_PEPTIDE);
      const span = this._resSpan();
      return (atom) => { const r = span.get(atom.chain || ''); return toonAt(r ? (atom.resi - r[0]) / Math.max(1, r[1] - r[0]) : 0); };
    }
    if (mode === 'restype') return (atom) => RES_CLASS_COLOR[resClass(atom.resn)];
    if (mode === 'ss') return (atom) => SS_COLOR[atom.ss] || SS_COLOR.c;
    if (mode === 'chain') {
      const order = this._chainOrder;
      return (atom) => {
        if (HETERO_COLOR[atom.elem]) return HETERO_COLOR[atom.elem];
        if (role === 'peptide') return PEPTIDE_COLOR;
        const c = atom.chain || '';
        if (!order.has(c)) order.set(c, order.size);
        return CHAIN_COLORS[order.get(c) % CHAIN_COLORS.length];
      };
    }
    if (mode === 'contact') {
      if (role === 'peptide') return () => PEPTIDE_COLOR;
      if (!this._contactKeys?.size) return () => QUIET_COLOR;
      return (atom) => (this._contactKeys.has(resKey(atom)) ? CONTACT_COLOR : QUIET_COLOR);
    }
    return null; // 'element': 3Dmol's own Jmol element colours, below
  }

  /** One style spec for 3Dmol, with the colour mode folded in. */
  _spec(style, role) {
    const trace = role !== 'receptor' && (role === 'ghost' ? this.ghostTrace : this.peptideTrace);
    const fn = this._colorFunc(role);
    const c = fn ? { colorfunc: fn } : { colorscheme: 'Jmol' };
    switch (style) {
      case 'sticks': return { stick: { radius: role === 'receptor' ? 0.12 : 0.16, ...c } };
      case 'ballstick': return { stick: { radius: 0.11, ...c }, sphere: { scale: 0.24, ...c } };
      case 'spheres': return { sphere: { scale: 0.9, ...c } };
      case 'lines': return { line: { linewidth: 2, ...c } };
      case 'surface': return { cartoon: { ...c, opacity: 0.9, thickness: 0.3, ...(trace ? { style: 'trace' } : {}) } }; // the surface itself is added separately
      default: return { cartoon: { ...c, thickness: 0.55, arrows: true, ...(trace ? { style: 'trace', thickness: 0.3 } : {}) } };
    }
  }

  _restyle() {
    const v = this.v;
    const gen = ++this._surfToken; // anything still being computed for an older look is now out of date
    for (const s of this.surfaces) { try { v.removeSurface(s); } catch { /* already gone */ } }
    this.surfaces = [];
    for (const s of this.shapes) { try { v.removeShape(s); } catch { /* already gone */ } }
    this.shapes = [];
    for (const l of this.labels) { try { v.removeLabel(l); } catch { /* already gone */ } }
    this.labels = [];
    v.setStyle({}, {});

    if (this.receptor) {
      const sel = { model: this.receptor };
      if (ATOM_STYLES.includes(this.style.receptor) && this.peptide) {
        // Every atom of a 4-chain protein is a hairball that hides the pose it is there to show. Draw the
        // protein as a quiet cartoon, and the chosen atom style only for the residues around the peptide.
        v.setStyle(sel, { cartoon: { colorfunc: () => QUIET_COLOR, opacity: 0.45, thickness: 0.25 } });
        const spec = this._spec(this.style.receptor, 'receptor');
        for (const [chain, resi] of this._pocketShell()) v.addStyle({ ...sel, chain: chain || undefined, resi }, spec);
      } else {
        v.setStyle(sel, this._spec(this.style.receptor, 'receptor'));
      }
      if (this.style.receptor === 'surface') this._addSurface(sel, gen);
    }
    if (this.peptide) v.setStyle({ model: this.peptide }, this._spec(this.style.peptide, 'peptide'));
    if (this.peptide && this.style.peptide === 'surface') this._addSurface({ model: this.peptide }, gen, 'peptide');
    if (this.ghost) v.setStyle({ model: this.ghost }, this._spec('sticks', 'ghost'));

    if (this.showInteractions) this._drawInteractions();
    if (this.showBox && this.box) this._drawBox();
  }

  /**
   * One translucent skin over the model. It is always the same white-carbon scheme (the look of a
   * published figure: white with red oxygens and blue nitrogens), not the active colour mode — a
   * surface tinted per residue turns to mud at this opacity, and the cartoon under it carries the
   * colour mode anyway.
   */
  /**
   * Residues (by chain) with any atom within POCKET_SHELL Å of the peptide: only what to *draw* in the
   * atom styles, not a contact analysis (the real contacts come from the server). 3Dmol's own `within`
   * selector matched no receptor atoms in this build, so the shell is measured here. Cached per pose.
   */
  _pocketShell() {
    if (this._shellFor === this.peptide && this._shell) return this._shell;
    const pep = this.peptide.selectedAtoms({});
    const cut2 = POCKET_SHELL * POCKET_SHELL;
    const byChain = new Map();
    for (const a of this.receptor.selectedAtoms({})) {
      for (const b of pep) {
        const dx = a.x - b.x, dy = a.y - b.y, dz = a.z - b.z;
        if (dx * dx + dy * dy + dz * dz <= cut2) {
          const c = a.chain || '';
          if (!byChain.has(c)) byChain.set(c, new Set());
          byChain.get(c).add(a.resi);
          break;
        }
      }
    }
    this._shell = new Map([...byChain].map(([c, set]) => [c, [...set]]));
    this._shellFor = this.peptide;
    return this._shell;
  }

  _addSurface(sel, token, role = 'receptor') {
    try {
      // chain mode = PyMOL's opaque coloured surface; other modes keep the translucent white one
      const fn = this.colorMode === 'chain' ? this._colorFunc(role) : null;
      const style = fn ? { opacity: 1, colorfunc: fn } : SURFACE_STYLE;
      const handle = this.v.addSurface(this.lib.SurfaceType.VDW, style, sel, sel);
      const keep = (h) => {
        if (token !== this._surfToken) { try { this.v.removeSurface(h); } catch { /* gone already */ } return; }
        this.surfaces.push(h);
        this.v.render();
      };
      // 3Dmol returns a handle that is also a promise; wait for it, or a later restyle can't remove it.
      if (handle && typeof handle.then === 'function') handle.then((h) => keep(h?.surfid ?? handle.surfid ?? h));
      else keep(handle?.surfid ?? handle);
    } catch { /* a surface is a nicety: a failure must not blank the viewer */ }
  }

  /**
   * The receptor residues the peptide touches, as sticks with labels, plus dashed H-bonds and salt
   * bridges. Every number here was computed by the server from the real pose file.
   */
  _drawInteractions() {
    const data = this.contacts;
    if (!data) return;
    const v = this.v;
    for (const r of data.residues || []) {
      const sel = { model: this.receptor, chain: r.chain || undefined, resi: r.res };
      v.addStyle(sel, { stick: { radius: 0.13, colorfunc: (atom) => RES_CLASS_COLOR[resClass(atom.resn)] } });
    }
    for (const b of data.bonds || []) {
      this.shapes.push(v.addCylinder({
        start: { x: b.rec.x, y: b.rec.y, z: b.rec.z },
        end: { x: b.pep.x, y: b.pep.y, z: b.pep.z },
        radius: 0.055, dashed: true, fromCap: 1, toCap: 1,
        color: b.kind === 'saltbridge' ? '#2f6fd0' : '#19a08c',
      }));
    }
    // The server sorts residues by how close they are, so the nearest few get the labels. More than
    // this and they overlap into an unreadable pile; the rest are still there on hover.
    for (const r of (data.residues || []).slice(0, 8)) {
      if (!r.label_at) continue;
      this.labels.push(v.addLabel(`${r.resn}${r.res}`, {
        position: { x: r.label_at[0], y: r.label_at[1], z: r.label_at[2] },
        fontSize: 10, fontColor: '#ffffff', backgroundColor: '#1d1d1f', backgroundOpacity: 0.55,
        borderThickness: 0, inFront: true, alignment: 'center',
      }));
    }
  }

  _drawBox() {
    const { center, size } = this.box;
    this.shapes.push(this.v.addBox({
      center: { x: center[0], y: center[1], z: center[2] },
      dimensions: { w: size, h: size, d: size },
      color: '#0071e3', opacity: 0.85, wireframe: true, linewidth: 2,
    }));
  }

  // ---- camera ------------------------------------------------------------------------------
  resetView() { this.v.zoomTo({}, 400); this.v.render(); }

  /** Glide to the peptide and the piece of receptor around it, so the pocket fills the frame. */
  focusPocket() {
    if (!this.peptide) { this.resetView(); return; }
    const pocket = { or: [{ model: this.peptide }, { model: this.receptor, within: { distance: 16, sel: { model: this.peptide } } }] };
    try { this.v.zoomTo(pocket, 500); } catch { this.v.zoomTo({ model: this.peptide }, 500); }
    this.v.render();
  }

  focusResidue(chain, resi) {
    this.v.zoomTo({ model: this.receptor, chain: chain || undefined, resi }, 450);
    this.v.zoom(0.5, 450);
    this.v.render();
  }

  /** Slow turntable for the home page; the caller pauses it while a hand is on the model. */
  spin(on) { this.v.spin(on ? 'y' : false, 0.6); }

  resize() { this.v.resize(); this.v.render(); }

  pngURI() { this.v.render(); return this.v.pngURI(); }

  destroy() {
    try { this.v.clear(); } catch { /* already torn down */ }
    try { this.v.removeAllModels(); } catch { /* already torn down */ }
  }

  // ---- hover and click ---------------------------------------------------------------------
  _bindPicking() {
    const v = this.v;
    const show = (atom) => {
      if (this.hoverLabel) { v.removeLabel(this.hoverLabel); this.hoverLabel = null; }
      if (!atom) return;
      const chain = atom.chain ? ` · chain ${atom.chain}` : '';
      this.hoverLabel = v.addLabel(`${atom.resn} ${atom.resi}${chain}`, {
        position: atom, fontSize: 12, fontColor: '#ffffff', backgroundColor: '#1d1d1f',
        backgroundOpacity: 0.78, borderThickness: 0, inFront: true,
      });
      v.render();
    };
    v.setHoverable({}, true, (atom) => show(atom), () => show(null));
    v.setClickable({}, true, (atom) => {
      if (!atom) return;
      this.focusResidue(atom.chain, atom.resi);
      this.onPick?.({ chain: atom.chain, res: atom.resi, resn: atom.resn });
    });
  }
}
