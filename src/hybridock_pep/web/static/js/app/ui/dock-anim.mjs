// dock-anim.mjs — what the running screen shows while a docking run goes. It is an ILLUSTRATION of how the method works,
// not the run's own output (the real poses only exist when it finishes):
//   stage "Generating shapes": copies of the peptide start at random spots around the protein and diffuse
//     (noisy, then settling) into binding poses. Every 12th pose is a slow take: one peptide, in detail.
//   "Relaxing clashes": a few copies flash red where they would collide, and fade.
//   "Ranking poses": the weaker copies fade, the best stay.
//   "Scoring binding": contact lines light up between the best pose and the protein while a scan runs.
// Drawn by Mol3D, so it works in both the toon look and the ASCII look.

import { placeHelixAt } from '../placement.mjs';
import { mulberry32 } from '../stage/math.mjs';

const K = 7;
const clamp = (x, a = 0, b = 1) => Math.max(a, Math.min(b, x));
const smooth = (x) => { x = clamp(x); return x * x * (3 - 2 * x); };

export function createDockAnim({ mol, structure, seq, site, getStage, hud }) {
  const n = seq.length;
  const center = site || structure.center;
  const R = Math.max(10, structure.radius || 20);
  const jit = (k) => [center[0] + (k ? Math.sin(k * 2.1) * 3.5 : 0), center[1] + (k ? Math.cos(k * 1.7) * 3.5 : 0), center[2] + (k ? Math.sin(k * 3.3) * 3.5 : 0)];
  const targets = Array.from({ length: K }, (_, k) => placeHelixAt(structure, n, jit(k), mulberry32(100 + k)));

  // contact lines of the best pose (each second residue to the nearest C-alpha within 8 Å)
  const contacts = [];
  const ca = structure.ca;
  for (let i = 0; i < n; i += 2) {
    const x = targets[0][i * 3], y = targets[0][i * 3 + 1], z = targets[0][i * 3 + 2];
    let best = null, bd = 64;
    for (const a of ca) { const d = (a.x - x) ** 2 + (a.y - y) ** 2 + (a.z - z) ** 2; if (d < bd) { bd = d; best = a; } }
    if (best) contacts.push([x, y, z, best.x, best.y, best.z]);
  }

  let cycle = 0, t0 = performance.now(), starts = null, lastStage = 0, stageT = t0, rng = mulberry32(7);
  const newStarts = () => {
    starts = Array.from({ length: K }, () => {
      const u = rng() * 2 - 1, ph = rng() * Math.PI * 2, s = Math.sqrt(1 - u * u), r = R * (1.25 + rng() * 0.5);
      const p = [structure.center[0] + s * Math.cos(ph) * r, structure.center[1] + u * r, structure.center[2] + s * Math.sin(ph) * r];
      const pts = placeHelixAt(structure, n, p, mulberry32((rng() * 1e9) | 0));
      for (let i = 0; i < pts.length; i++) pts[i] += (rng() - 0.5) * 7;
      return pts;
    });
  };
  newStarts();

  const bufs = Array.from({ length: K }, () => new Float32Array(n * 3));
  function frame(now) {
    const stage = getStage();
    if (stage !== lastStage) { lastStage = stage; stageT = now; }
    const slow = cycle % 12 === 11, dur = slow ? 9500 : 2800;
    let s = (now - t0) / dur;
    if (s > 1.2) { cycle++; t0 = now; s = 0; newStarts(); }
    const peps = [];
    const place = (k, u, noise) => {
      const out = bufs[k], A = starts[k], B = targets[k];
      for (let i = 0; i < n; i++) {
        const ui = clamp(u * 1.35 - 0.35 * (i / n)), e = smooth(ui), w = (1 - e) * (1 - e) * noise;
        for (let c = 0; c < 3; c++) {
          const j = i * 3 + c;
          out[j] = A[j] + (B[j] - A[j]) * e + Math.sin(now * 0.006 * (1 + i * 0.11) + k * 3.1 + c * 2.3 + i) * R * 0.1 * w;
        }
      }
      return out;
    };
    let text;
    if (stage === 0) {
      const u = clamp(s / 0.8);
      if (slow) {
        peps.push({ pts: place(0, u, 1.2), seq, layer: 'pep', alpha: 1, label: 'best' });
        text = `sampling · slow take (1 in 12)\ndenoise step ${String(Math.round(u * 50)).padStart(2, '0')}/50\n${'█'.repeat(Math.round(u * 24)).padEnd(24, '░')}`;
      } else {
        for (let k = 0; k < K; k++) peps.push({ pts: place(k, u, 1), seq, layer: k === 0 ? 'pep' : 'ghost', alpha: k === 0 ? 1 : 0.35 + 0.65 * smooth(u) });
        text = `sampling · pose ${cycle + 1}\ndenoise step ${String(Math.round(u * 50)).padStart(2, '0')}/50\n${'█'.repeat(Math.round(u * 24)).padEnd(24, '░')}`;
      }
      mol.setLinks([]);
    } else {
      const since = (now - stageT) / 2600;
      for (let k = 0; k < K; k++) {
        const pts = place(k, 1, 0.25);
        let layer = k === 0 ? 'pep' : 'ghost', alpha = k === 0 ? 1 : 0.7;
        if (stage === 1 && k % 2 === 0 && k > 0) { layer = 'bad'; alpha = 1 - clamp(since - 0.4); if (Math.sin(now * 0.02) > 0) alpha *= 0.4; }
        if (stage === 2 && k >= 2) alpha = 0.7 * (1 - clamp(since));
        if (stage === 3) alpha = k === 0 ? 1 : k === 1 ? 0.35 : 0;
        peps.push({ pts, seq, layer, alpha });
      }
      if (stage === 1) text = `relaxing · ${[...Array(K).keys()].filter((k) => k % 2 === 0 && k > 0).length} clashing poses removed`;
      else if (stage === 2) text = 'ranking · clustering the survivors';
      else {
        const dots = '·'.repeat(1 + (Math.floor(now / 300) % 4));
        text = `scoring ${dots}\n${'▓'.repeat(Math.floor((now / 90) % 24))}${'░'.repeat(24 - Math.floor((now / 90) % 24))}`;
        mol.setLinks(contacts);
      }
      if (stage < 3) mol.setLinks([]);
    }
    mol.setPeptides(peps);
    hud?.(`${text}\n\nillustration of the method`);
  }
  mol.onFrame = frame;
  return { destroy() { mol.onFrame = null; } };
}
