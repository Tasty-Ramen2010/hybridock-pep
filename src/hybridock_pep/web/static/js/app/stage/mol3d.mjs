// mol3d.mjs — a small 3D engine for C-alpha traces, with two ways of drawing the same scene:
//   look 'gfx'   : thick outlined tubes and beads on a 2D canvas, colour shifting from N- to C-terminus (the toon look)
//   look 'ascii' : the same scene as characters, with a depth buffer: far is '.', near is '@', the peptide is its own letters
// Drag to rotate (with a little inertia), double-click to reset. No zoom. It owns no chemistry: you give it points.
//
//   const m = new Mol3D(host, { look: 'gfx', fog: '#07070c' });
//   m.setReceptor(ca);            // [{x,y,z,chain}] (from parsePDB().ca)
//   m.setPeptides([{ pts: Float32Array, seq: 'ETFS…', layer: 'pep' | 'ghost', alpha: 1 }]);
//   m.setLinks([[x1,y1,z1,x2,y2,z2], …]);   // dashed contact lines
//   m.onFrame = (now) => {…};     // called before each draw, to animate the peptides

const TOON = ['#ff6b8b', '#ff9f6b', '#c08cff', '#5fb4ff'];
const hex = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));
const mix = (a, b, t) => a.map((v, i) => Math.round(v + (b[i] - v) * t));
const rgb = (c) => `rgb(${c[0]},${c[1]},${c[2]})`;
const toonAt = (t) => { const x = Math.min(0.999, Math.max(0, t)) * (TOON.length - 1), i = Math.floor(x); return mix(hex(TOON[i]), hex(TOON[i + 1]), x - i); };
const AMINO = 'ACDEFGHIKLMNPQRSTVWY';
const RAMP = ' .,:;+=*o%#@';

export class Mol3D {
  constructor(host, { look = 'gfx', fog = '#07070c', spin = true } = {}) {
    this.host = host; this.look = look; this.fog = hex(fog); this.spin = spin;
    this.yaw = 0.6; this.pitch = -0.25; this.vyaw = 0; this.vpitch = 0; this.zoom = 1;
    this.rec = null; this.peps = []; this.links = []; this.center = [0, 0, 0]; this.R = 20;
    this.cw = 7; this.chh = 13;
    this.dragging = false; this.last = 0; this.alive = true; this.onFrame = null; this.pulse = 0;
    this._build();
    this._bind();
    this._ro = new ResizeObserver(() => this._fit()); this._ro.observe(host);
    this.raf = requestAnimationFrame((t) => this._tick(t));
  }

  // ---- scene ----
  setReceptor(ca) {
    const stride = ca.length > 1400 ? 2 : 1;
    const pts = [], brk = [];
    let prev = null;
    for (let i = 0; i < ca.length; i += stride) {
      const a = ca[i];
      brk.push(!prev || prev.chain !== a.chain || Math.hypot(a.x - prev.x, a.y - prev.y, a.z - prev.z) > 4.6 * stride ? 1 : 0);
      pts.push(a.x, a.y, a.z); prev = a;
    }
    this.rec = { pts: Float32Array.from(pts), brk: Uint8Array.from(brk), n: brk.length };
    const c = [0, 0, 0];
    for (let i = 0; i < this.rec.n; i++) for (let k = 0; k < 3; k++) c[k] += pts[i * 3 + k];
    this.center = c.map((v) => v / this.rec.n);
    let r = 1;
    for (let i = 0; i < this.rec.n; i++) r = Math.max(r, Math.hypot(pts[i * 3] - this.center[0], pts[i * 3 + 1] - this.center[1], pts[i * 3 + 2] - this.center[2]));
    this.R = r;
  }
  setPeptides(list) { this.peps = list; }
  setLinks(list) { this.links = list; }
  setLook(look) { if (look === this.look) return; this.look = look; this._build(); this._fit(); }
  reset() { this.yaw = 0.6; this.pitch = -0.25; this.zoom = 1; this.vyaw = this.vpitch = 0; }
  destroy() { this.alive = false; cancelAnimationFrame(this.raf); this._ro.disconnect(); this.host.replaceChildren(); }

  // ---- DOM ----
  _build() {
    this.host.replaceChildren();
    this.host.classList.add('mol3d');
    this.host.dataset.look = this.look;
    if (this.look === 'gfx') {
      this.canvas = document.createElement('canvas'); this.canvas.className = 'mol3d-canvas';
      this.host.append(this.canvas); this.ctx = this.canvas.getContext('2d');
    } else {
      this.layers = {};
      for (const k of ['rec', 'link', 'ghost', 'pep']) {
        const pre = document.createElement('pre'); pre.className = `mol3d-ascii mol3d-${k}`; pre.setAttribute('aria-hidden', 'true');
        this.host.append(pre); this.layers[k] = pre;
      }
    }
  }
  _fit() {
    const r = this.host.getBoundingClientRect();
    this.W = Math.max(50, r.width); this.H = Math.max(50, r.height);
    if (this.look === 'gfx') {
      this.dpr = Math.min(devicePixelRatio || 1, 2);
      this.canvas.width = this.W * this.dpr; this.canvas.height = this.H * this.dpr;
      this.ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    } else {
      this.cols = Math.floor(this.W / this.cw); this.rows = Math.floor(this.H / this.chh);
    }
  }
  _bind() {
    const el = this.host;
    el.style.touchAction = 'none'; el.style.cursor = 'grab';
    el.addEventListener('pointerdown', (e) => { this.dragging = true; this.px = e.clientX; this.py = e.clientY; this.vyaw = this.vpitch = 0; el.setPointerCapture(e.pointerId); el.style.cursor = 'grabbing'; });
    el.addEventListener('pointermove', (e) => {
      if (!this.dragging) return;
      const dx = e.clientX - this.px, dy = e.clientY - this.py; this.px = e.clientX; this.py = e.clientY;
      this.yaw += dx * 0.008; this.pitch = Math.max(-1.45, Math.min(1.45, this.pitch + dy * 0.008));
      this.vyaw = dx * 0.008; this.vpitch = dy * 0.008;
    });
    const up = () => { this.dragging = false; el.style.cursor = 'grab'; };
    el.addEventListener('pointerup', up); el.addEventListener('pointercancel', up);
    el.addEventListener('dblclick', () => this.reset());
  }

  // ---- projection ----
  _setup() {
    this.cy = Math.cos(this.yaw); this.sy = Math.sin(this.yaw); this.cp = Math.cos(this.pitch); this.sp = Math.sin(this.pitch);
    this.d = this.R * 3.2 / this.zoom;
    this.f = Math.min(this.W, this.H) * 0.5 * this.d / (this.R * 1.12);
  }
  _p(x, y, z, out) {
    x -= this.center[0]; y -= this.center[1]; z -= this.center[2];
    const x1 = x * this.cy + z * this.sy, z1 = -x * this.sy + z * this.cy;
    const y2 = y * this.cp - z1 * this.sp, z2 = y * this.sp + z1 * this.cp;
    const k = this.f / Math.max(1, this.d - z2);
    out[0] = this.W / 2 + x1 * k; out[1] = this.H / 2 - y2 * k; out[2] = z2; out[3] = k;
  }
  _near(z) { return Math.max(0, Math.min(1, (z / this.R + 1) / 2)); } // 0 far .. 1 near

  _tick(now) {
    if (!this.alive) return;
    this.raf = requestAnimationFrame((t) => this._tick(t));
    if (document.hidden || !this.W) { if (!this.W) this._fit(); return; }
    const dt = Math.min(50, now - (this.last || now)); this.last = now;
    if (!this.dragging) {
      this.yaw += this.vyaw; this.pitch = Math.max(-1.45, Math.min(1.45, this.pitch + this.vpitch)); this.vyaw *= 0.94; this.vpitch *= 0.94;
      if (this.spin && Math.abs(this.vyaw) < 0.002) this.yaw += dt * 0.00016;
    }
    this.pulse = now / 1000;
    this.onFrame?.(now);
    if (!this.rec) return;
    this._setup();
    if (this.look === 'gfx') this._drawGfx(); else if (now - (this._asciiAt || 0) > 33) { this._asciiAt = now; this._drawAscii(); }
  }

  // ---- gfx ----
  _drawGfx() {
    const ctx = this.ctx, W = this.W, H = this.H, a = [0, 0, 0, 0], b = [0, 0, 0, 0];
    ctx.clearRect(0, 0, W, H);
    const segs = [], rec = this.rec;
    const P = new Float32Array(rec.n * 4);
    for (let i = 0; i < rec.n; i++) { this._p(rec.pts[i * 3], rec.pts[i * 3 + 1], rec.pts[i * 3 + 2], a); P.set(a, i * 4); }
    for (let i = 1; i < rec.n; i++) if (!rec.brk[i]) segs.push({ z: (P[i * 4 + 2] + P[i * 4 - 2]) / 2, i, kind: 0 });
    for (const [pi, pep] of this.peps.entries()) {
      const n = pep.pts.length / 3, Q = new Float32Array(n * 4);
      for (let i = 0; i < n; i++) { this._p(pep.pts[i * 3], pep.pts[i * 3 + 1], pep.pts[i * 3 + 2], a); Q.set(a, i * 4); }
      pep._Q = Q;
      for (let i = 0; i < n; i++) segs.push({ z: Q[i * 4 + 2] + 0.01, pi, i, kind: 1 });
    }
    for (const [li, L] of this.links.entries()) { this._p(L[0], L[1], L[2], a); this._p(L[3], L[4], L[5], b); segs.push({ z: Math.max(a[2], b[2]) + 0.02, li, kind: 2, ax: a[0], ay: a[1], bx: b[0], by: b[1] }); }
    segs.sort((s, t) => s.z - t.z);
    ctx.lineCap = 'round'; ctx.lineJoin = 'round';
    for (const s of segs) {
      if (s.kind === 0) {
        const i = s.i, near = this._near(s.z), k = (P[i * 4 + 3] + P[i * 4 - 1]) / 2;
        const col = mix(toonAt(i / rec.n), this.fog, (1 - near) * 0.55);
        ctx.beginPath(); ctx.moveTo(P[i * 4 - 4], P[i * 4 - 3]); ctx.lineTo(P[i * 4], P[i * 4 + 1]);
        ctx.strokeStyle = 'rgba(8,6,16,0.92)'; ctx.lineWidth = k * 1.5 + 3; ctx.stroke();
        ctx.strokeStyle = rgb(col); ctx.lineWidth = k * 1.5; ctx.stroke();
        ctx.beginPath(); ctx.moveTo(P[i * 4 - 4] - k * 0.5, P[i * 4 - 3] - k * 0.6); ctx.lineTo(P[i * 4] - k * 0.5, P[i * 4 + 1] - k * 0.6);
        ctx.strokeStyle = 'rgba(255,255,255,0.22)'; ctx.lineWidth = k * 0.45; ctx.stroke(); // a soft highlight, so it reads as a tube
      } else if (s.kind === 1) {
        const pep = this.peps[s.pi], Q = pep._Q, i = s.i, n = Q.length / 4, k = Q[i * 4 + 3], al = (pep.alpha ?? 1);
        if (al <= 0.02) continue;
        const base = pep.layer === 'ghost' ? [255, 210, 63] : pep.layer === 'bad' ? [255, 95, 85] : [255, 210, 63];
        const col = mix(base, this.fog, (1 - this._near(s.z)) * (pep.layer === 'ghost' ? 0.35 : 0.2));
        ctx.globalAlpha = al * (pep.layer === 'ghost' ? 0.8 : 1);
        if (i > 0) {
          ctx.beginPath(); ctx.moveTo(Q[i * 4 - 4], Q[i * 4 - 3]); ctx.lineTo(Q[i * 4], Q[i * 4 + 1]);
          ctx.strokeStyle = 'rgba(8,6,16,0.9)'; ctx.lineWidth = k * 1.0 + 3; ctx.stroke(); ctx.strokeStyle = rgb(col); ctx.lineWidth = k * 1.0; ctx.stroke();
        }
        ctx.beginPath(); ctx.arc(Q[i * 4], Q[i * 4 + 1], k * 1.05, 0, 7);
        ctx.fillStyle = rgb(col); ctx.fill(); ctx.strokeStyle = 'rgba(8,6,16,0.92)'; ctx.lineWidth = 2; ctx.stroke();
        ctx.beginPath(); ctx.arc(Q[i * 4] - k * 0.5, Q[i * 4 + 1] - k * 0.55, k * 0.5, 0, 7); ctx.fillStyle = 'rgba(255,255,255,0.45)'; ctx.fill();
        if (i === n - 1 && pep.label && al > 0.5) { ctx.fillStyle = '#fff'; ctx.font = '600 11px ui-monospace, Menlo, monospace'; ctx.fillText(pep.label, Q[i * 4] + k * 2.2, Q[i * 4 + 1]); }
        ctx.globalAlpha = 1;
      } else {
        const on = 0.55 + 0.45 * Math.sin(this.pulse * 5 + s.li);
        ctx.setLineDash([4, 5]); ctx.beginPath(); ctx.moveTo(s.ax, s.ay); ctx.lineTo(s.bx, s.by);
        ctx.strokeStyle = `rgba(120,255,214,${0.35 + 0.55 * on})`; ctx.lineWidth = 1.6; ctx.stroke(); ctx.setLineDash([]);
      }
    }
  }

  // ---- ascii ----
  _drawAscii() {
    const { cols, rows } = this; if (!cols || !rows) return;
    const N = cols * rows, a = [0, 0, 0, 0], b = [0, 0, 0, 0];
    const zb = new Float32Array(N).fill(-1e9);
    const out = { rec: new Array(N).fill(' '), ghost: new Array(N).fill(' '), pep: new Array(N).fill(' '), link: new Array(N).fill(' ') };
    const zl = new Float32Array(N).fill(-1e9);
    const plot = (layer, x, y, z, ch, bias = 0) => {
      const c = Math.round(x / this.cw - 0.5), r = Math.round(y / this.chh - 0.5);
      if (c < 0 || c >= cols || r < 0 || r >= rows) return;
      const i = r * cols + c, zz = z + bias;
      if (zz < zb[i]) return;
      zb[i] = zz; out.rec[i] = layer === 'rec' ? ch : ' '; out.ghost[i] = layer === 'ghost' ? ch : ' '; out.pep[i] = layer === 'pep' ? ch : ' ';
    };
    const line = (layer, x1, y1, z1, x2, y2, z2, chf, bias) => {
      const steps = Math.max(1, Math.ceil(Math.max(Math.abs(x2 - x1) / this.cw, Math.abs(y2 - y1) / this.chh)));
      for (let s = 0; s <= steps; s++) { const t = s / steps, z = z1 + (z2 - z1) * t; plot(layer, x1 + (x2 - x1) * t, y1 + (y2 - y1) * t, z, chf(z, t), bias); }
    };
    const rec = this.rec, P = new Float32Array(rec.n * 4);
    for (let i = 0; i < rec.n; i++) { this._p(rec.pts[i * 3], rec.pts[i * 3 + 1], rec.pts[i * 3 + 2], a); P.set(a, i * 4); }
    const ramp = (z) => RAMP[Math.max(2, Math.min(RAMP.length - 1, 2 + Math.floor(this._near(z) * (RAMP.length - 2.01))))];
    for (let i = 1; i < rec.n; i++) if (!rec.brk[i]) {
      line('rec', P[i * 4 - 4], P[i * 4 - 3], P[i * 4 - 2], P[i * 4], P[i * 4 + 1], P[i * 4 + 2], (z) => ramp(z), 0);
      if (P[i * 4 + 3] > 3.2) plot('rec', P[i * 4] + this.cw, P[i * 4 + 1], P[i * 4 + 2], ramp(P[i * 4 + 2]), -0.3); // near parts get a second cell: bolder
    }
    for (const pep of this.peps) {
      const n = pep.pts.length / 3; if ((pep.alpha ?? 1) <= 0.15) continue;
      const layer = pep.layer === 'ghost' ? 'ghost' : 'pep', Q = [];
      for (let i = 0; i < n; i++) { this._p(pep.pts[i * 3], pep.pts[i * 3 + 1], pep.pts[i * 3 + 2], a); Q.push(a.slice()); }
      for (let i = 0; i < n; i++) {
        if (i) line(layer, Q[i - 1][0], Q[i - 1][1], Q[i - 1][2], Q[i][0], Q[i][1], Q[i][2], () => (layer === 'ghost' ? '·' : 'o'), 6);
        const letter = pep.seq ? pep.seq[i % pep.seq.length] : AMINO[(i * 7) % 20];
        plot(layer, Q[i][0], Q[i][1], Q[i][2], layer === 'ghost' ? letter.toLowerCase() : letter, 9);
      }
    }
    for (const [li, L] of this.links.entries()) {
      this._p(L[0], L[1], L[2], a); this._p(L[3], L[4], L[5], b);
      const on = Math.sin(this.pulse * 5 + li) > -0.3;
      if (on) { const steps = Math.max(1, Math.ceil(Math.max(Math.abs(b[0] - a[0]) / this.cw, Math.abs(b[1] - a[1]) / this.chh))); for (let s = 1; s < steps; s += 2) { const t = s / steps, c = Math.round((a[0] + (b[0] - a[0]) * t) / this.cw - 0.5), r = Math.round((a[1] + (b[1] - a[1]) * t) / this.chh - 0.5); if (c >= 0 && c < cols && r >= 0 && r < rows) out.link[r * cols + c] = ':'; } }
    }
    for (const k of ['rec', 'ghost', 'pep', 'link']) {
      const arr = out[k]; let s = '';
      for (let r = 0; r < rows; r++) s += arr.slice(r * cols, (r + 1) * cols).join('') + '\n';
      this.layers[k].textContent = s;
    }
    void zl;
  }
}
