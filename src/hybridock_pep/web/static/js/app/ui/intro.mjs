// intro.mjs — the opening sequence, once per browser tab, always on a black screen:
//   1. an ASCII field with a peptide chain folding in the middle and a loading bar (it really waits for the app to boot),
//   2. an ASCII shimmer sweeping across the whole screen,
//   3. the name "HybriDock-Pep" as big ASCII art on the black screen (so it never sits on top of the page),
//   4. a ripple opens from the centre and reveals the front page while the ASCII title shrinks into the top-left corner,
//      where the real name takes over.
// Click or press any key to skip. The page head script adds html.intro-on only for the first visit on the home route.

import { GLYPHS } from './ascii-text.mjs';

const RAMP = ' .:-=+*#%@';
const SEQ = 'ETFSDLWKLLPE';
const LOAD_MS = 1900, SHIMMER_MS = 850, TITLE_MS = 2300, OPEN_MS = 1250, FLOAT_MS = 1000, GIVE_UP_MS = 12000;
const TEXT = 'HybriDock-Pep';
const BG = '#000', INK = '#e9e9f0';
const FS = 15, CW = 9, CH = 17;
const hash = (x, y, k) => { const s = Math.sin(x * 12.9898 + y * 78.233 + k * 37.719) * 43758.5453; return s - Math.floor(s); };
const ease = (t) => 1 - Math.pow(1 - t, 3);

export function startIntro() {
  const root = document.getElementById('intro');
  const html = document.documentElement;
  if (!root) return null;
  const canvas = document.createElement('canvas');
  root.append(canvas);
  const ctx = canvas.getContext('2d');
  const title = document.createElement('canvas');
  title.className = 'intro-title'; title.hidden = true;
  root.append(title);

  let w = 0, h = 0, cols = 0, rows = 0, dpr = 1;
  const fit = () => {
    dpr = Math.min(devicePixelRatio || 1, 2); w = innerWidth; h = innerHeight;
    canvas.width = w * dpr; canvas.height = h * dpr; ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    cols = Math.ceil(w / CW); rows = Math.ceil(h / CH);
  };
  fit();
  addEventListener('resize', fit);

  let brandEl = null, booted = false, done = false, raf = 0;
  const t0 = performance.now();
  let phase = 'load', phaseAt = t0, floated = false;
  const setPhase = (p, now) => { phase = p; phaseAt = now; };

  function finish() {
    if (done) return;
    done = true;
    cancelAnimationFrame(raf);
    removeEventListener('resize', fit);
    removeEventListener('pointerdown', skip); removeEventListener('keydown', skip);
    html.classList.remove('intro-on', 'intro-brand');
    try { sessionStorage.setItem('hp-intro', '1'); } catch { /* storage unavailable */ }
    root.remove();
  }
  function skip() { finish(); }
  addEventListener('pointerdown', skip); addEventListener('keydown', skip);
  setTimeout(() => { if (!booted) finish(); }, GIVE_UP_MS); // the app never started: do not hold the screen

  const levels = Array.from({ length: 8 }, () => []);
  const put = (x, y, ch, lv) => { if (lv > 0 && ch !== ' ' && x >= 0 && x < cols && y >= 0 && y < rows) levels[Math.min(7, lv)].push(ch, x, y); };
  const text = (str, cx, y, lv) => { const x0 = Math.round(cx - str.length / 2); for (let i = 0; i < str.length; i++) put(x0 + i, y, str[i], lv); };

  function drawLoad(now, progress) {
    const tt = (now - t0) / 1000;
    for (let y = 0; y < rows; y++) for (let x = 0; x < cols; x++) {
      const r = hash(x, y, Math.floor(tt * 6));
      if (r > 0.955) put(x, y, '.:·+'[(r * 997) % 4 | 0], 2);
    }
    const cy = Math.floor(rows / 2) - 2, span = Math.min(cols - 12, 72), x0 = Math.floor((cols - span) / 2);
    const reveal = progress * span;
    for (let i = 0; i < span; i++) {
      const yA = cy + Math.round(Math.sin(i * 0.33 + tt * 2.6) * 3), yB = cy + Math.round(Math.sin(i * 0.33 + tt * 2.6 + Math.PI) * 3);
      if (i < reveal - 3) {
        put(x0 + i, yA, SEQ[i % SEQ.length], 7);
        put(x0 + i, yB, i % 2 ? 'o' : '.', 4);
        if (i % 4 === 0) { const lo = Math.min(yA, yB), hi = Math.max(yA, yB); for (let y = lo + 1; y < hi; y++) put(x0 + i, y, ':', 2); }
      } else if (i < reveal) {
        put(x0 + i, yA, GLYPHS[(hash(i, 3, Math.floor(tt * 20)) * GLYPHS.length) | 0], 5);
      }
    }
    const pct = Math.round(progress * 100), n = cols < 64 ? 14 : 28, fill = Math.round(progress * n);
    text(`folding  [${'#'.repeat(fill)}${'-'.repeat(n - fill)}]  ${String(pct).padStart(3)}%`, cols / 2, cy + 8, 6);
    if (cols >= 64) text('hybridock-pep  ·  diffusion docking + calibrated ΔG', cols / 2, cy + 10, 3);
  }

  function drawShimmer(now) {
    const p = (now - phaseAt) / SHIMMER_MS, env = Math.sin(Math.PI * Math.min(1, p));
    for (let y = 0; y < rows; y++) for (let x = 0; x < cols; x++) {
      const v = (Math.sin((x * CW + y * CH * 1.3) / 64 - p * 9) + 1) / 2;
      const k = Math.floor(v * env * 9.99);
      put(x, y, RAMP[k], Math.min(7, k));
    }
  }

  function drawOpen(now) {
    const p = Math.min(1, (now - phaseAt) / OPEN_MS), maxR = Math.hypot(w, h) / 2 + 140, R = ease(p) * maxR, band = 120;
    ctx.fillStyle = bg; ctx.fillRect(0, 0, w, h);
    ctx.globalCompositeOperation = 'destination-out';
    const g = ctx.createRadialGradient(w / 2, h / 2, Math.max(0, R - band * 0.55), w / 2, h / 2, R + 2);
    g.addColorStop(0, 'rgba(0,0,0,1)'); g.addColorStop(1, 'rgba(0,0,0,0)');
    ctx.fillStyle = g; ctx.beginPath(); ctx.arc(w / 2, h / 2, R + 2, 0, 7); ctx.fill();
    ctx.globalCompositeOperation = 'source-over';
    for (let y = 0; y < rows; y++) for (let x = 0; x < cols; x++) {
      const d = Math.hypot(x * CW + CW / 2 - w / 2, y * CH + CH / 2 - h / 2), e = d - R;
      if (e < -band * 0.5) continue;
      if (e < band) { const k = Math.floor((1 - Math.abs(e) / band) * (0.6 + 0.4 * Math.sin(d / 14 - p * 20)) * 9.99); put(x, y, RAMP[Math.max(0, k)], Math.max(0, k)); }
      else { const r = hash(x, y, Math.floor(now / 160)); if (r > 0.94) put(x, y, '.:'[r > 0.97 ? 1 : 0], 2); }
    }
  }

  const bg = BG, ink = INK;

  function render() {
    ctx.font = `${FS}px ui-monospace, "SF Mono", Menlo, monospace`;
    ctx.textBaseline = 'top'; ctx.textAlign = 'left';
    ctx.fillStyle = ink;
    for (let lv = 1; lv < 8; lv++) {
      const a = levels[lv]; if (!a.length) continue;
      ctx.globalAlpha = [0, 0.14, 0.24, 0.36, 0.5, 0.68, 0.84, 1][lv];
      for (let i = 0; i < a.length; i += 3) ctx.fillText(a[i], a[i + 1] * CW, a[i + 2] * CH);
      a.length = 0;
    }
    ctx.globalAlpha = 1;
  }

  // ---- the title as ASCII art: the name is drawn once into a hidden raster, and every cell of it becomes a character ----
  let art = null;
  function buildArt() {
    const perLetter = w < 600 ? 6 : 12, cols = TEXT.length * perLetter;
    const target = Math.min(w * 0.88, 1040), cw = target / cols, chh = cw * 1.8;
    const probe = document.createElement('canvas').getContext('2d');
    probe.font = '700 100px ui-monospace, Menlo, monospace';
    const tw100 = probe.measureText(TEXT).width;
    const fs = 100 * cols / tw100, squash = cw / chh;               // text sized to the full width, then squashed to the cell shape
    const rows = Math.max(8, Math.ceil(fs * 1.2 * squash));
    const r = document.createElement('canvas'); r.width = cols; r.height = rows;
    const rc = r.getContext('2d', { willReadFrequently: true });
    rc.fillStyle = '#000'; rc.fillRect(0, 0, cols, rows);
    rc.fillStyle = '#fff'; rc.font = `700 ${fs}px ui-monospace, Menlo, monospace`; rc.textBaseline = 'middle'; rc.textAlign = 'center';
    rc.translate(cols / 2, rows / 2); rc.scale(1, squash); rc.fillText(TEXT, 0, fs * 0.04);
    const px = rc.getImageData(0, 0, cols, rows).data, cov = new Float32Array(cols * rows);
    for (let i = 0; i < cov.length; i++) cov[i] = px[i * 4] / 255;
    title.width = Math.ceil(cols * cw * dpr); title.height = Math.ceil(rows * chh * dpr);
    title.style.width = `${cols * cw}px`; title.style.height = `${rows * chh}px`;
    art = { cols, rows, cw, chh, cov, c: title.getContext('2d') };
    art.c.setTransform(dpr, 0, 0, dpr, 0, 0);
  }
  function drawArt(now, reveal) {
    if (!art) buildArt();
    const { cols, rows, cw, chh, cov, c } = art;
    c.clearRect(0, 0, cols * cw, rows * chh);
    c.font = `700 ${chh * 0.98}px ui-monospace, "SF Mono", Menlo, monospace`; c.textBaseline = 'top'; c.fillStyle = INK;
    const tt = now / 1000;
    for (let y = 0; y < rows; y++) for (let x = 0; x < cols; x++) {
      const v = cov[y * cols + x]; if (v < 0.12) continue;
      const on = hash(x, y, 1) < reveal;
      if (!on) { c.globalAlpha = 0.35; c.fillText(GLYPHS[(hash(x, y, Math.floor(tt * 14)) * GLYPHS.length) | 0], x * cw, y * chh); continue; }
      const shimmer = 0.82 + 0.18 * Math.sin(x * 0.45 - tt * 3.2 + y * 0.3);
      c.globalAlpha = Math.min(1, (0.45 + v * 0.7) * shimmer);
      c.fillText(RAMP[Math.min(RAMP.length - 1, 3 + Math.floor(v * (RAMP.length - 3.01)))], x * cw, y * chh);
    }
    c.globalAlpha = 1;
  }
  function placeTitle() {
    title.hidden = false; title.style.left = `${(w - parseFloat(title.style.width)) / 2}px`; title.style.top = `${(h - parseFloat(title.style.height)) / 2}px`;
  }
  function floatTitle() {
    floated = true;
    const to = brandEl ? brandEl.getBoundingClientRect() : { left: 16, top: 14, width: 120 };
    const from = title.getBoundingClientRect();
    title.style.transformOrigin = '0 0';
    title.getBoundingClientRect();
    const sc = to.width / from.width;
    title.style.transition = `transform ${FLOAT_MS}ms cubic-bezier(0.32, 0.72, 0, 1), opacity 420ms ease ${FLOAT_MS - 450}ms`;
    title.style.transform = `translate(${to.left - from.left}px, ${to.top - from.top}px) scale(${sc})`;
    title.style.opacity = '0';
    setTimeout(finish, FLOAT_MS + 80);
  }

  function frame(now) {
    if (done) return;
    raf = requestAnimationFrame(frame);
    const since = now - phaseAt;
    if (phase === 'load') {
      const timed = Math.min(1, (now - t0) / LOAD_MS) * 0.92;
      const p = booted && brandEl ? Math.max(timed, Math.min(1, timed + (now - t0 - LOAD_MS) / 400)) : timed;
      ctx.clearRect(0, 0, w, h); ctx.fillStyle = bg; ctx.fillRect(0, 0, w, h);
      drawLoad(now, booted && brandEl && now - t0 > LOAD_MS ? 1 : p);
      render();
      if (booted && brandEl && now - t0 > LOAD_MS + 250) setPhase('shimmer', now);
    } else if (phase === 'shimmer') {
      ctx.clearRect(0, 0, w, h); ctx.fillStyle = bg; ctx.fillRect(0, 0, w, h);
      drawShimmer(now); render();
      if (since > SHIMMER_MS) { buildArt(); placeTitle(); setPhase('title', now); }
    } else if (phase === 'title') { // black screen, the name resolving out of noise
      ctx.clearRect(0, 0, w, h); ctx.fillStyle = bg; ctx.fillRect(0, 0, w, h);
      drawArt(now, Math.min(1, since / (TITLE_MS * 0.55)));
      if (since > TITLE_MS) { html.classList.remove('intro-on'); setPhase('open', now); floatTitle(); }
    } else if (phase === 'open') { // the ripple reveals the page while the title flies to the corner
      ctx.clearRect(0, 0, w, h);
      root.style.background = 'transparent';
      drawOpen(now); render();
      if (since < FLOAT_MS) drawArt(now, 1);
      if (since > OPEN_MS) { ctx.clearRect(0, 0, w, h); setPhase('hold', now); }
    }
  }
  raf = requestAnimationFrame(frame);

  return {
    brand(el) { brandEl = el; },
    bootDone() { booted = true; },
    skip,
  };
}
