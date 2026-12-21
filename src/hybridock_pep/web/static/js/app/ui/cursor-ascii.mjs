// cursor-ascii.mjs — while the pointer moves, letters (amino-acid codes and symbols) drop off its path and fade.
// Nothing is drawn when it is still. Off for touch screens and reduced motion.

import { GLYPHS, reduced } from './ascii-text.mjs';

export function mountCursorAscii() {
  if (matchMedia('(pointer: coarse)').matches || reduced()) return () => {};
  const canvas = document.createElement('canvas');
  canvas.className = 'cursor-ascii';
  canvas.setAttribute('aria-hidden', 'true');
  document.body.append(canvas);
  const ctx = canvas.getContext('2d');
  let w = 0, h = 0, dpr = 1;
  const fit = () => {
    dpr = Math.min(devicePixelRatio || 1, 2); w = innerWidth; h = innerHeight;
    canvas.width = w * dpr; canvas.height = h * dpr; ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  };
  fit();
  addEventListener('resize', fit);

  const mouse = { x: -100, y: -100, on: false };
  const bits = [];
  let lastSpawn = { x: 0, y: 0 };
  const onMove = (e) => {
    if (!mouse.on) lastSpawn = { x: e.clientX, y: e.clientY };
    mouse.x = e.clientX; mouse.y = e.clientY; mouse.on = true;
    if (Math.hypot(mouse.x - lastSpawn.x, mouse.y - lastSpawn.y) > 16) {
      lastSpawn = { x: mouse.x, y: mouse.y };
      bits.push({ x: mouse.x + (Math.random() - 0.5) * 10, y: mouse.y + (Math.random() - 0.5) * 10, vx: (Math.random() - 0.5) * 0.3, vy: 0.15 + Math.random() * 0.35, c: GLYPHS[(Math.random() * GLYPHS.length) | 0], born: performance.now(), life: 650 + Math.random() * 600 });
      if (bits.length > 60) bits.shift();
    }
  };
  const onLeave = () => { mouse.on = false; };
  addEventListener('pointermove', onMove, { passive: true });
  document.documentElement.addEventListener('pointerleave', onLeave);

  let raf = 0, ink = '#000', inkAt = 0;
  const frame = (now) => {
    raf = requestAnimationFrame(frame);
    if (document.hidden) return;
    if (now - inkAt > 500) { ink = getComputedStyle(document.body).color; inkAt = now; }
    ctx.clearRect(0, 0, w, h);
    ctx.font = '13px ui-monospace, "SF Mono", Menlo, monospace';
    ctx.textAlign = 'center'; ctx.textBaseline = 'middle'; ctx.fillStyle = ink;
    for (let i = bits.length - 1; i >= 0; i--) {
      const b = bits[i], age = (now - b.born) / b.life;
      if (age >= 1) { bits.splice(i, 1); continue; }
      b.x += b.vx; b.y += b.vy;
      ctx.globalAlpha = 0.55 * (1 - age);
      ctx.fillText(b.c, b.x, b.y);
    }
    ctx.globalAlpha = 1;
  };
  raf = requestAnimationFrame(frame);
  return () => { cancelAnimationFrame(raf); removeEventListener('pointermove', onMove); removeEventListener('resize', fit); canvas.remove(); };
}
