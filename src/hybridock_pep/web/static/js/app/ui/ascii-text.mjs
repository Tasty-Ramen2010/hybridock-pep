// ascii-text.mjs — the "decode" effect: a piece of text starts as random glyphs and resolves left to right.
// Used on headings, tags and nav labels. Skipped for reduced motion. The real text is kept in aria-label.

export const GLYPHS = '01ACDEFGHIKLMNPQRSTVWY.:-=+*#%@';
export const reduced = () => matchMedia('(prefers-reduced-motion: reduce)').matches;

export function decode(el, { duration = 650, delay = 0 } = {}) {
  if (!el || reduced() || el.children.length) return;
  const text = el.dataset.asciiText ?? el.textContent;
  if (!text.trim()) return;
  el.dataset.asciiText = text;
  if (!el.hasAttribute('aria-label')) el.setAttribute('aria-label', text);
  const token = (el._decode = (el._decode || 0) + 1);
  const width = el.offsetWidth;
  if (width) el.style.minWidth = `${width}px`; // the box does not jiggle while the glyphs change
  const t0 = performance.now() + delay;
  let last = 0;
  const finish = () => { el.textContent = text; el.style.minWidth = ''; };
  const frame = (now) => {
    if (el._decode !== token) return;
    if (now < t0) { requestAnimationFrame(frame); return; }
    const p = Math.min(1, (now - t0) / duration);
    if (p >= 1) { finish(); return; }
    if (now - last > 42) {
      last = now;
      let out = '';
      for (let i = 0; i < text.length; i++) out += text[i] === ' ' || i < p * text.length ? text[i] : GLYPHS[(Math.random() * GLYPHS.length) | 0];
      el.textContent = out;
    }
    requestAnimationFrame(frame);
  };
  requestAnimationFrame(frame);
}
