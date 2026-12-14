// Hand-built SVG charts for the results page. Plot only measured values.

export const CLASS_COLOURS = { edema: '#D9A93E', core: '#C8613A', enhancing: '#9E2B3F' };
const NS = 'http://www.w3.org/2000/svg';
const el = (tag, attrs = {}, parent) => {
  const n = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  if (parent) parent.appendChild(n);
  return n;
};
export const fmt = (v, d = 1) => Number(v).toLocaleString('en-GB', { minimumFractionDigits: d, maximumFractionDigits: d });
const fmtInt = (v) => Number(v).toLocaleString('en-GB');

function niceMax(v) {
  if (v <= 0) return 1;
  const p = Math.pow(10, Math.floor(Math.log10(v)));
  const m = v / p;
  return (m <= 1 ? 1 : m <= 2 ? 2 : m <= 2.5 ? 2.5 : m <= 5 ? 5 : 10) * p;
}

/** Composition of the whole tumor: one stacked bar plus labelled values. */
export function stackedComposition(root, classes) {
  root.innerHTML = '';
  const total = classes.reduce((a, c) => a + c.voxels, 0);
  const bar = document.createElement('div');
  bar.className = 'stack';
  const labels = document.createElement('div');
  labels.className = 'stack-labels';
  for (const c of classes) {
    const seg = document.createElement('div');
    seg.style.background = CLASS_COLOURS[c.key];
    seg.style.flexGrow = total ? String(c.voxels) : '1';
    seg.style.flexBasis = '0';
    const share = total ? (c.voxels / total) * 100 : 0;
    seg.title = `${c.name}: ${fmt(c.volume_ml, 2)} mL (${fmt(share)}% of labelled tumor voxels)`;
    if (!c.voxels) seg.style.display = 'none';
    bar.appendChild(seg);
    const lab = document.createElement('div');
    lab.style.borderColor = CLASS_COLOURS[c.key];
    lab.innerHTML = `<b>${fmt(c.volume_ml, 1)} <small style="font-size:.6em;color:var(--muted)">mL</small></b>
      <span>${c.name} · ${fmt(share)}%</span>`;
    labels.appendChild(lab);
  }
  root.append(bar, labels);
}

/** Per-slice voxel counts along the axial axis, one 2px line per class, with crosshair tooltip. */
export function axialProfile(root, profile, classes) {
  root.innerHTML = '';
  const keys = classes.map((c) => c.key);
  const n = profile[keys[0]].length;
  let lo = n, hi = 0;
  for (const k of keys) profile[k].forEach((v, i) => { if (v > 0) { lo = Math.min(lo, i); hi = Math.max(hi, i); } });
  if (lo > hi) {
    root.innerHTML = '<p class="muted small">No tumor voxels were predicted, so there is no distribution to plot.</p>';
    return;
  }
  lo = Math.max(0, lo - 6); hi = Math.min(n - 1, hi + 6);

  const legend = document.createElement('div');
  legend.className = 'chart-legend';
  legend.innerHTML = classes.map((c) => `<span><i style="background:${CLASS_COLOURS[c.key]}"></i>${c.name}</span>`).join('');
  root.appendChild(legend);

  const W = 640, H = 240, m = { l: 48, r: 12, t: 10, b: 30 };
  const iw = W - m.l - m.r, ih = H - m.t - m.b;
  const ymax = niceMax(Math.max(...keys.map((k) => Math.max(...profile[k].slice(lo, hi + 1)))));
  const x = (i) => m.l + ((i - lo) / Math.max(1, hi - lo)) * iw;
  const y = (v) => m.t + ih - (v / ymax) * ih;

  const svg = el('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': 'Predicted voxels per axial slice by class' }, root);
  const grid = el('g', { class: 'grid' }, svg);
  const axis = el('g', { class: 'axis' }, svg);
  const mant = ymax / Math.pow(10, Math.floor(Math.log10(ymax)));
  const div = mant === 1 || mant === 2 ? 4 : 5;
  for (let t = 0; t <= div; t++) {
    const v = (ymax / div) * t;
    el('line', { x1: m.l, x2: W - m.r, y1: y(v), y2: y(v) }, grid);
    const tx = el('text', { x: m.l - 8, y: y(v) + 3.5, 'text-anchor': 'end' }, axis);
    tx.textContent = v >= 1000 ? `${fmt(v / 1000, v % 1000 ? 1 : 0)}k` : fmtInt(v);
  }
  const step = Math.max(1, Math.round((hi - lo) / 6 / 5) * 5);
  for (let i = Math.ceil(lo / step) * step; i <= hi; i += step) {
    const tx = el('text', { x: x(i), y: H - 10, 'text-anchor': 'middle' }, axis);
    tx.textContent = i;
  }
  for (const c of classes) {
    const d = profile[c.key].slice(lo, hi + 1).map((v, j) => `${j ? 'L' : 'M'}${x(lo + j).toFixed(1)},${y(v).toFixed(1)}`).join('');
    el('path', { d, fill: 'none', stroke: CLASS_COLOURS[c.key], 'stroke-width': 2, 'stroke-linejoin': 'round', 'stroke-linecap': 'round' }, svg);
  }

  const cross = el('line', { y1: m.t, y2: m.t + ih, stroke: 'var(--ink-2)', 'stroke-width': 1, opacity: 0 }, svg);
  const dots = classes.map((c) => el('circle', { r: 4, fill: CLASS_COLOURS[c.key], stroke: '#fff', 'stroke-width': 2, opacity: 0 }, svg));
  const hit = el('rect', { x: m.l, y: m.t, width: iw, height: ih, fill: 'transparent' }, svg);
  const tip = document.createElement('div');
  tip.className = 'tooltip';
  root.appendChild(tip);

  const xAxisLabel = document.createElement('p');
  xAxisLabel.className = 'micro muted';
  xAxisLabel.style.marginTop = '2px';
  xAxisLabel.textContent = 'Axial slice index on the resampled grid (inferior → superior). Y axis: predicted voxels in that slice.';
  root.appendChild(xAxisLabel);

  const move = (ev) => {
    const r = svg.getBoundingClientRect();
    const px = ((ev.clientX - r.left) / r.width) * W;
    const i = Math.round(lo + ((px - m.l) / iw) * (hi - lo));
    if (i < lo || i > hi) return;
    cross.setAttribute('x1', x(i)); cross.setAttribute('x2', x(i)); cross.setAttribute('opacity', 0.5);
    classes.forEach((c, j) => { dots[j].setAttribute('cx', x(i)); dots[j].setAttribute('cy', y(profile[c.key][i])); dots[j].setAttribute('opacity', 1); });
    tip.innerHTML = `<b>Slice ${i}</b>` + classes.map((c) =>
      `<div><span><i style="background:${CLASS_COLOURS[c.key]}"></i>${c.short}</span><span class="mono">${fmtInt(profile[c.key][i])}</span></div>`).join('');
    tip.style.left = `${(x(i) / W) * r.width}px`;
    tip.style.top = `${legend.offsetHeight + (m.t / H) * r.height + 8}px`;
    tip.classList.add('is-on');
  };
  hit.addEventListener('pointermove', move);
  hit.addEventListener('pointerleave', () => {
    tip.classList.remove('is-on');
    cross.setAttribute('opacity', 0);
    dots.forEach((d) => d.setAttribute('opacity', 0));
  });
}

/** Stage durations as one segmented bar (forest ramp: these are sequential steps, not categories). */
export function timingBar(root, timings) {
  const parts = [
    ['Load & resample', timings.preprocess_s, '#244C43'],
    ['Inference', timings.inference_s, '#4F8A7F'],
    ['Threshold', timings.threshold_s, '#76AFA5'],
    ['Measure & surfaces', timings.analysis_s, '#A8B9A5'],
  ].filter((p) => p[1] != null);
  root.innerHTML = '';
  const bar = document.createElement('div');
  bar.className = 'timing';
  const labels = document.createElement('div');
  labels.className = 'timing-labels';
  for (const [name, v, c] of parts) {
    const d = document.createElement('div');
    d.style.flex = `${Math.max(v, 0.02)} 0 0`;
    d.style.background = c;
    d.title = `${name}: ${fmt(v, 2)} s`;
    bar.appendChild(d);
    labels.insertAdjacentHTML('beforeend', `<span><i style="background:${c}"></i>${name} <span class="mono">${fmt(v, 2)} s</span></span>`);
  }
  root.append(bar, labels);
}
