// Multi-planar MRI slice viewer with segmentation overlay.
// Volumes arrive as raw uint8 arrays in C order on the RAS grid: idx = (x*Y + y)*Z + z.
// Display convention is radiological: patient right on screen left.

const LABEL_RGB = { 2: [217, 169, 62], 1: [200, 97, 58], 4: [158, 43, 63] };
const LABEL_NAME = { 0: '—', 1: 'Necrotic / non-enhancing core', 2: 'Peritumoral edema', 4: 'Enhancing tumor' };
export const PLANES = {
  axial: { axis: 2, name: 'Axial', letters: ['R', 'L', 'A', 'P'] },
  coronal: { axis: 1, name: 'Coronal', letters: ['R', 'L', 'S', 'I'] },
  sagittal: { axis: 0, name: 'Sagittal', letters: ['A', 'P', 'S', 'I'] },
};
const MIN_ZOOM = 0.5, MAX_ZOOM = 12;

export class SliceViewer {
  constructor({ viewport, srcPane, ovlPane, thumbs, scrub, range, onChange }) {
    this.viewport = viewport;
    this.panes = { source: srcPane, overlay: ovlPane };
    this.canvases = { source: srcPane.querySelector('canvas'), overlay: ovlPane.querySelector('canvas') };
    this.thumbsEl = thumbs;
    this.scrubEl = scrub;
    this.range = range;
    this.onChange = onChange || (() => {});
    this.state = {
      plane: 'axial', modality: 0, opacity: 0.55, style: 'fill', crosshair: true,
      enabled: { 1: true, 2: true, 4: true }, zoom: 1, panX: 0, panY: 0, compare: 'side', swipe: 0.5, surround: 'light',
    };
    this.cursor = [0, 0, 0];
    this.hover = null;
    this.mods = [null, null, null, null];
    this.labels = null;
    this.off = { base: document.createElement('canvas'), comp: document.createElement('canvas') };
    this._raf = 0;
    this._bind();
    new ResizeObserver(() => this.render()).observe(viewport);
  }

  // ── data ────────────────────────────────────────────────────────────
  async load(runId, meta, fetchVol) {
    this.runId = runId;
    this.meta = meta;
    this.fetchVol = fetchVol;
    const [X, Y, Z] = meta.stats.grid_shape;
    this.dims = { X, Y, Z };
    this.spacing = meta.stats.spacing_mm;
    this.mods = [null, null, null, null];
    this.labels = null;
    this.labels = await fetchVol('labels');
    this.mods[this.state.modality] = await fetchVol(`mod${this.state.modality}`);
    this._profiles();
    const c = meta.stats.wt_centroid || meta.stats.imaged_centre;
    const peak = meta.stats.peak_slices;
    this.cursor = [c[0], c[1], peak ? peak[2] : c[2]];
    this.resetView(false);
    this._buildScrub();
    this.render();
  }

  async setModality(i) {
    this.state.modality = i;
    if (!this.mods[i]) {
      this.onChange({ loading: true });
      this.mods[i] = await this.fetchVol(`mod${i}`);
      this.onChange({ loading: false });
    }
    this.render();
  }

  _profiles() {
    const { X, Y, Z } = this.dims, L = this.labels;
    const p = [new Uint32Array(X), new Uint32Array(Y), new Uint32Array(Z)];
    let i = 0;
    for (let x = 0; x < X; x++) for (let y = 0; y < Y; y++) for (let z = 0; z < Z; z++, i++) {
      if (L[i]) { p[0][x]++; p[1][y]++; p[2][z]++; }
    }
    this.profiles = p;
  }

  // ── geometry helpers ────────────────────────────────────────────────
  planeSize(plane = this.state.plane) {
    const { X, Y, Z } = this.dims;
    return plane === 'axial' ? [X, Y] : plane === 'coronal' ? [X, Z] : [Y, Z];
  }
  axisLen(plane = this.state.plane) { const { X, Y, Z } = this.dims; return [X, Y, Z][PLANES[plane].axis]; }
  slice(plane = this.state.plane) { return this.cursor[PLANES[plane].axis]; }

  voxelAt(plane, col, row, s = this.slice(plane)) {
    const { X, Y, Z } = this.dims;
    if (plane === 'axial') return [X - 1 - col, Y - 1 - row, s];
    if (plane === 'coronal') return [X - 1 - col, s, Z - 1 - row];
    return [s, Y - 1 - col, Z - 1 - row];
  }
  colRow(plane, v) {
    const { X, Y, Z } = this.dims;
    if (plane === 'axial') return [X - 1 - v[0], Y - 1 - v[1]];
    if (plane === 'coronal') return [X - 1 - v[0], Z - 1 - v[2]];
    return [Y - 1 - v[1], Z - 1 - v[2]];
  }
  index(v) { const { Y, Z } = this.dims; return (v[0] * Y + v[1]) * Z + v[2]; }

  // ── slice extraction & compositing ──────────────────────────────────
  _extract(plane, s) {
    const [w, h] = this.planeSize(plane);
    const { Y, Z } = this.dims;
    const G = new Uint8Array(w * h), Lb = new Uint8Array(w * h);
    const M = this.mods[this.state.modality], L = this.labels;
    const { X } = this.dims;
    let k = 0;
    for (let row = 0; row < h; row++) {
      for (let col = 0; col < w; col++, k++) {
        let idx;
        if (plane === 'axial') idx = ((X - 1 - col) * Y + (Y - 1 - row)) * Z + s;
        else if (plane === 'coronal') idx = ((X - 1 - col) * Y + s) * Z + (Z - 1 - row);
        else idx = (s * Y + (Y - 1 - col)) * Z + (Z - 1 - row);
        G[k] = M ? M[idx] : 0;
        Lb[k] = L[idx];
      }
    }
    return { w, h, G, L: Lb };
  }

  _paint(target, { w, h, G, L }, withOverlay) {
    if (target.width !== w || target.height !== h) { target.width = w; target.height = h; }
    const ctx = target.getContext('2d');
    const img = ctx.createImageData(w, h);
    const d = img.data;
    const { opacity, style, enabled } = this.state;
    for (let k = 0, p = 0; k < w * h; k++, p += 4) {
      let r = G[k], g = G[k], b = G[k];
      const lab = L[k];
      if (withOverlay && lab && enabled[lab]) {
        let a = opacity;
        if (style === 'outline') {
          const col = k % w, row = (k / w) | 0;
          const edge = (col === 0 || L[k - 1] !== lab) || (col === w - 1 || L[k + 1] !== lab) ||
                       (row === 0 || L[k - w] !== lab) || (row === h - 1 || L[k + w] !== lab);
          a = edge ? Math.min(1, opacity + 0.35) : 0;
        }
        if (a > 0) {
          const c = LABEL_RGB[lab];
          r = r * (1 - a) + c[0] * a; g = g * (1 - a) + c[1] * a; b = b * (1 - a) + c[2] * a;
        }
      }
      // zero-intensity voxels outside any prediction are transparent, so the surround shows through
      d[p] = r; d[p + 1] = g; d[p + 2] = b; d[p + 3] = (G[k] === 0 && !(withOverlay && lab && enabled[lab])) ? 0 : 255;
    }
    ctx.putImageData(img, 0, 0);
  }

  // ── rendering ───────────────────────────────────────────────────────
  ink() {
    return this.state.surround === 'dark'
      ? { bg: '#151C1A', text: 'rgba(247,247,242,.68)', handle: 'rgba(247,247,242,.92)' }
      : { bg: '#ECEDE6', text: 'rgba(38,51,47,.62)', handle: '#FFFFFF' };
  }

  render() {
    if (!this.labels) return;
    cancelAnimationFrame(this._raf);
    this._raf = requestAnimationFrame(() => this._draw());
  }

  _fit(canvas, w, h) {
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    const cw = Math.max(1, Math.round(rect.width * dpr)), ch = Math.max(1, Math.round(rect.height * dpr));
    if (canvas.width !== cw || canvas.height !== ch) { canvas.width = cw; canvas.height = ch; }
    const fit = Math.min(cw / w, ch / h) * 0.94;
    const scale = fit * this.state.zoom;
    const ox = cw / 2 - (w * scale) / 2 + this.state.panX * dpr;
    const oy = ch / 2 - (h * scale) / 2 + this.state.panY * dpr;
    return { cw, ch, scale, ox, oy, dpr };
  }

  _draw() {
    const plane = this.state.plane;
    const s = this.slice(plane);
    const data = this._extract(plane, s);
    const single = this.state.compare !== 'side';
    this.viewport.classList.toggle('single', single);
    this.viewport.classList.toggle('dark', this.state.surround === 'dark');
    this._paint(this.off.base, data, false);
    this._paint(this.off.comp, data, true);

    const targets = single ? ['overlay'] : ['source', 'overlay'];
    for (const key of targets) {
      const cv = this.canvases[key];
      const ctx = cv.getContext('2d');
      const f = this._fit(cv, data.w, data.h);
      this._lastFit = f;
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.fillStyle = this.ink().bg;
      ctx.fillRect(0, 0, f.cw, f.ch);
      ctx.imageSmoothingEnabled = f.scale < 6; // show true voxels only at high magnification
      ctx.imageSmoothingQuality = 'high';
      const dw = data.w * f.scale, dh = data.h * f.scale;
      if (key === 'source') {
        ctx.drawImage(this.off.base, f.ox, f.oy, dw, dh);
      } else if (this.state.compare === 'swipe') {
        ctx.drawImage(this.off.base, f.ox, f.oy, dw, dh);
        const sx = Math.round(f.cw * this.state.swipe);
        ctx.save();
        ctx.beginPath(); ctx.rect(sx, 0, f.cw - sx, f.ch); ctx.clip();
        ctx.drawImage(this.off.comp, f.ox, f.oy, dw, dh);
        ctx.restore();
        ctx.fillStyle = this.ink().handle;
        ctx.fillRect(sx - f.dpr * 0.75, 0, f.dpr * 1.5, f.ch);
        ctx.beginPath(); ctx.arc(sx, f.ch / 2, 11 * f.dpr, 0, Math.PI * 2); ctx.fill();
        ctx.fillStyle = '#244C43';
        ctx.font = `${11 * f.dpr}px "IBM Plex Mono", monospace`;
        ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
        ctx.fillText('⇆', sx, f.ch / 2 + f.dpr);
        ctx.font = `500 ${10 * f.dpr}px "IBM Plex Mono", monospace`;
        ctx.fillStyle = this.ink().text;
        ctx.textAlign = 'right'; ctx.fillText('SOURCE', sx - 14 * f.dpr, f.ch - 16 * f.dpr);
        ctx.textAlign = 'left'; ctx.fillText('PREDICTION', sx + 14 * f.dpr, f.ch - 16 * f.dpr);
      } else {
        ctx.drawImage(this.off.comp, f.ox, f.oy, dw, dh);
      }
      this._decorate(ctx, f, data, plane, this.cursor);
    }
    document.getElementById('pane-src-label').textContent = this.meta.modalities[this.state.modality].split(' ')[0];
    this.panes.overlay.querySelector('.pane-label').textContent =
      this.state.compare === 'swipe' ? 'Swipe comparison' : 'Prediction overlay';
    this._drawThumbs();
    this._updateScrub();
    this.onChange({ slice: s });
  }

  _decorate(ctx, f, data, plane, cursor) {
    const { dpr } = f;
    const L = PLANES[plane].letters;
    ctx.fillStyle = this.ink().text;
    ctx.font = `500 ${11 * dpr}px "IBM Plex Mono", monospace`;
    ctx.textBaseline = 'middle';
    ctx.textAlign = 'left'; ctx.fillText(L[0], 12 * dpr, f.ch / 2);
    ctx.textAlign = 'right'; ctx.fillText(L[1], f.cw - 12 * dpr, f.ch / 2);
    ctx.textAlign = 'center'; ctx.fillText(L[2], f.cw / 2, 36 * dpr); ctx.fillText(L[3], f.cw / 2, f.ch - 14 * dpr);

    if (this.state.crosshair) {
      const [c, r] = this.colRow(plane, cursor);
      const px = f.ox + (c + 0.5) * f.scale, py = f.oy + (r + 0.5) * f.scale;
      const gap = 8 * dpr;
      ctx.strokeStyle = 'rgba(118,175,165,.85)';
      ctx.lineWidth = dpr;
      ctx.beginPath();
      ctx.moveTo(f.ox, py); ctx.lineTo(px - gap, py); ctx.moveTo(px + gap, py); ctx.lineTo(f.ox + data.w * f.scale, py);
      ctx.moveTo(px, f.oy); ctx.lineTo(px, py - gap); ctx.moveTo(px, py + gap); ctx.lineTo(px, f.oy + data.h * f.scale);
      ctx.stroke();
    }

    // 1 cm scale bar (in-plane spacing on the resampled grid)
    const sp = plane === 'sagittal' ? this.spacing[1] : this.spacing[0];
    const len = (10 / sp) * f.scale;
    if (len > 12 * dpr) {
      const x1 = f.cw - 18 * dpr, x0 = x1 - len, y0 = f.ch - 36 * dpr;
      ctx.strokeStyle = this.ink().text; ctx.lineWidth = 1.5 * dpr;
      ctx.beginPath(); ctx.moveTo(x0, y0 - 4 * dpr); ctx.lineTo(x0, y0); ctx.lineTo(x1, y0); ctx.lineTo(x1, y0 - 4 * dpr); ctx.stroke();
      ctx.fillStyle = this.ink().text; ctx.textAlign = 'center'; ctx.font = `${10 * dpr}px "IBM Plex Mono", monospace`;
      ctx.fillText('10 mm', (x0 + x1) / 2, y0 + 10 * dpr);
    }
  }

  _drawThumbs() {
    const others = Object.keys(PLANES).filter((p) => p !== this.state.plane);
    if (!this._thumbEls) {
      this.thumbsEl.innerHTML = '';
      this._thumbEls = {};
      for (const p of Object.keys(PLANES)) {
        const d = document.createElement('button');
        d.className = 'thumb';
        d.type = 'button';
        d.innerHTML = `<canvas></canvas><span>${PLANES[p].name}</span>`;
        d.title = `Show ${PLANES[p].name.toLowerCase()} plane`;
        d.addEventListener('click', () => this.setPlane(p));
        this._thumbEls[p] = d;
      }
    }
    this.thumbsEl.replaceChildren(...others.map((p) => this._thumbEls[p]));
    const tmp = document.createElement('canvas');
    for (const p of others) {
      const cv = this._thumbEls[p].querySelector('canvas');
      const data = this._extract(p, this.slice(p));
      this._paint(tmp, data, true);
      const dpr = window.devicePixelRatio || 1;
      const size = Math.round(cv.getBoundingClientRect().width * dpr) || 120;
      cv.width = size; cv.height = size;
      const ctx = cv.getContext('2d');
      ctx.fillStyle = this.ink().bg; ctx.fillRect(0, 0, size, size);
      const sc = Math.min(size / data.w, size / data.h);
      const ox = (size - data.w * sc) / 2, oy = (size - data.h * sc) / 2;
      ctx.imageSmoothingQuality = 'high';
      ctx.drawImage(tmp, ox, oy, data.w * sc, data.h * sc);
      const [c, r] = this.colRow(p, this.cursor);
      ctx.strokeStyle = 'rgba(118,175,165,.6)'; ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(ox, oy + (r + 0.5) * sc); ctx.lineTo(ox + data.w * sc, oy + (r + 0.5) * sc);
      ctx.moveTo(ox + (c + 0.5) * sc, oy); ctx.lineTo(ox + (c + 0.5) * sc, oy + data.h * sc);
      ctx.stroke();
    }
  }

  // ── scrubber (per-slice tumor voxel profile) ────────────────────────
  _buildScrub() {
    const prof = this.profiles[PLANES[this.state.plane].axis];
    const n = prof.length;
    let max = 1;
    for (const v of prof) if (v > max) max = v;
    const H = 40;
    let d = `M0,${H}`;
    for (let i = 0; i < n; i++) d += `L${i + 0.5},${(H - (prof[i] / max) * (H - 4)).toFixed(2)}`;
    d += `L${n},${H}Z`;
    this.scrubEl.innerHTML = `<svg viewBox="0 0 ${n} ${H}" preserveAspectRatio="none" aria-hidden="true">
      <line x1="0" x2="${n}" y1="${H}" y2="${H}" stroke="#D6DACF" vector-effect="non-scaling-stroke"/>
      <path d="${d}" fill="rgba(118,175,165,.28)" stroke="#4F8A7F" stroke-width="1.2" vector-effect="non-scaling-stroke"/>
      <line class="scrub-mark" x1="0" x2="0" y1="0" y2="${H}" stroke="#244C43" stroke-width="1.5" vector-effect="non-scaling-stroke"/>
    </svg>`;
    this._scrubMark = this.scrubEl.querySelector('.scrub-mark');
    this.range.max = String(n - 1);
    // the profile is drawn with axis index increasing left→right
  }
  _updateScrub() {
    const s = this.slice();
    if (this._scrubMark) { this._scrubMark.setAttribute('x1', s + 0.5); this._scrubMark.setAttribute('x2', s + 0.5); }
    this.range.value = String(s);
  }

  // ── state changes ───────────────────────────────────────────────────
  setSlice(s) {
    const ax = PLANES[this.state.plane].axis;
    this.cursor[ax] = Math.max(0, Math.min(this.axisLen() - 1, Math.round(s)));
    this.render();
  }
  step(d) { this.setSlice(this.slice() + d); }
  setPlane(p) {
    if (!PLANES[p] || p === this.state.plane) return;
    this.state.plane = p;
    this.resetView(false);
    this._buildScrub();
    this.render();
    this.onChange({ plane: p });
  }
  set(key, value) { this.state[key] = value; this.render(); }
  toggleLabel(v) { this.state.enabled[v] = !this.state.enabled[v]; this.render(); return this.state.enabled[v]; }
  zoomBy(f, around) {
    const z0 = this.state.zoom, z1 = Math.max(MIN_ZOOM, Math.min(MAX_ZOOM, z0 * f));
    if (around) {
      const { px, py, cx, cy } = around;
      this.state.panX = (px - cx) - (px - cx - this.state.panX) * (z1 / z0);
      this.state.panY = (py - cy) - (py - cy - this.state.panY) * (z1 / z0);
    } else {
      this.state.panX *= z1 / z0; this.state.panY *= z1 / z0;
    }
    this.state.zoom = z1;
    this.render();
    this.onChange({ zoom: z1 });
  }
  resetView(redraw = true) {
    Object.assign(this.state, { zoom: 1, panX: 0, panY: 0 });
    if (redraw) this.render();
    this.onChange({ zoom: 1 });
  }

  describe(v) {
    if (!v || !this.labels) return null;
    const i = this.index(v);
    const M = this.mods[this.state.modality];
    return {
      voxel: v, label: this.labels[i], labelName: LABEL_NAME[this.labels[i]] || '—',
      display: M ? M[i] : null, modality: this.meta.modalities[this.state.modality],
    };
  }

  // ── pointer & keyboard ──────────────────────────────────────────────
  _eventVoxel(ev, canvas) {
    const f = this._lastFit; if (!f) return null;
    const r = canvas.getBoundingClientRect();
    const [w, h] = this.planeSize();
    const col = Math.floor(((ev.clientX - r.left) * f.dpr - f.ox) / f.scale);
    const row = Math.floor(((ev.clientY - r.top) * f.dpr - f.oy) / f.scale);
    if (col < 0 || row < 0 || col >= w || row >= h) return null;
    return this.voxelAt(this.state.plane, col, row);
  }

  _bind() {
    for (const [key, pane] of Object.entries(this.panes)) {
      const canvas = this.canvases[key];
      let down = null;
      pane.addEventListener('pointerdown', (ev) => {
        if (!this.labels) return;
        pane.setPointerCapture(ev.pointerId);
        const r = canvas.getBoundingClientRect();
        const nearSwipe = key === 'overlay' && this.state.compare === 'swipe' &&
          Math.abs(ev.clientX - r.left - r.width * this.state.swipe) < 16;
        down = { x: ev.clientX, y: ev.clientY, panX: this.state.panX, panY: this.state.panY, moved: false, swipe: nearSwipe };
      });
      pane.addEventListener('pointermove', (ev) => {
        if (!this.labels) return;
        if (down) {
          const dx = ev.clientX - down.x, dy = ev.clientY - down.y;
          if (down.swipe) {
            const r = canvas.getBoundingClientRect();
            this.state.swipe = Math.max(0.02, Math.min(0.98, (ev.clientX - r.left) / r.width));
            this.render(); return;
          }
          if (!down.moved && Math.hypot(dx, dy) > 3) { down.moved = true; pane.classList.add('is-panning'); }
          if (down.moved) { this.state.panX = down.panX + dx; this.state.panY = down.panY + dy; this.render(); }
          return;
        }
        this.hover = this._eventVoxel(ev, canvas);
        this.onChange({ hover: this.hover });
      });
      const end = (ev) => {
        if (!down) return;
        pane.classList.remove('is-panning');
        if (!down.moved && !down.swipe) {
          const v = this._eventVoxel(ev, canvas);
          if (v) { this.cursor = v; this.render(); this.onChange({ cursor: v }); }
        }
        down = null;
      };
      pane.addEventListener('pointerup', end);
      pane.addEventListener('pointercancel', () => { down = null; pane.classList.remove('is-panning'); });
      pane.addEventListener('pointerleave', () => { if (!down) { this.hover = null; this.onChange({ hover: null }); } });
      pane.addEventListener('wheel', (ev) => {
        if (!this.labels) return;
        ev.preventDefault();
        if (ev.ctrlKey || ev.metaKey) {
          const r = canvas.getBoundingClientRect();
          this.zoomBy(ev.deltaY < 0 ? 1.15 : 1 / 1.15,
            { px: ev.clientX - r.left, py: ev.clientY - r.top, cx: r.width / 2, cy: r.height / 2 });
        } else {
          this.step(ev.deltaY < 0 ? 1 : -1);
        }
      }, { passive: false });
      pane.addEventListener('dblclick', () => this.resetView());
    }

    const scrubTo = (ev) => {
      const r = this.scrubEl.getBoundingClientRect();
      this.setSlice(((ev.clientX - r.left) / r.width) * this.axisLen() - 0.5);
    };
    let scrubbing = false;
    this.scrubEl.addEventListener('pointerdown', (ev) => { scrubbing = true; this.scrubEl.setPointerCapture(ev.pointerId); scrubTo(ev); });
    this.scrubEl.addEventListener('pointermove', (ev) => { if (scrubbing) scrubTo(ev); });
    this.scrubEl.addEventListener('pointerup', () => { scrubbing = false; });
    this.range.addEventListener('input', () => this.setSlice(Number(this.range.value)));
  }

  handleKey(ev) {
    if (!this.labels) return false;
    const k = ev.key;
    if (k === 'ArrowUp' || k === 'PageUp') this.step(k === 'PageUp' ? 10 : 1);
    else if (k === 'ArrowDown' || k === 'PageDown') this.step(k === 'PageDown' ? -10 : -1);
    else if (k === '+' || k === '=') this.zoomBy(1.25);
    else if (k === '-' || k === '_') this.zoomBy(1 / 1.25);
    else if (k === '0') this.resetView();
    else if (k === '1') this.setPlane('axial');
    else if (k === '2') this.setPlane('coronal');
    else if (k === '3') this.setPlane('sagittal');
    else return false;
    return true;
  }
}
