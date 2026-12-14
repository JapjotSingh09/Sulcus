import { readNiftiHeader } from './nifti.js';
import { SliceViewer, PLANES } from './viewer.js';
import { stackedComposition, axialProfile, timingBar, fmt, CLASS_COLOURS } from './charts.js';

const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const fmtInt = (v) => Number(v).toLocaleString('en-GB');
const fmtBytes = (b) => (b > 1e9 ? `${fmt(b / 1e9, 2)} GB` : b > 1e6 ? `${fmt(b / 1e6, 1)} MB` : `${fmt(b / 1e3, 0)} kB`);
const fmtDate = (iso) => iso ? new Date(iso).toLocaleString('en-GB', { day: 'numeric', month: 'short', year: 'numeric', hour: '2-digit', minute: '2-digit' }) : '';

const state = { status: null, runs: [], metaCache: new Map(), volCache: new Map(), route: null };

function toast(msg, ms = 3200) {
  const t = $('#toast');
  t.textContent = msg;
  t.classList.add('is-on');
  clearTimeout(toast._t);
  toast._t = setTimeout(() => t.classList.remove('is-on'), ms);
}

async function api(path, opts) {
  const r = await fetch(path, opts);
  if (!r.ok) {
    let detail = `${r.status} ${r.statusText}`;
    try { const j = await r.json(); if (j.detail) detail = typeof j.detail === 'string' ? j.detail : JSON.stringify(j.detail); } catch {}
    throw new Error(detail);
  }
  return r.json();
}

async function getMeta(id) {
  if (!state.metaCache.has(id)) state.metaCache.set(id, await api(`/api/runs/${id}`));
  return state.metaCache.get(id);
}

async function getVolume(id, name) {
  const key = `${id}/${name}`;
  if (!state.volCache.has(key)) {
    state.volCache.set(key, fetch(`/api/runs/${id}/volume/${name}`).then(async (r) => {
      if (!r.ok) throw new Error(`Could not load ${name} (${r.status})`);
      return new Uint8Array(await r.arrayBuffer());
    }));
  }
  return state.volCache.get(key);
}

// ═════════════════════════════════ status ═══════════════════════════════
async function refreshStatus() {
  const pill = $('#nav-status');
  try {
    const s = await api('/api/status');
    state.status = s;
    const m = s.model;
    pill.className = `nav-status ${m.mode === 'trained' ? 'ok' : 'demo'}${m.busy || s.active_jobs ? ' busy' : ''}`;
    $('.nav-status-text', pill).textContent =
      `${m.mode === 'trained' ? 'Trained checkpoint' : 'Demo mode'} · ${m.device === 'cuda' ? 'GPU' : 'CPU'}${s.active_jobs ? ' · running' : ''}`;
    $('#demo-banner').hidden = m.mode === 'trained';
    $('[data-status="parameters"]').textContent = `${fmt(m.parameters / 1e6, 2)} M`;
    $('[data-status="roi"]').textContent = `${m.roi_size.join(' × ')} voxels`;
    $('[data-status="device"]').textContent = m.device === 'cuda' ? m.device_name.replace('NVIDIA ', '') : 'CPU';
    renderStatusTable(s);
  } catch (e) {
    pill.className = 'nav-status err';
    $('.nav-status-text', pill).textContent = 'Server unreachable';
  }
}

function renderStatusTable(s) {
  const m = s.model, sys = s.system, tr = m.training_record;
  const rows = [
    ['Weights', m.weights_loaded ? '<span class="pill-ok">Trained checkpoint loaded</span>' : '<span class="pill-warn">Not found — demo mode (untrained)</span>'],
    ['Checkpoint', `<code>${esc(m.checkpoint)}</code>${m.checkpoint_size_mb ? ` · ${m.checkpoint_size_mb} MB` : ''}`],
  ];
  if (tr && tr.epoch != null) rows.push(['Checkpoint epoch', tr.epoch]);
  rows.push(
    ['Architecture', `${esc(m.architecture)}`],
    ['Parameters', fmtInt(m.parameters)],
    ['Device', m.device === 'cuda' ? `${esc(m.device_name)} (CUDA)` : 'CPU'],
  );
  if (sys.gpu_memory_total_gb) rows.push(['GPU memory free', `${sys.gpu_memory_free_gb} / ${sys.gpu_memory_total_gb} GB`]);
  rows.push(
    ['Sliding window', `${m.roi_size[0]}³ voxels · overlap ${m.overlap}`],
    ['Software', `PyTorch ${esc(m.torch)} · MONAI ${esc(m.monai || '—')} · Python ${esc(sys.python)}`],
    ['Pipeline state', m.busy || s.active_jobs ? 'Processing a study' : 'Idle'],
  );
  $('#status-table').innerHTML = `<tbody>${rows.map(([k, v]) => `<tr><td>${k}</td><td>${v}</td></tr>`).join('')}</tbody>`;
}

async function refreshRuns() {
  try { state.runs = await api('/api/runs'); } catch { state.runs = []; }
  const list = $('#recent-list');
  if (!state.runs.length) {
    list.innerHTML = '<p class="recent-empty">No analyses are stored yet. Results are kept locally in <code>outputs/web_runs/</code> after each run.</p>';
    return;
  }
  list.innerHTML = state.runs.slice(0, 6).map((r) => `
    <a class="recent-item" href="#/workspace/${r.id}">
      <span><span class="ri-name">${esc(r.label)}</span> ${r.mode === 'demo' ? '<span class="badge demo">demo</span>' : ''}
        <span class="ri-meta" style="display:block">${fmtDate(r.created)} · ${r.layout === '4x3d' ? 'four 3D volumes' : '4D volume'}</span></span>
      <span class="ri-vol">${r.wt_volume_ml != null ? `WT ${fmt(r.wt_volume_ml, 1)} mL` : ''}</span>
      <span class="ri-vol muted">${r.total_s != null ? `${fmt(r.total_s, 1)} s` : ''}</span>
    </a>`).join('');
}

// ═════════════════════════════════ router ═══════════════════════════════
const PAGES = ['home', 'analyze', 'workspace', 'results', 'about'];

function parseHash() {
  const parts = location.hash.replace(/^#\/?/, '').split('/').filter(Boolean);
  const page = PAGES.includes(parts[0]) ? parts[0] : 'home';
  return { page, id: parts[1] || null };
}

async function route() {
  const { page, id } = parseHash();
  const prev = state.route;
  state.route = { page, id };
  for (const sec of $$('.page')) {
    const on = sec.dataset.page === page;
    if (on && sec.hidden) { sec.hidden = false; sec.classList.remove('is-entering'); void sec.offsetWidth; sec.classList.add('is-entering'); }
    else if (!on) sec.hidden = true;
  }
  $$('.nav-links a').forEach((a) => a.classList.toggle('is-active', a.dataset.route === page));
  $('.nav-links').classList.remove('is-open');
  if (!prev || prev.page !== page) window.scrollTo({ top: 0, behavior: 'instant' in window ? 'instant' : 'auto' });

  if (page === 'home') { refreshRuns(); }
  if (page === 'workspace' || page === 'results') {
    let runId = id;
    if (!runId) {
      if (!state.runs.length) await refreshRuns();
      runId = state.lastRunId || state.runs[0]?.id;
      if (runId) { history.replaceState(null, '', `#/${page}/${runId}`); state.route.id = runId; }
    }
    if (page === 'workspace') await showWorkspace(runId);
    else await showResults(runId);
  }
  observeReveals();
}

let revealObs;
function observeReveals() {
  revealObs ??= new IntersectionObserver((entries) => {
    for (const e of entries) if (e.isIntersecting) { e.target.classList.add('is-in'); revealObs.unobserve(e.target); }
  }, { rootMargin: '0px 0px -8% 0px' });
  $$('.reveal:not(.is-in)').forEach((n) => revealObs.observe(n));
}

// ═════════════════════════════════ analyze ══════════════════════════════
const SLOTS = [
  { key: 'flair', label: 'FLAIR', re: /flair/i },
  { key: 't1', label: 'T1w', re: /t1(?!c|gd|ce|_?gd|_?ce|_?c\b|.?post|.?contrast)/i },
  { key: 't1gd', label: 'T1gd', re: /t1.?(ce|gd|c\b|post|contrast)|t1c/i },
  { key: 't2', label: 'T2w', re: /t2(?!.?flair)/i },
];
const up = { layout: '4d', single: null, slots: { flair: null, t1: null, t1gd: null, t2: null }, busy: false };

function isNifti(name) { return /\.nii(\.gz)?$/i.test(name); }

async function describeFile(file) {
  const entry = { file, header: null, status: 'wait', msg: '' };
  if (!isNifti(file.name)) { entry.status = 'bad'; entry.msg = 'Not a .nii or .nii.gz file.'; return entry; }
  try {
    entry.header = await readNiftiHeader(file);
    if (!entry.header) { entry.status = 'wait'; entry.msg = 'Header preview unavailable in this browser; the server will validate it.'; }
  } catch (e) { entry.status = 'bad'; entry.msg = e.message; }
  return entry;
}

function validateEntries() {
  if (up.layout === '4d') {
    const e = up.single;
    if (e && e.header) {
      const sh = e.header.shape;
      if (sh.length === 4 && sh[3] === 4) { e.status = 'ok'; e.msg = ''; }
      else if (sh.length === 3 || (sh.length === 4 && sh[3] === 1)) { e.status = 'bad'; e.msg = 'This is a single 3D volume. Switch to “Four 3D volumes”, or upload a stacked 4-channel file.'; }
      else { e.status = 'bad'; e.msg = `Shape ${sh.join(' × ')}: the 4th dimension must hold exactly 4 channels (FLAIR, T1w, T1gd, T2w).`; }
    }
    return;
  }
  const entries = SLOTS.map((s) => up.slots[s.key]).filter(Boolean);
  let ref = null;
  for (const s of SLOTS) {
    const e = up.slots[s.key];
    if (!e || !e.header) continue;
    let sh = e.header.shape.slice();
    if (sh.length === 4 && sh[3] === 1) sh = sh.slice(0, 3);
    if (sh.length !== 3) { e.status = 'bad'; e.msg = `Shape ${e.header.shape.join(' × ')}: each sequence must be a 3D volume.`; continue; }
    ref ??= sh;
    if (sh.join() !== ref.join()) { e.status = 'bad'; e.msg = `Shape ${sh.join(' × ')} differs from ${ref.join(' × ')}; all sequences must share one voxel grid.`; continue; }
    e.status = 'ok'; e.msg = '';
  }
  return entries;
}

function headerLine(e) {
  if (!e.header) return `${fmtBytes(e.file.size)}`;
  const h = e.header;
  const sp = h.spacing.map((v) => fmt(v, 2)).join(' × ');
  return `${h.shape.join(' × ')} · ${sp} mm · ${h.version} · ${fmtBytes(e.file.size)}`;
}

function chip(e) {
  const map = { ok: ['ok', 'Ready'], bad: ['bad', 'Problem'], wait: ['wait', 'Server check'] };
  const [cls, txt] = map[e.status];
  return `<span class="status-chip ${cls}">${txt}</span>`;
}

function renderFiles() {
  const table = $('#file-table');
  const drop = $('#drop');
  drop.classList.toggle('compact', up.layout === '4x3d' || Boolean(up.single));
  $('#drop-title').textContent = up.layout === '4d'
    ? (up.single ? 'Replace the 4D volume' : 'Drop a 4D NIfTI volume here')
    : 'Drop the four sequence files here';
  $('#file-input').multiple = up.layout === '4x3d';

  if (up.layout === '4d') {
    const e = up.single;
    table.innerHTML = e ? `
      <div class="file-row">
        <span class="slot">4D · 4 ch</span>
        <div><div class="fname">${esc(e.file.name)}</div><div class="fmeta">${headerLine(e)}</div>${e.msg ? `<div class="fmsg">${esc(e.msg)}</div>` : ''}</div>
        <div class="row-actions">${chip(e)}<button class="row-x" data-remove="single" aria-label="Remove file">×</button></div>
      </div>` : '';
  } else {
    table.innerHTML = SLOTS.map((s) => {
      const e = up.slots[s.key];
      if (!e) return `
        <div class="file-row slot-empty" data-slot-browse="${s.key}" tabindex="0" role="button" aria-label="Choose ${s.label} file">
          <span class="slot">${s.label}</span><div><div class="fname">Drop or choose the ${s.label} volume</div></div><span class="status-chip wait">Missing</span>
        </div>`;
      const options = SLOTS.map((o) => `<option value="${o.key}" ${o.key === s.key ? 'selected' : ''}>${o.label}</option>`).join('');
      return `
        <div class="file-row" data-slot="${s.key}">
          <span class="slot">${s.label}</span>
          <div><div class="fname">${esc(e.file.name)}</div><div class="fmeta">${headerLine(e)}</div>${e.msg ? `<div class="fmsg">${esc(e.msg)}</div>` : ''}</div>
          <div class="row-actions"><select data-reassign="${s.key}" aria-label="Sequence for ${esc(e.file.name)}">${options}</select>${chip(e)}<button class="row-x" data-remove="${s.key}" aria-label="Remove file">×</button></div>
        </div>`;
    }).join('');
  }
  updateAnalyzeButton();
}

function updateAnalyzeButton() {
  const btn = $('#analyze-btn'), hint = $('#analyze-hint');
  let ready = false, msg = '';
  if (up.layout === '4d') {
    const e = up.single;
    ready = Boolean(e) && e.status !== 'bad';
    msg = !e ? 'Add a 4D volume to continue.' : e.status === 'bad' ? 'Resolve the problem above to continue.' : 'Ready. Processing usually takes a few seconds on a GPU.';
  } else {
    const entries = SLOTS.map((s) => up.slots[s.key]);
    const missing = SLOTS.filter((s, i) => !entries[i]).map((s) => s.label);
    const bad = entries.some((e) => e && e.status === 'bad');
    ready = !missing.length && !bad;
    msg = missing.length ? `Missing: ${missing.join(', ')}.` : bad ? 'Resolve the problems above to continue.' : 'Ready. The four volumes will be stacked in channel order and processed.';
  }
  btn.disabled = !ready || up.busy;
  hint.textContent = up.busy ? 'Processing…' : msg;
  $('#clear-btn').hidden = up.busy || !(up.single || Object.values(up.slots).some(Boolean));
}

async function addFiles(fileList, targetSlot = null) {
  const files = [...fileList];
  if (!files.length || up.busy) return;
  $('#error-panel').hidden = true;
  if (up.layout === '4d') {
    if (files.length > 1) {
      if (files.length === 4) { setLayout('4x3d'); return addFiles(files); }
      toast('Single 4D mode takes one file. Switch to “Four 3D volumes” for separate sequences.');
    }
    up.single = await describeFile(files[0]);
  } else {
    if (targetSlot) {
      up.slots[targetSlot] = await describeFile(files[0]);
    } else {
      const pending = [];
      for (const f of files) {
        const s = SLOTS.find((s) => s.re.test(f.name.replace(/\.nii(\.gz)?$/i, '')) && !up.slots[s.key] && !pending.some((p) => p.slot === s.key));
        pending.push({ f, slot: s ? s.key : null });
      }
      for (const p of pending) {
        p.slot ??= SLOTS.find((s) => !up.slots[s.key] && !pending.some((q) => q.slot === s.key))?.key;
        if (p.slot) up.slots[p.slot] = await describeFile(p.f);
      }
      if (pending.some((p) => !p.slot)) toast('More than four files were dropped; extra files were ignored.');
    }
  }
  validateEntries();
  renderFiles();
}

function setLayout(layout) {
  if (up.busy) return;
  up.layout = layout;
  $$('[data-layout]').forEach((b) => { const on = b.dataset.layout === layout; b.classList.toggle('is-active', on); b.setAttribute('aria-selected', on); });
  $('#error-panel').hidden = true;
  renderFiles();
}

function initAnalyze() {
  const drop = $('#drop'), input = $('#file-input');
  let slotTarget = null;
  $$('[data-layout]').forEach((b) => b.addEventListener('click', () => setLayout(b.dataset.layout)));
  drop.addEventListener('click', () => { slotTarget = null; input.click(); });
  drop.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); slotTarget = null; input.click(); } });
  input.addEventListener('change', () => { addFiles(input.files, slotTarget); input.value = ''; });
  for (const ev of ['dragenter', 'dragover']) drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add('is-over'); });
  for (const ev of ['dragleave', 'drop']) drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove('is-over'); });
  drop.addEventListener('drop', (e) => addFiles(e.dataTransfer.files));

  const table = $('#file-table');
  table.addEventListener('click', (e) => {
    const rm = e.target.closest('[data-remove]');
    if (rm) { if (rm.dataset.remove === 'single') up.single = null; else up.slots[rm.dataset.remove] = null; validateEntries(); renderFiles(); return; }
    const br = e.target.closest('[data-slot-browse]');
    if (br) { slotTarget = br.dataset.slotBrowse; input.multiple = false; input.click(); }
  });
  table.addEventListener('keydown', (e) => {
    const br = e.target.closest('[data-slot-browse]');
    if (br && (e.key === 'Enter' || e.key === ' ')) { e.preventDefault(); slotTarget = br.dataset.slotBrowse; input.click(); }
  });
  table.addEventListener('change', (e) => {
    const sel = e.target.closest('[data-reassign]');
    if (!sel) return;
    const from = sel.dataset.reassign, to = sel.value;
    [up.slots[from], up.slots[to]] = [up.slots[to], up.slots[from]];
    validateEntries(); renderFiles();
  });
  table.addEventListener('dragover', (e) => { const r = e.target.closest('[data-slot-browse]'); if (r) { e.preventDefault(); r.classList.add('is-over'); } });
  table.addEventListener('dragleave', (e) => e.target.closest('[data-slot-browse]')?.classList.remove('is-over'));
  table.addEventListener('drop', (e) => {
    const r = e.target.closest('[data-slot-browse]');
    if (r) { e.preventDefault(); addFiles(e.dataTransfer.files, r.dataset.slotBrowse); }
  });

  $('#clear-btn').addEventListener('click', () => {
    up.single = null; up.slots = { flair: null, t1: null, t1gd: null, t2: null };
    $('#error-panel').hidden = true; $('#progress-panel').hidden = true; renderFiles();
  });
  $('#analyze-btn').addEventListener('click', submitAnalysis);
  renderFiles();
}

const STAGE_ORDER = ['upload', 'queued', 'preprocess', 'inference', 'analysis'];
const STAGE_TEXT = { upload: 'Uploading', queued: 'Waiting for the GPU', preprocess: 'Loading, reorienting and resampling', inference: 'Sliding-window inference', analysis: 'Measuring regions and building surfaces' };
const STAGE_SPAN = { upload: [0, 0.15], queued: [0.15, 0.17], preprocess: [0.17, 0.3], inference: [0.3, 0.86], analysis: [0.86, 1] };

function setProgress(stage, frac, message) {
  const [a, b] = STAGE_SPAN[stage] || [0, 1];
  $('#progress-fill').style.width = `${((a + (b - a) * Math.max(0, Math.min(1, frac))) * 100).toFixed(1)}%`;
  $('#progress-label').textContent = message || STAGE_TEXT[stage] || stage;
  const idx = STAGE_ORDER.indexOf(stage);
  $$('#stage-list li').forEach((li) => {
    const i = STAGE_ORDER.indexOf(li.dataset.stage);
    li.classList.toggle('is-done', i < idx);
    li.classList.toggle('is-active', i === idx);
  });
}

function submitAnalysis() {
  if (up.busy) return;
  const fd = new FormData();
  if (up.layout === '4d') fd.append('files', up.single.file, up.single.file.name);
  else for (const s of SLOTS) { fd.append('files', up.slots[s.key].file, up.slots[s.key].file.name); fd.append('slots', s.key); }

  up.busy = true;
  updateAnalyzeButton();
  $('#error-panel').hidden = true;
  $('#progress-panel').hidden = false;
  const t0 = performance.now();
  const timer = setInterval(() => { $('#progress-time').textContent = `${fmt((performance.now() - t0) / 1000, 1)} s`; }, 100);
  setProgress('upload', 0);

  const fail = (msg) => {
    clearInterval(timer);
    up.busy = false;
    $('#progress-panel').hidden = true;
    $('#error-text').textContent = msg;
    $('#error-panel').hidden = false;
    updateAnalyzeButton();
    refreshStatus();
  };

  const xhr = new XMLHttpRequest();
  xhr.open('POST', '/api/analyze');
  xhr.upload.onprogress = (e) => { if (e.lengthComputable) setProgress('upload', e.loaded / e.total, `Uploading · ${fmtBytes(e.loaded)} of ${fmtBytes(e.total)}`); };
  xhr.upload.onload = () => setProgress('upload', 1, 'Validating headers and voxel grids');
  xhr.onerror = () => fail('The upload failed. Check that the server is still running.');
  xhr.onload = () => {
    let body = {};
    try { body = JSON.parse(xhr.responseText); } catch {}
    if (xhr.status !== 200) return fail(body.detail || `Server responded ${xhr.status}.`);
    refreshStatus();
    poll(body.job_id);
  };
  xhr.send(fd);

  const poll = async (jobId) => {
    try {
      const j = await api(`/api/jobs/${jobId}`);
      if (j.stage === 'error') return fail(j.error || 'Unknown error.');
      if (j.stage === 'done') {
        clearInterval(timer);
        setProgress('analysis', 1, 'Complete');
        $$('#stage-list li').forEach((li) => { li.classList.add('is-done'); li.classList.remove('is-active'); });
        up.busy = false;
        state.lastRunId = j.run_id;
        await refreshRuns();
        refreshStatus();
        toast('Analysis complete. Opening the workspace.');
        setTimeout(() => { location.hash = `#/workspace/${j.run_id}`; $('#progress-panel').hidden = true; updateAnalyzeButton(); }, 650);
        return;
      }
      setProgress(j.stage, j.progress, j.stage === 'inference' && j.message ? `Sliding-window inference · ${j.message.replace('Sliding window ', 'window ')}` : null);
      setTimeout(() => poll(jobId), 350);
    } catch (e) { fail(e.message); }
  };
}

// ═════════════════════════════════ workspace ════════════════════════════
let viewer = null, surface = null, surfaceModule = null;

function modeBadge(el, mode) {
  el.className = `badge ${mode}`;
  el.textContent = mode === 'trained' ? 'Trained model' : 'Demo · untrained';
}

async function showWorkspace(runId) {
  $('#ws-empty').hidden = Boolean(runId);
  $('#ws').hidden = !runId;
  if (!runId) return;
  let meta;
  try { meta = await getMeta(runId); } catch (e) { $('#ws').hidden = true; $('#ws-empty').hidden = false; toast(`Analysis not found: ${e.message}`); return; }
  if (viewer && viewer.runId === runId) { viewer.render(); return; }

  $('#ws-label').textContent = meta.label;
  modeBadge($('#ws-mode'), meta.mode);
  const st = meta.stats;
  $('#ws-sub').textContent = `${fmtDate(meta.created)} · grid ${st.grid_shape.join(' × ')} at ${st.spacing_mm.map((v) => fmt(v, 1)).join(' × ')} mm · processed in ${fmt(meta.timings.total_s, 1)} s`;
  $('#ws-download').href = `/api/runs/${runId}/segmentation.nii.gz`;
  $('#ws-results').href = `#/results/${runId}`;

  // modality chips
  $('#modality-chips').innerHTML = meta.modalities.map((m, i) =>
    `<button class="chip ${i === 0 ? 'is-active' : ''}" data-mod="${i}" title="${esc(m)}">${esc(m.split(' ')[0])}</button>`).join('');

  // legend
  $('#legend').innerHTML = st.classes.map((c) => `
    <li data-label="${c.value}" role="switch" aria-checked="true" tabindex="0">
      <i class="sw" style="background:${CLASS_COLOURS[c.key]}"></i>
      <span class="lg-name">${esc(c.name)}<span class="lg-sub">label ${c.value} · ${esc(c.note)}</span></span>
      <span class="lg-vol">${fmt(c.volume_ml, 1)} mL</span>
    </li>`).join('');

  const loading = $('#viewport-loading');
  loading.classList.remove('is-hidden');
  $('#viewport-loading-text').textContent = 'Loading volume and segmentation…';

  if (!viewer) {
    viewer = new SliceViewer({
      viewport: $('#viewport'), srcPane: $('[data-pane="source"]'), ovlPane: $('[data-pane="overlay"]'),
      thumbs: $('#thumbs'), scrub: $('#scrub-chart'), range: $('#slice-range'), onChange: onViewerChange,
    });
    bindWorkspaceControls();
  }
  // restore defaults per run
  $$('#legend li').forEach((li) => li.classList.remove('is-off'));
  viewer.state.enabled = { 1: true, 2: true, 4: true };
  viewer.state.modality = 0;
  try {
    await viewer.load(runId, meta, (name) => getVolume(runId, name));
    loading.classList.add('is-hidden');
  } catch (e) {
    $('#viewport-loading-text').textContent = `Could not load volumes: ${e.message}`;
  }
  loadSurfaces(runId, meta);
}

function onViewerChange(ev) {
  if (!viewer) return;
  if ('zoom' in ev) $('#zoom-readout').textContent = `${Math.round(viewer.state.zoom * 100)}%`;
  if ('plane' in ev || 'slice' in ev) {
    const p = viewer.state.plane;
    $$('#plane-tabs button').forEach((b) => b.classList.toggle('is-active', b.dataset.plane === p));
    $('#slice-axis').textContent = PLANES[p].name;
    $('#slice-num').textContent = viewer.slice();
    $('#slice-max').textContent = viewer.axisLen() - 1;
  }
  if ('loading' in ev) {
    $('#viewport-loading').classList.toggle('is-hidden', !ev.loading);
    $('#viewport-loading-text').textContent = 'Loading sequence…';
  }
  const d = viewer.describe(viewer.hover || viewer.cursor);
  if (d) {
    const sp = viewer.spacing;
    $('#readout').innerHTML = `
      <dt>${viewer.hover ? 'Hover' : 'Cursor'} voxel</dt><dd>${d.voxel.join(', ')}</dd>
      <dt>Position</dt><dd>${d.voxel.map((v, i) => fmt(v * sp[i], 0)).join(', ')} mm</dd>
      <dt>Prediction</dt><dd style="font-family:var(--f-body);font-size:12.5px">${esc(d.labelName)}</dd>
      <dt>${esc(d.modality.split(' ')[0])} display</dt><dd>${d.display ?? '—'} / 255</dd>`;
  }
}

function bindWorkspaceControls() {
  $('#plane-tabs').addEventListener('click', (e) => { const b = e.target.closest('[data-plane]'); if (b) viewer.setPlane(b.dataset.plane); });
  $('#compare-tabs').addEventListener('click', (e) => {
    const b = e.target.closest('[data-compare]'); if (!b) return;
    $$('#compare-tabs button').forEach((x) => x.classList.toggle('is-active', x === b));
    viewer.set('compare', b.dataset.compare);
  });
  $('#style-tabs').addEventListener('click', (e) => {
    const b = e.target.closest('[data-style]'); if (!b) return;
    $$('#style-tabs button').forEach((x) => x.classList.toggle('is-active', x === b));
    viewer.set('style', b.dataset.style);
  });
  $$('[data-zoom]').forEach((b) => b.addEventListener('click', () => {
    const z = b.dataset.zoom;
    if (z === 'in') viewer.zoomBy(1.25); else if (z === 'out') viewer.zoomBy(1 / 1.25); else viewer.resetView();
  }));
  $('#opacity').addEventListener('input', (e) => { $('#opacity-val').textContent = `${e.target.value}%`; viewer.set('opacity', e.target.value / 100); });
  $('#crosshair-toggle').addEventListener('change', (e) => viewer.set('crosshair', e.target.checked));
  $('#surround-toggle').addEventListener('change', (e) => viewer.set('surround', e.target.checked ? 'dark' : 'light'));
  $('#modality-chips').addEventListener('click', (e) => {
    const b = e.target.closest('[data-mod]'); if (!b) return;
    $$('#modality-chips .chip').forEach((x) => x.classList.toggle('is-active', x === b));
    viewer.setModality(Number(b.dataset.mod)).catch((err) => toast(err.message));
  });
  const toggleLegend = (li) => {
    const on = viewer.toggleLabel(Number(li.dataset.label));
    li.classList.toggle('is-off', !on); li.setAttribute('aria-checked', on);
  };
  $('#legend').addEventListener('click', (e) => { const li = e.target.closest('li[data-label]'); if (li) toggleLegend(li); });
  $('#legend').addEventListener('keydown', (e) => { const li = e.target.closest('li[data-label]'); if (li && (e.key === 'Enter' || e.key === ' ')) { e.preventDefault(); toggleLegend(li); } });
  document.addEventListener('keydown', (e) => {
    if (state.route?.page !== 'workspace' || !viewer) return;
    if (e.target.closest('input, select, textarea') && e.target.type !== 'range') return;
    if (e.target.type === 'range' && e.target.id === 'slice-range') return;
    if (viewer.handleKey(e)) e.preventDefault();
  });
}

async function loadSurfaces(runId, meta) {
  const box = $('#surface-canvas'), loading = $('#surface-loading');
  loading.classList.remove('is-hidden');
  try {
    surfaceModule ??= await import('./surface3d.js');
    surface ??= new surfaceModule.SurfaceView(box);
    const data = await (await fetch(`/api/runs/${runId}/meshes`)).json();
    if (state.route?.id !== runId) return;
    surface.setData(data);
    const items = [['ET', 'Enhancing tumor', CLASS_COLOURS.enhancing, data.regions.ET], ['TC', 'Tumor core', CLASS_COLOURS.core, data.regions.TC],
      ['WT', 'Whole tumor', CLASS_COLOURS.edema, data.regions.WT], ['brain', 'Imaged volume boundary', '#C9CFC3', data.brain]];
    $('#surface-toggles').innerHTML = items.map(([k, name, col, s]) => `
      <li><label><input type="checkbox" data-surf="${k}" ${s ? 'checked' : 'disabled'}><i class="sw" style="background:${col}"></i>${name}
        <span class="tri">${s ? `${fmtInt(s.triangles)} tri` : 'not predicted'}</span></label></li>`).join('');
    $('#surface-stats').textContent = meta.stats.empty
      ? 'No tumor voxels were predicted for this volume, so only the imaged-volume boundary is shown.'
      : `Bounding extent of predicted WT: ${meta.stats.wt_bbox.extent_mm.map((v) => fmt(v, 0)).join(' × ')} mm (R–L × A–P × S–I).`;
    loading.classList.add('is-hidden');
  } catch (e) {
    loading.innerHTML = `<span>3D view unavailable: ${esc(e.message)}. The slice viewer above is unaffected.</span>`;
  }
}

function initSurfaceControls() {
  $('#surface-toggles').addEventListener('change', (e) => { const c = e.target.closest('[data-surf]'); if (c && surface) surface.setVisible(c.dataset.surf, c.checked); });
  $('#surface-reset').addEventListener('click', () => surface?.resetCamera());
}

// ═════════════════════════════════ results ══════════════════════════════
async function showResults(runId) {
  $('#res-empty').hidden = Boolean(runId);
  $('#res').hidden = !runId;
  if (!runId) return;
  let meta;
  try { meta = await getMeta(runId); } catch (e) { $('#res').hidden = true; $('#res-empty').hidden = false; return; }
  const st = meta.stats, t = meta.timings, mdl = meta.model;
  $('#res-label').textContent = meta.label;
  modeBadge($('#res-mode'), meta.mode);
  $('#res-sub').textContent = `${fmtDate(meta.created)} · ${meta.input.layout === '4x3d' ? 'four co-registered 3D volumes' : 'one 4D volume'} · ${fmt(t.total_s, 2)} s end to end`;
  $('#res-download').href = `/api/runs/${runId}/segmentation.nii.gz`;
  $('#res-workspace').href = `#/workspace/${runId}`;
  $('#res-notice').innerHTML = meta.mode === 'demo'
    ? '<b>Demo mode.</b> This run used an untrained network. The numbers below are measurements of a meaningless output, shown only to demonstrate the pipeline.'
    : st.empty ? 'The model predicted no tumor voxels in this volume.' : '';

  const wt = st.regions.WT;
  $('#res-wt').innerHTML = `${fmt(wt.volume_ml, 1)}<small>mL</small>`;
  $('#res-wt-sub').textContent = `${fmtInt(wt.voxels)} voxels · ${fmt(st.wt_fraction_of_imaged * 100, 2)}% of the ${fmt(st.imaged_volume_ml, 0)} mL non-zero imaged volume`;
  stackedComposition($('#res-stack'), st.classes);
  const labelled = st.classes.reduce((a, c) => a + c.voxels, 0);
  const outside = labelled - wt.voxels;
  $('#res-nesting').textContent = outside > 0
    ? `Shares are of the ${fmtInt(labelled)} voxels in the BraTS label map. The three regions come from independent sigmoid outputs, and ${fmtInt(outside)} predicted core/enhancing voxels lie outside the predicted WT mask, so the label map holds more voxels than WT.`
    : `Shares are of the ${fmtInt(labelled)} voxels in the BraTS label map, which equals the predicted WT.`;

  $('#res-voxvol').textContent = fmt(st.voxel_volume_mm3, 2);
  const reg = (k, name, labels) => `<tr><td>${name} <span class="muted">(${k})</span><br><span class="micro muted">${labels}</span></td>
    <td class="num">${fmtInt(st.regions[k].voxels)}</td><td class="num">${fmt(st.regions[k].volume_ml, 2)}</td></tr>`;
  const cls = st.classes.map((c) => `<tr><td><i class="sw" style="background:${CLASS_COLOURS[c.key]}"></i>${esc(c.name)} <span class="muted">(${c.value})</span></td>
    <td class="num">${fmtInt(c.voxels)}</td><td class="num">${fmt(c.volume_ml, 2)}</td></tr>`).join('');
  const ext = st.wt_bbox ? `<tr class="group"><td colspan="3">Predicted WT bounding extent</td></tr>
    <tr><td>R–L × A–P × S–I</td><td class="num" colspan="2">${st.wt_bbox.extent_mm.map((v) => fmt(v, 0)).join(' × ')} mm</td></tr>
    <tr><td>Centroid voxel</td><td class="num" colspan="2">${st.wt_centroid.join(', ')}</td></tr>` : '';
  $('#res-regions').innerHTML = `<thead><tr><th>Region</th><th class="num">Voxels</th><th class="num">Volume (mL)</th></tr></thead><tbody>
    <tr class="group"><td colspan="3">Nested evaluation regions</td></tr>
    ${reg('WT', 'Whole tumor', 'edema + core + enhancing')}${reg('TC', 'Tumor core', 'core + enhancing')}${reg('ET', 'Enhancing tumor', 'enhancing')}
    <tr class="group"><td colspan="3">Disjoint label classes</td></tr>${cls}${ext}</tbody>`;

  axialProfile($('#res-profile'), st.axial_profile, st.classes);
  timingBar($('#res-timing'), t);

  const kv = (rows) => `<tbody>${rows.map(([k, v]) => `<tr><td>${k}</td><td>${v}</td></tr>`).join('')}</tbody>`;
  $('#res-proc').innerHTML = kv([
    ['Total', `${fmt(t.total_s, 2)} s`],
    ['Device', mdl.device === 'cuda' ? esc(mdl.device_name) : 'CPU'],
    ['Windows evaluated', `${mdl.windows} × ${mdl.roi_size.join('×')}`],
    ['Overlap / threshold', `${mdl.overlap} / ${mdl.threshold}`],
  ]);
  const files = meta.input.files.map((f) => `${esc(f.modality ? f.modality + ': ' : '')}<span class="mono">${esc(f.name)}</span><br><span class="micro muted">${f.shape.join(' × ')} · ${f.spacing_mm.map((v) => fmt(v, 2)).join(' × ')} mm · ${f.orientation} · ${f.dtype}</span>`).join('<br>');
  $('#res-input').innerHTML = kv([
    ['Source', files],
    ['Network grid', `${meta.input.preprocessed_shape.join(' × ')} · ${meta.input.preprocessed_spacing_mm.map((v) => fmt(v, 2)).join(' × ')} mm · RAS`],
  ]);
  const tr = mdl.training_record;
  $('#res-model').innerHTML = kv([
    ['Network', esc(mdl.architecture)],
    ['Parameters', fmtInt(mdl.parameters)],
    ['Weights', meta.mode === 'trained' ? 'Trained checkpoint' : '<span class="pill-warn">Untrained (demo)</span>'],
    ...(tr && tr.epoch != null ? [['Checkpoint epoch', tr.epoch]] : []),
    ...(tr && tr.val_dice_mean != null ? [['Recorded validation Dice', `${fmt(tr.val_dice_mean, 3)} mean · ${Object.entries(tr.val_dice_per_region).map(([k, v]) => `${k} ${fmt(v, 3)}`).join(' · ')}`]] : []),
  ]);
  $('#res-train-note').textContent = tr && tr.val_dice_mean != null
    ? 'Recorded validation Dice comes from the checkpoint file. It was measured during training on the held-out validation split, and it is not a measure of accuracy on this scan.'
    : '';
}

// ═════════════════════════════════ boot ═════════════════════════════════
function initNav() {
  const nav = $('#nav');
  const onScroll = () => nav.classList.toggle('is-scrolled', window.scrollY > 8);
  window.addEventListener('scroll', onScroll, { passive: true });
  onScroll();
  const toggle = $('#nav-toggle');
  toggle.addEventListener('click', () => {
    const open = $('.nav-links').classList.toggle('is-open');
    toggle.setAttribute('aria-expanded', open);
  });
}

async function initHero() {
  const box = $('#hero-canvas');
  try {
    const gl = document.createElement('canvas').getContext('webgl2');
    if (!gl) throw new Error('WebGL2 unavailable');
    const { mountHeroBrain } = await import('./hero-brain.js');
    mountHeroBrain(box);
  } catch (e) {
    console.warn('Hero 3D disabled:', e.message);
    box.classList.add('fallback');
  }
}

initNav();
initAnalyze();
initSurfaceControls();
window.addEventListener('hashchange', route);
refreshStatus();
setInterval(refreshStatus, 15000);
refreshRuns().then(route);
initHero();
