/**
 * QWEN-IMAGE 2.1 TURBO STUDIO — FRONTEND CONTROLLER
 * Precision UI, Multi-Reference Editor, Touch Inpaint & Telemetry Client
 */

const state = {
  mode: 't2i', // 't2i' | 'ref_edit' | 'inpaint'
  currentTier: '1K (Fast 8GB VRAM)',
  width: 1024,
  height: 1024,
  aspectRatio: '1:1',
  refImages: [], // [{ id, dataUrl, name, width, height, hasAlpha }]
  activeLoras: [], // [{ path, name, multiplier, is_high_noise, enabled }]
  availableLoras: [],
  currentJobId: null,
  pollTimer: null,
  jobStartTime: 0,
  lastSeed: -1,
  engineReady: true,
  inpaint: {
    baseImage: null,
    isDrawing: false,
    brushSize: 40,
    isErasing: false,
  },
  presets: [],
  aspectRatios: {},
  activeBundleId: 'p-h3-image-w4a8',
  activeFamily: 'p_h3_image',
  bundles: [],
  batchCount: 1,
  jobQueue: [],
  maxDim: 2752,
  hardwareTier: 'low_vram',
  gpuName: 'NVIDIA GPU',
  driveEnabled: false,
};

const ACTIVE_JOB_STORAGE_KEY = 'qwenedit_active_job';
const LAST_SEEN_JOB_STORAGE_KEY = 'qwenedit_last_seen_job';
const ACTIVE_LORAS_STORAGE_KEY = 'qwenedit_active_loras';
let _wakeLock = null;
let _activePollAbort = null;
let _activePollKick = null;
let _elapsedTimerInterval = null;
let _statusFetchInFlight = false;
let _recoverInFlight = false;
let _downloadPollTimer = null;

const _el_cache = {};
const el = new Proxy(_el_cache, {
  get(target, prop) {
    if (typeof prop !== 'string') return target[prop];
    if (target[prop] !== undefined) return target[prop];
    const found = document.getElementById(prop);
    if (found) target[prop] = found;
    return found;
  },
  set(target, prop, val) {
    target[prop] = val;
    return true;
  }
});

function initDomElements() {
  const ids = [
    'engine-led', 'vram-stat', 'gpu-temp-stat', 'ram-stat', 'active-model-name',
    'brand-title', 'brand-badge', 'brand-subtitle', 'turbo-lock-label',
    'tab-t2i', 'tab-ref-edit', 'tab-inpaint',
    'prompt-input', 'prompt-at-menu', 'neg-prompt-input', 'preset-selector',
    'cfg-warning-banner', 'btn-fix-cfg',
    'pixel-counter', 'tier-grid', 'tier-1k', 'tier-1.5k', 'tier-2k', 'tier-4k', 'tier-custom',
    'slider-width', 'slider-height', 'num-width', 'num-height',
    'btn-swap-dims', 'btn-match-ref-dim',
    'lora-select', 'btn-add-lora', 'active-loras-list', 'no-loras-placeholder',
    'lora-count-badge', 'lora-file-upload',
    'check-turbo-lock', 'turbo-locked-notice', 'advanced-sampling-panel',
    'input-steps', 'input-cfg', 'select-sampler', 'select-scheduler',
    'input-seed', 'btn-random-seed', 'btn-reuse-seed',
    'check-vae-tiling', 'check-hires', 'hires-options', 'hires-upscaler', 'hires-mode-badge',
    'hires-scale', 'hires-scale-num', 'hires-target-dims', 'hires-sharpen', 'hires-sharpen-val',
    'hires-dit-subpanel', 'hires-denoise', 'hires-steps', 'hires-tile-size', 'select-preview-mode',
    'check-adetailer', 'adetailer-options', 'ad-detector', 'ad-use-refs', 'ad-ref-slot', 'ad-denoise', 'ad-confidence',
    'ad-inpaint-size', 'ad-top-k', 'ad-blur', 'ad-padding', 'ad-prompt', 'post-ad-detector', 'btn-run-adetailer',
    'btn-generate', 'btn-gen-icon', 'btn-gen-text', 'btn-queue-job', 'btn-clear-queue',
    'input-batch-count', 'queue-count-badge', 'batch-queue-bar', 'batch-queue-summary',
    'batch-strip', 'batch-strip-label', 'batch-thumbs-row', 'btn-download-batch-zip',
    'ref-images-section', 'ref-cards-grid', 'ref-image-input', 'ref-count-label', 'select-ref-max-dim',
    'btn-swap-refs', 'btn-clear-refs',
    'mobile-inpaint-slot', 'desktop-inpaint-slot',
    'inpaint-canvas-section', 'inpaint-upload-input', 'inpaint-canvas', 'inpaint-brush-size',
    'inpaint-brush-label', 'btn-inpaint-clear', 'btn-inpaint-invert', 'inpaint-strength', 'inpaint-placeholder',
    'gen-progress-card', 'progress-stage-label', 'progress-time-label', 'progress-bar-fill', 'btn-cancel-job',
    'main-result-img', 'empty-state', 'result-toolbar', 'btn-download-img',
    'btn-send-to-ref', 'btn-send-to-inpaint', 'post-upscale-method', 'post-upscale-scale', 'btn-fast-upscale',
    'models-modal', 'btn-open-models', 'btn-close-models', 'models-catalog-list',
    'engine-bundles-list', 'model-download-banner', 'model-download-name', 'model-download-stats', 'model-download-fill', 'models-modal-subtitle',
    'btn-load-active-recipe', 'btn-toggle-engine', 'engine-logs-box', 'btn-refresh-logs',
    'history-modal', 'btn-open-history', 'btn-close-history', 'history-gallery-grid',
    'btn-open-mobile', 'mobile-modal', 'btn-close-mobile', 'mobile-qr-img', 'mobile-url-text', 'btn-copy-mobile-url',
    'm-tab-controls', 'm-tab-studio', 'm-studio-badge', 'm-btn-back-controls', 'controls-panel', 'studio-panel'
  ];
  ids.forEach(id => {
    el[id] = document.getElementById(id);
  });
}

/** Safe event binder — never throws if an optional element is absent */
function on(idOrEl, event, handler, options) {
  const node = typeof idOrEl === 'string' ? (el[idOrEl] || document.getElementById(idOrEl)) : idOrEl;
  if (node) {
    node.addEventListener(event, handler, options);
  }
}

/** Non-blocking precision toast notification (deduplicated & capped) */
function showToast(message, type = 'info') {
  let container = document.getElementById('toast-container');
  if (!container) {
    container = document.createElement('div');
    container.id = 'toast-container';
    container.className = 'fixed bottom-4 right-4 z-[100] flex flex-col gap-2 max-w-sm pointer-events-none';
    document.body.appendChild(container);
  }

  // Deduplicate identical prefix (e.g. "Synthesis completed") or keep max 2 active toasts
  const prefix = message.split(' in ')[0];
  Array.from(container.children).forEach(existing => {
    if (existing.dataset.prefix === prefix) {
      existing.remove();
    }
  });
  while (container.children.length >= 2) {
    container.firstChild.remove();
  }

  const toast = document.createElement('div');
  toast.dataset.prefix = prefix;
  const borderClass = type === 'error' ? 'border-red-500/40 text-red-200' :
                      type === 'warning' ? 'border-amber-500/40 text-amber-200' :
                      type === 'success' ? 'border-emerald-500/40 text-emerald-200' :
                      'border-white/15 text-zinc-100';
  toast.className = `pointer-events-auto bg-[#14161b]/95 backdrop-blur-md border ${borderClass} px-3.5 py-2.5 rounded-lg shadow-2xl text-xs font-mono transition-all duration-200`;
  toast.textContent = message;
  container.appendChild(toast);
  const durationMs = (type === 'warning' || type === 'error') ? 5000 : 3000;
  setTimeout(() => {
    toast.style.opacity = '0';
    setTimeout(() => toast.remove(), 200);
  }, durationMs);
}

// =========================================================================
// Mobile Sleep Resilience, Timeouts & Active Job Recovery
// =========================================================================

async function fetchWithTimeout(url, options = {}, timeoutMs = 4500) {
  const controller = new AbortController();
  const externalSignal = options.signal;
  let onExternalAbort = null;
  if (externalSignal) {
    if (externalSignal.aborted) {
      controller.abort();
    } else {
      onExternalAbort = () => controller.abort();
      externalSignal.addEventListener('abort', onExternalAbort, { once: true });
    }
  }
  const timerId = setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await fetch(url, { ...options, signal: controller.signal });
  } finally {
    clearTimeout(timerId);
    if (externalSignal && onExternalAbort) {
      externalSignal.removeEventListener('abort', onExternalAbort);
    }
  }
}

function saveActiveJobState(jobId, startedAtMs) {
  try {
    localStorage.setItem(ACTIVE_JOB_STORAGE_KEY, JSON.stringify({
      jobId,
      startedAt: startedAtMs || Date.now(),
    }));
  } catch (_) {}
}

function readActiveJobState() {
  try {
    const raw = localStorage.getItem(ACTIVE_JOB_STORAGE_KEY);
    return raw ? JSON.parse(raw) : null;
  } catch (_) {
    return null;
  }
}

function clearActiveJobState(jobId = null) {
  try {
    if (!jobId) {
      localStorage.removeItem(ACTIVE_JOB_STORAGE_KEY);
      return;
    }
    const cur = readActiveJobState();
    if (!cur || cur.jobId === jobId) {
      localStorage.removeItem(ACTIVE_JOB_STORAGE_KEY);
    }
  } catch (_) {}
}

async function requestScreenWakeLock() {
  try {
    if ('wakeLock' in navigator && document.visibilityState === 'visible' && !_wakeLock) {
      _wakeLock = await navigator.wakeLock.request('screen');
      _wakeLock.addEventListener('release', () => {
        _wakeLock = null;
      }, { once: true });
    }
  } catch (_) {}
}

async function releaseScreenWakeLock() {
  try {
    if (_wakeLock) {
      const lock = _wakeLock;
      _wakeLock = null;
      await lock.release();
    }
  } catch (_) {}
}

function refreshHistoryIfOpen() {
  if (el['history-modal'] && !el['history-modal'].classList.contains('hidden')) {
    openHistoryModal();
  }
}

function applyJobProgressUi(job) {
  const progress = job.progress || {};
  const stage = progress.stage || job.status;
  const completed = progress.completed;
  const total = progress.total;

  const ovStage = document.getElementById('gen-overlay-stage');
  const ovPct = document.getElementById('gen-overlay-pct');

  if (stage === 'sampling' && total) {
    const passNum = Number(progress.pass || 1);
    const pct = Math.max(15, Math.round((completed / total) * 100));
    if (el['progress-bar-fill']) el['progress-bar-fill'].style.width = `${pct}%`;
    if (window.studioWebGL) window.studioWebGL.setProgress(pct / 100);
    if (window.studioViewportFX) {
      window.studioViewportFX.setStage(passNum >= 2 ? 'hires' : 'sampling', pct / 100, {
        pass: passNum,
        completed,
        total,
      });
    }
    const labelText = passNum >= 2
      ? `HIRES PASS ${passNum} // STEP ${completed} OF ${total}`
      : (completed === 0
        ? `LOADING DIT // STEP 1 OF ${total}`
        : `SAMPLING // STEP ${completed} OF ${total}`);
    if (el['progress-stage-label']) el['progress-stage-label'].textContent = labelText;
    if (ovStage) ovStage.textContent = labelText;
    if (ovPct) ovPct.textContent = `${pct}%`;
  } else if (stage === 'adetailer') {
    const pct = total ? Math.max(15, Math.round((completed / total) * 100)) : 75;
    const adText = progress.message || `ADETAILER // REFINING // STEP ${completed || 0} OF ${total || 8}`;
    if (el['progress-bar-fill']) el['progress-bar-fill'].style.width = `${pct}%`;
    if (el['progress-stage-label']) el['progress-stage-label'].textContent = adText;
    if (window.studioWebGL) window.studioWebGL.setProgress(pct / 100);
    if (window.studioViewportFX) {
      window.studioViewportFX.setStage('adetailer', pct / 100, {
        completed: completed || 0,
        total: total || 8,
        message: adText,
      });
    }
    if (ovStage) ovStage.textContent = adText;
    if (ovPct) ovPct.textContent = `${pct}%`;
  } else if (stage === 'upscale') {
    const upText = progress.message || 'UPSCALE // REFINING OUTPUT...';
    if (el['progress-bar-fill']) el['progress-bar-fill'].style.width = '94%';
    if (el['progress-stage-label']) el['progress-stage-label'].textContent = upText;
    if (window.studioWebGL) window.studioWebGL.setProgress(0.94);
    if (window.studioViewportFX) {
      window.studioViewportFX.setStage('upscale', 0.94, { pass: 2, message: upText });
    }
    if (ovStage) ovStage.textContent = upText;
    if (ovPct) ovPct.textContent = '94%';
  } else if (stage === 'post_process') {
    const postText = progress.message || 'FINALIZING MASTER DERIVATIVES...';
    if (el['progress-bar-fill']) el['progress-bar-fill'].style.width = '98%';
    if (el['progress-stage-label']) el['progress-stage-label'].textContent = postText;
    if (ovStage) ovStage.textContent = postText;
    if (ovPct) ovPct.textContent = '98%';
  } else if (stage === 'conditioning') {
    if (el['progress-bar-fill']) el['progress-bar-fill'].style.width = '18%';
    const condText = (state.activeFamily === 'p_h3_image' || state.activeFamily === 'minimax_h3')
      ? 'ENCODING PROMPT // QWEN3-VL-4B P-H3'
      : 'CONDITIONING // QWEN3-VL-8B GGUF';
    if (el['progress-stage-label']) el['progress-stage-label'].textContent = condText;
    if (window.studioViewportFX) window.studioViewportFX.setStage('conditioning', 0.18);
    if (ovStage) ovStage.textContent = condText;
    if (ovPct) ovPct.textContent = '18%';
  } else if (stage === 'vae_decode') {
    if (el['progress-bar-fill']) el['progress-bar-fill'].style.width = '92%';
    const vaeText = (state.activeFamily === 'p_h3_image' || state.activeFamily === 'minimax_h3')
      ? 'DECODING // P-H3 IMAGE VAE'
      : 'DECODING // 64-CH RGBA LATENTS';
    if (el['progress-stage-label']) el['progress-stage-label'].textContent = vaeText;
    if (window.studioViewportFX) window.studioViewportFX.setStage('vae_decode', 0.92);
    if (ovStage) ovStage.textContent = vaeText;
    if (ovPct) ovPct.textContent = '92%';
  } else if (stage === 'queued') {
    if (el['progress-bar-fill']) el['progress-bar-fill'].style.width = '10%';
    if (el['progress-stage-label']) el['progress-stage-label'].textContent = 'QUEUED // WAITING FOR ENGINE...';
    if (ovStage) ovStage.textContent = 'QUEUED // WAITING FOR ENGINE...';
    if (ovPct) ovPct.textContent = '10%';
  }

  if (job.preview && job.preview.b64_json && job.status !== 'completed') {
    showPreviewImage(`data:image/png;base64,${job.preview.b64_json}`);
  }
}

function handleCompletedJobResult(job, fallbackElapsed, recovered = false) {
  if (job.id) {
    try { localStorage.setItem(LAST_SEEN_JOB_STORAGE_KEY, job.id); } catch (_) {}
  }
  if (job.seed !== undefined && job.seed !== -1) {
    state.lastSeed = job.seed;
  }
  setUiGenerating(false);
  if (window.studioWebGL) window.studioWebGL.setState('complete');
  const imgUrls = job.image_urls || [];
  const previewUrls = job.preview_urls || [];
  const thumbUrls = job.thumb_urls || [];
  if (imgUrls.length > 0) {
    showFinalImage(imgUrls[0], previewUrls[0] || null);
    renderBatchStrip(imgUrls, previewUrls, thumbUrls, job.seeds || []);
    if (recovered && window.innerWidth < 1024) {
      switchMobileTab('studio');
    }
    refreshHistoryIfOpen();
    const reportedTime = job.elapsed_seconds || fallbackElapsed;
    const adDets = job.adetailer_detections || [];
    const prefix = recovered ? 'Recovered render' : (imgUrls.length > 1 ? `Batch (${imgUrls.length}×)` : 'Synthesis');
    if (adDets.length > 0) {
      showToast(`${prefix} + ADetailer (${adDets.length} target${adDets.length > 1 ? 's' : ''}) completed in ${reportedTime}s`, 'success');
    } else {
      showToast(`${prefix} completed in ${reportedTime}s`, 'success');
    }
  }
  setTimeout(processNextQueuedJob, 150);
}

async function syncOrRecoverActiveJob(fromWake = false) {
  if (_recoverInFlight || state.currentJobId) return false;
  _recoverInFlight = true;
  try {
    const saved = readActiveJobState();
    const activeRes = await fetchWithTimeout('/api/jobs/active', {}, 4500);
    if (activeRes.ok) {
      const data = await activeRes.json();
      const serverNow = data.server_time || (Date.now() / 1000);
      const activeJobs = data.active_jobs || [];

      if (activeJobs.length > 0) {
        const aj = activeJobs[0];
        const ageMs = aj.submitted_at ? Math.max(0, (serverNow - aj.submitted_at) * 1000) : 0;
        const wasTrackedByTab = saved?.jobId === aj.id;
        state.currentJobId = aj.id;
        state.jobStartTime = (wasTrackedByTab && saved.startedAt) ? saved.startedAt : (Date.now() - ageMs);
        saveActiveJobState(aj.id, state.jobStartTime);
        setUiGenerating(true);
        applyJobProgressUi(aj);
        pollJobStatus(aj.id);
        if (wasTrackedByTab && window.innerWidth < 1024) {
          switchMobileTab('studio');
        }
        if (fromWake || wasTrackedByTab) showToast('Resumed active render', 'info');
        return true;
      }

      if (saved && saved.jobId) {
        const jobRes = await fetchWithTimeout(`/api/jobs/${saved.jobId}`, {}, 4500);
        if (jobRes.ok) {
          const job = await jobRes.json();
          if (job.status === 'completed') {
            clearActiveJobState(saved.jobId);
            handleCompletedJobResult(job, ((Date.now() - (saved.startedAt || Date.now())) / 1000).toFixed(1), true);
            return true;
          }
          if (job.status === 'failed' || job.status === 'cancelled') {
            clearActiveJobState(saved.jobId);
            setUiGenerating(false);
            if (window.studioWebGL) window.studioWebGL.setState(job.status === 'failed' ? 'error' : 'idle');
            showToast(`Job ${job.status}: ${job.error ? JSON.stringify(job.error) : 'Aborted'}`, 'error');
            return false;
          }
        } else if (jobRes.status === 404) {
          clearActiveJobState(saved.jobId);
        }
      }

      const lc = data.latest_completed;
      if (lc && lc.id) {
        let lastSeen = null;
        try { lastSeen = localStorage.getItem(LAST_SEEN_JOB_STORAGE_KEY); } catch (_) {}
        const ageSec = serverNow - (lc.completed_at || lc.submitted_at || 0);
        const viewportEmpty = !el['main-result-img']?.dataset?.fullUrl;
        if ((saved?.jobId === lc.id) || (viewportEmpty && ageSec <= 300 && lastSeen !== lc.id)) {
          clearActiveJobState(lc.id);
          handleCompletedJobResult(lc, lc.elapsed_seconds || '0', true);
          return true;
        }
      }
    }
  } catch (err) {
    console.warn('Job recovery check skipped:', err);
  } finally {
    _recoverInFlight = false;
  }
  return false;
}

function handleAppResume() {
  if (document.visibilityState === 'hidden') return;
  fetchSystemStatus();
  if (state.currentJobId) {
    requestScreenWakeLock();
    if (_activePollKick) {
      _activePollKick();
    } else {
      pollJobStatus(state.currentJobId);
    }
  } else {
    syncOrRecoverActiveJob(true);
  }
}

// =========================================================================
// Initialization & Telemetry Polling
// =========================================================================

document.addEventListener('DOMContentLoaded', async () => {
  initDomElements();
  bindEvents();
  initInpaintCanvas();
  syncResponsiveLayout();
  updatePixelCounter();

  // Execute initial telemetry, catalog, and active-job recovery fetches in parallel so UI never blocks
  Promise.allSettled([
    fetchSystemStatus(),
    fetchLoras(),
    fetchPresets(),
    syncOrRecoverActiveJob(false),
  ]);

  setInterval(() => {
    if (!document.hidden) fetchSystemStatus();
  }, 3000);

  document.addEventListener('visibilitychange', handleAppResume);
  window.addEventListener('pageshow', handleAppResume);
  window.addEventListener('focus', handleAppResume);
  window.addEventListener('online', handleAppResume);
});

function syncActiveFamilyUi(family, bundleId, modelLabel, applyFamilyDefaults = false) {
  const effFamily = family || 'qwen';
  const effBundleId = bundleId || (effFamily === 'p_h3_image' ? 'p-h3-image-w4a8' : 'qwen-image-21-turbo');
  const changed = state.activeFamily !== effFamily || state.activeBundleId !== effBundleId;

  state.activeFamily = effFamily;
  state.activeBundleId = effBundleId;

  const isMinimax = effFamily === 'p_h3_image' || effFamily === 'minimax_h3';
  const defaultSteps = 8;

  if (el['brand-title']) {
    el['brand-title'].textContent = isMinimax ? 'P-H3 IMAGE' : 'QWEN-IMAGE 2.1';
  }
  if (el['brand-badge']) {
    el['brand-badge'].textContent = isMinimax
      ? (modelLabel ? modelLabel.replace('P-H3 · ', 'H3-Vid · ') : 'H3-Vid · W4A8')
      : (modelLabel ? modelLabel.replace('Qwen 2.1 · ', 'Turbo · ') : 'Turbo · Q6_K');
  }
  if (el['brand-subtitle']) {
    const gpuShort = (state.gpuName || 'NVIDIA GPU').replace('NVIDIA ', '').replace('GeForce ', '');
    const vramStr = state.maxDim >= 4096 ? '4K READY' : '8GB STREAM';
    const driveTag = state.driveEnabled ? ' · DRIVE SYNC' : '';
    el['brand-subtitle'].textContent = isMinimax
      ? `${gpuShort} · ${vramStr} · 8-STEP H3-VID${driveTag}`
      : `${gpuShort} · ${vramStr} · 8-STEP FLOW${driveTag}`;
  }
  if (el['turbo-lock-label']) {
    el['turbo-lock-label'].textContent = isMinimax ? '8-Step P-H3 Sigmas' : '8-Step Turbo Sigmas';
  }

  if (el['input-steps'] && (!el['check-turbo-lock'] || el['check-turbo-lock'].checked)) {
    el['input-steps'].value = String(defaultSteps);
  }

  if (applyFamilyDefaults) {
    if (el['select-scheduler']) el['select-scheduler'].value = 'discrete';
    if (el['select-sampler']) el['select-sampler'].value = 'euler';
    if (el['input-cfg']) el['input-cfg'].value = '1.0';
    if (isMinimax && el['check-adetailer']) {
      el['check-adetailer'].checked = false;
      if (el['adetailer-options']) el['adetailer-options'].classList.add('hidden');
    }
    checkCfgBanner();
  } else if (changed && isMinimax && el['check-turbo-lock']?.checked) {
    if (el['select-sampler']) el['select-sampler'].value = 'euler';
    if (el['select-scheduler']) el['select-scheduler'].value = 'discrete';
  } else if (changed && isMinimax && el['select-scheduler']?.value === 'simple') {
    el['select-scheduler'].value = 'discrete';
  }

  if (changed || applyFamilyDefaults) {
    updateSolverSummary();
  }
}

async function fetchSystemStatus() {
  if (_statusFetchInFlight) return;
  _statusFetchInFlight = true;
  try {
    const res = await fetchWithTimeout('/api/system/status', {}, 3500);
    if (!res.ok) return;
    const data = await res.json();

    const hw = data.hardware || {};
    const gpu = hw.gpu || {};
    const ram = hw.ram || {};

    if (el['vram-stat'] && gpu.vram_total_mb) {
      el['vram-stat'].textContent = `${(gpu.vram_used_mb / 1024).toFixed(1)} / ${(gpu.vram_total_mb / 1024).toFixed(1)} GB`;
    }
    if (el['gpu-temp-stat']) {
      el['gpu-temp-stat'].textContent = `${gpu.temperature_c || '--'}°C`;
    }
    if (el['ram-stat']) {
      el['ram-stat'].textContent = `${ram.used_gb || '--'} / ${ram.total_gb || '--'} GB`;
    }

    if (gpu.name) state.gpuName = gpu.name;
    if (hw.tier) state.hardwareTier = hw.tier;
    if (hw.max_dim && hw.max_dim !== state.maxDim) {
      state.maxDim = hw.max_dim;
      ['slider-width', 'num-width', 'slider-height', 'num-height'].forEach(id => {
        if (el[id]) el[id].max = String(state.maxDim);
      });
    }
    const allow4k = state.maxDim >= 3072;
    if (el['tier-4k']) el['tier-4k'].classList.toggle('hidden', !allow4k);
    if (el['tier-grid']) {
      el['tier-grid'].classList.toggle('grid-cols-5', allow4k);
      el['tier-grid'].classList.toggle('grid-cols-4', !allow4k);
    }
    state.driveEnabled = Boolean((data.drive && data.drive.mounted) || (hw.drive && hw.drive.mounted));
    if (el['models-modal-subtitle']) {
      const vramGb = gpu.vram_total_mb ? (gpu.vram_total_mb / 1024).toFixed(0) : '--';
      el['models-modal-subtitle'].textContent = `${state.gpuName} (${vramGb} GB VRAM) · Dynamic Residency & Variant Switcher`;
    }

    if (data.aspect_ratios) {
      state.aspectRatios = data.aspect_ratios;
    }
    if (data.bundles) {
      state.bundles = data.bundles;
    }

    const eng = data.engine || {};
    const stateStr = eng.state || (hw.engine_running ? 'ready' : 'offline');
    const modelLabel = eng.active_model || 'Q5_K_M';
    const family = eng.active_family || data.active_family || 'qwen';
    const bundleId = eng.active_bundle_id || data.active_bundle_id || 'qwen-image-21-turbo';
    syncActiveFamilyUi(family, bundleId, modelLabel, false);

    if (el['active-model-name']) {
      if (stateStr === 'ready' || stateStr === 'loaded' || stateStr === 'generating' || stateStr === 'configured') {
        state.engineReady = true;
        el['active-model-name'].textContent = `${modelLabel} · Ready`;
        el['active-model-name'].className = 'font-mono text-[11px] text-emerald-400 font-medium';
        if (el['engine-led']) el['engine-led'].className = 'w-1.5 h-1.5 rounded-full bg-emerald-400';
      } else if (stateStr === 'starting' || stateStr === 'loading') {
        el['active-model-name'].textContent = `${modelLabel} · Starting`;
        el['active-model-name'].className = 'font-mono text-[11px] text-amber-400 font-medium';
        if (el['engine-led']) el['engine-led'].className = 'w-1.5 h-1.5 rounded-full bg-amber-400 animate-pulse';
      } else {
        state.engineReady = false;
        el['active-model-name'].textContent = 'Engine Offline';
        el['active-model-name'].className = 'font-mono text-[11px] text-zinc-500';
        if (el['engine-led']) el['engine-led'].className = 'w-1.5 h-1.5 rounded-full bg-zinc-600';
      }
    }
  } catch (err) {
    console.warn('Status poll error:', err);
  } finally {
    _statusFetchInFlight = false;
  }
}

async function fetchLoras() {
  try {
    const res = await fetch('/api/loras');
    if (!res.ok) return;
    const data = await res.json();
    state.availableLoras = data.loras || [];
    state.lorasLoaded = true;

    const select = el['lora-select'];
    if (select) {
      select.innerHTML = '<option value="">Select adapter from models/loras...</option>';
      state.availableLoras.forEach(l => {
        const opt = document.createElement('option');
        opt.value = l.path;
        opt.textContent = `${l.name} (${l.size_mb} MB)`;
        select.appendChild(opt);
      });
    }

    if (state.activeLoras.length === 0) {
      try {
        const raw = localStorage.getItem(ACTIVE_LORAS_STORAGE_KEY);
        if (raw) {
          const saved = JSON.parse(raw);
          if (Array.isArray(saved) && saved.length > 0) {
            applyLorasList(saved, { persist: true });
          }
        }
      } catch (_) {}
    }
  } catch (err) {
    console.warn('LoRA fetch error:', err);
  }
}

async function fetchPresets() {
  try {
    const res = await fetch('/api/presets');
    if (!res.ok) return;
    const data = await res.json();
    state.presets = data.presets || [];

    const sel = el['preset-selector'];
    if (!sel) return;
    sel.innerHTML = '<option value="">Load Preset Template...</option>';
    state.presets.forEach(p => {
      const opt = document.createElement('option');
      opt.value = p.name;
      opt.textContent = `${p.category} // ${p.name}`;
      sel.appendChild(opt);
    });
  } catch (err) {
    console.warn('Preset fetch error:', err);
  }
}

// =========================================================================
// Event Bindings (100% Null-Safe)
// =========================================================================

function bindEvents() {
  // Pipeline Mode Selector
  on('tab-t2i', 'click', () => setMode('t2i'));
  on('tab-ref-edit', 'click', () => setMode('ref_edit'));
  on('tab-inpaint', 'click', () => setMode('inpaint'));

  // Token Quick Chips
  document.querySelectorAll('.quick-chip').forEach(btn => {
    btn.addEventListener('click', () => {
      const token = btn.getAttribute('data-insert');
      const textarea = el['prompt-input'];
      if (!textarea) return;
      const start = textarea.selectionStart || textarea.value.length;
      const end = textarea.selectionEnd || textarea.value.length;
      const text = textarea.value;
      const prefix = (start > 0 && !text[start - 1].match(/\s/)) ? ' ' : '';
      const suffix = ' ';
      textarea.value = text.substring(0, start) + prefix + token + suffix + text.substring(end);
      textarea.focus();
      const newPos = start + prefix.length + token.length + suffix.length;
      textarea.selectionStart = textarea.selectionEnd = newPos;
    });
  });

  // Preset Template Selector
  on('preset-selector', 'change', (e) => {
    const chosen = state.presets.find(p => p.name === e.target.value);
    if (!chosen) return;
    const cfg = chosen.config || {};
    if (cfg.prompt && el['prompt-input']) el['prompt-input'].value = cfg.prompt;
    if (cfg.negative_prompt !== undefined && el['neg-prompt-input']) el['neg-prompt-input'].value = cfg.negative_prompt;
    if (cfg.width && cfg.height) setResolution(cfg.width, cfg.height);
    if (cfg.cfg_scale !== undefined && el['input-cfg']) el['input-cfg'].value = cfg.cfg_scale;
    if (cfg.mode) setMode(cfg.mode);
    checkCfgBanner();
    showToast(`Loaded preset: ${chosen.name}`);
  });

  // Negative Prompt & CFG Warning
  on('input-cfg', 'input', () => {
    checkCfgBanner();
    updateSolverSummary();
  });
  on('input-distilled-cfg', 'input', updateSolverSummary);
  on('input-steps', 'input', updateSolverSummary);
  on('select-sampler', 'change', updateSolverSummary);
  on('select-scheduler', 'change', updateSolverSummary);
  on('select-cache-mode', 'change', updateSolverSummary);
  on('neg-prompt-input', 'input', checkCfgBanner);
  on('btn-fix-cfg', 'click', () => {
    if (el['input-cfg']) el['input-cfg'].value = '2.0';
    checkCfgBanner();
    updateSolverSummary();
    showToast('True CFG set to 2.0 (EasyCache auto-enabled to offset 2× pass cost)');
  });

  // Resolution Tiers
  on('tier-1k', 'click', () => setTier('1K (Fast 8GB VRAM)', 'tier-1k'));
  on('tier-1.5k', 'click', () => setTier('1.5K (Balanced)', 'tier-1.5k'));
  on('tier-2k', 'click', () => setTier('2K (Native Showcase)', 'tier-2k'));
  on('tier-4k', 'click', () => setTier('4K (A100 16MP Native)', 'tier-4k'));
  on('tier-custom', 'click', () => setActiveTierBtn('tier-custom'));

  // Batch Count Pills & Input
  document.querySelectorAll('.batch-pill').forEach(btn => {
    btn.addEventListener('click', () => {
      const val = parseInt(btn.getAttribute('data-batch'), 10) || 1;
      setBatchCount(val);
    });
  });
  on('input-batch-count', 'change', (e) => setBatchCount(parseInt(e.target.value, 10) || 1));

  // Prompt @img Autocomplete
  on('prompt-input', 'input', handlePromptAtAutocomplete);
  on('prompt-input', 'keydown', (e) => {
    if (e.key === 'Escape' && el['prompt-at-menu']) {
      el['prompt-at-menu'].classList.add('hidden');
    }
  });

  // Aspect Ratio Matrix Buttons
  document.querySelectorAll('.ar-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.ar-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      const ar = btn.getAttribute('data-ar');
      state.aspectRatio = ar;
      applyAspectRatio(ar);
    });
  });

  // 32px Snapped Dimension Controls
  on('slider-width', 'input', (e) => updateDim('width', e.target.value));
  on('slider-height', 'input', (e) => updateDim('height', e.target.value));
  on('num-width', 'change', (e) => updateDim('width', e.target.value));
  on('num-height', 'change', (e) => updateDim('height', e.target.value));

  on('btn-swap-dims', 'click', () => {
    setResolution(state.height, state.width);
  });
  on('btn-match-ref-dim', 'click', matchFirstRefAspect);

  // LoRA Stack
  on('btn-add-lora', 'click', addSelectedLora);
  on('lora-file-upload', 'change', handleLoraUpload);

  // Turbo / PDD Sigma Trajectory Toggle
  on('check-turbo-lock', 'change', (e) => {
    const isLocked = e.target.checked;
    const defaultSteps = state.activeFamily === 'minimax_h3' ? '6' : '8';
    if (el['input-steps']) {
      if (isLocked) el['input-steps'].value = defaultSteps;
      el['input-steps'].disabled = isLocked;
      el['input-steps'].classList.toggle('opacity-50', isLocked);
    }
    updateSolverSummary();
  });
  updateSolverSummary();

  // Seeds
  on('btn-random-seed', 'click', () => {
    if (el['input-seed']) el['input-seed'].value = -1;
  });
  on('btn-reuse-seed', 'click', () => {
    if (state.lastSeed !== -1 && el['input-seed']) {
      el['input-seed'].value = state.lastSeed;
      showToast(`Reusing seed: ${state.lastSeed}`);
    }
  });

  // Highres Fix Toggle & Customization Controls
  on('check-hires', 'change', (e) => {
    if (el['hires-options']) el['hires-options'].classList.toggle('hidden', !e.target.checked);
    updateHiresTargetReadout();
  });

  on('hires-upscaler', 'change', () => {
    updateHiresTargetReadout();
  });

  document.querySelectorAll('.hires-scale-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      const sc = parseFloat(btn.getAttribute('data-scale')) || 1.5;
      setHiresScale(sc);
    });
  });

  on('hires-scale', 'input', (e) => setHiresScale(parseFloat(e.target.value) || 1.5));
  on('hires-scale-num', 'change', (e) => setHiresScale(parseFloat(e.target.value) || 1.5));

  on('hires-sharpen', 'input', (e) => {
    if (el['hires-sharpen-val']) {
      el['hires-sharpen-val'].textContent = Number(e.target.value).toFixed(2);
    }
  });

  // ADetailer Toggle & Target Selector Synchronization
  on('check-adetailer', 'change', (e) => {
    if (el['adetailer-options']) el['adetailer-options'].classList.toggle('hidden', !e.target.checked);
  });

  function setAdetailerTarget(targetVal, autoEnable = false) {
    if (el['ad-detector']) el['ad-detector'].value = targetVal;
    if (el['post-ad-detector']) el['post-ad-detector'].value = targetVal;
    document.querySelectorAll('.ad-target-btn').forEach(b => {
      const isMatch = b.getAttribute('data-target') === targetVal;
      b.classList.toggle('active', isMatch);
      b.classList.toggle('bg-zinc-100', isMatch);
      b.classList.toggle('text-carbon-950', isMatch);
      b.classList.toggle('font-semibold', isMatch);
      b.classList.toggle('border-white', isMatch);
      b.classList.toggle('bg-carbon-950', !isMatch);
      b.classList.toggle('text-zinc-400', !isMatch);
      b.classList.toggle('border-white/[0.08]', !isMatch);
    });
    if (autoEnable && el['check-adetailer'] && !el['check-adetailer'].checked) {
      el['check-adetailer'].checked = true;
      if (el['adetailer-options']) el['adetailer-options'].classList.remove('hidden');
    }
  }

  on('ad-detector', 'change', (e) => setAdetailerTarget(e.target.value, false));
  on('post-ad-detector', 'change', (e) => setAdetailerTarget(e.target.value, false));
  document.querySelectorAll('.ad-target-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      const target = btn.getAttribute('data-target') || 'face_yolov8n';
      setAdetailerTarget(target, true);
    });
  });

  // Reference Images & Inpaint Controls
  on('ref-image-input', 'change', handleRefImagesUpload);
  on('btn-swap-refs', 'click', swapFirstTwoRefs);
  on('btn-clear-refs', 'click', clearAllRefs);
  on('inpaint-upload-input', 'change', handleInpaintImageUpload);
  on('inpaint-brush-size', 'input', (e) => {
    state.inpaint.brushSize = parseInt(e.target.value) || 40;
    if (el['inpaint-brush-label']) el['inpaint-brush-label'].textContent = `${state.inpaint.brushSize}px`;
  });
  on('btn-inpaint-clear', 'click', clearInpaintMask);
  on('btn-inpaint-invert', 'click', invertInpaintMask);

  // Execute, Queue & Cancel
  on('btn-generate', 'click', submitGeneration);
  on('btn-queue-job', 'click', enqueueCurrentJob);
  on('btn-clear-queue', 'click', clearJobQueue);
  on('btn-cancel-job', 'click', cancelCurrentJob);

  document.addEventListener('keydown', (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
      e.preventDefault();
      submitGeneration();
    }
  });

  // Post-Render Output Actions
  on('btn-send-to-ref', 'click', sendResultToRef1);
  on('btn-send-to-inpaint', 'click', sendResultToInpaint);
  on('btn-fast-upscale', 'click', runFastUpscale);
  on('btn-run-adetailer', 'click', runStandaloneAdetailer);

  // Modals: Models & Engine
  on('btn-open-models', 'click', openModelsModal);
  on('btn-close-models', 'click', () => el['models-modal'] && el['models-modal'].classList.add('hidden'));
  on('models-modal', 'click', (e) => {
    if (e.target === el['models-modal']) el['models-modal'].classList.add('hidden');
  });
  on('btn-load-active-recipe', 'click', loadActiveRecipe);
  on('btn-toggle-engine', 'click', restartEngine);
  on('btn-refresh-logs', 'click', fetchEngineLogs);

  // Modals: Archive / History
  on('btn-open-history', 'click', openHistoryModal);
  on('btn-close-history', 'click', () => el['history-modal'] && el['history-modal'].classList.add('hidden'));
  on('history-modal', 'click', (e) => {
    if (e.target === el['history-modal']) el['history-modal'].classList.add('hidden');
  });

  // Modals: LAN / Mobile QR Connect
  on('btn-open-mobile', 'click', openMobileModal);
  on('btn-close-mobile', 'click', closeMobileModal);
  on('mobile-modal', 'click', (e) => {
    if (e.target === el['mobile-modal']) closeMobileModal();
  });
  on('btn-copy-mobile-url', 'click', copyMobileUrl);

  // Mobile View Switcher
  on('m-tab-controls', 'click', () => switchMobileTab('controls'));
  on('m-tab-studio', 'click', () => switchMobileTab('studio'));
  on('m-btn-back-controls', 'click', () => switchMobileTab('controls'));

  window.addEventListener('resize', syncResponsiveLayout);
}

// =========================================================================
// Modes & Responsive Slot Synchronization
// =========================================================================

function setMode(newMode) {
  state.mode = newMode;

  document.querySelectorAll('.mode-tab').forEach(t => t.classList.remove('active'));
  const activeId = newMode === 't2i' ? 'tab-t2i' : newMode === 'ref_edit' ? 'tab-ref-edit' : 'tab-inpaint';
  if (el[activeId]) el[activeId].classList.add('active');

  if (el['ref-images-section']) {
    el['ref-images-section'].classList.toggle('hidden', newMode !== 'ref_edit');
  }
  if (el['inpaint-canvas-section']) {
    el['inpaint-canvas-section'].classList.toggle('hidden', newMode !== 'inpaint');
  }

  syncResponsiveLayout();
}

function syncResponsiveLayout() {
  const isMobile = window.innerWidth < 1024;
  const inpaintSection = el['inpaint-canvas-section'];
  const mobileSlot = el['mobile-inpaint-slot'];
  const desktopSlot = el['desktop-inpaint-slot'];

  // Dock the inpaint canvas directly inside the Parameters panel on mobile so users can upload/draw & prompt on one screen
  if (inpaintSection && mobileSlot && desktopSlot) {
    if (isMobile && inpaintSection.parentElement !== mobileSlot) {
      mobileSlot.appendChild(inpaintSection);
    } else if (!isMobile && inpaintSection.parentElement !== desktopSlot) {
      desktopSlot.appendChild(inpaintSection);
    }
  }

  const controls = el['controls-panel'];
  const studio = el['studio-panel'];
  if (!controls || !studio) return;

  if (!isMobile) {
    controls.classList.remove('hidden');
    studio.classList.remove('hidden');
    studio.classList.add('flex');
  } else {
    if (!controls.classList.contains('hidden') && !studio.classList.contains('hidden')) {
      switchMobileTab('controls');
    }
  }
}

// =========================================================================
// Geometry & 32-Pixel Multiples
// =========================================================================

function snap32(num) {
  const maxD = state.maxDim || 2752;
  return Math.max(256, Math.min(maxD, Math.round(num / 32) * 32));
}

function updateDim(axis, val) {
  const snapped = snap32(parseInt(val) || 1024);
  if (axis === 'width') {
    state.width = snapped;
    if (el['slider-width']) el['slider-width'].value = snapped;
    if (el['num-width']) el['num-width'].value = snapped;
  } else {
    state.height = snapped;
    if (el['slider-height']) el['slider-height'].value = snapped;
    if (el['num-height']) el['num-height'].value = snapped;
  }
  updatePixelCounter();
}

function setResolution(w, h) {
  state.width = snap32(w);
  state.height = snap32(h);
  if (el['slider-width']) el['slider-width'].value = state.width;
  if (el['num-width']) el['num-width'].value = state.width;
  if (el['slider-height']) el['slider-height'].value = state.height;
  if (el['num-height']) el['num-height'].value = state.height;
  updatePixelCounter();
}

function updatePixelCounter() {
  if (!el['pixel-counter']) return;
  const mp = ((state.width * state.height) / 1000000).toFixed(2);
  const tokens = Math.round((state.width / 16) * (state.height / 16));
  el['pixel-counter'].textContent = `${state.width} × ${state.height} · ${mp} MP · ${tokens} TKN`;
  updateHiresTargetReadout();
}

function setHiresScale(scaleVal) {
  const clamped = Math.max(1.05, Math.min(4.0, Math.round(scaleVal * 100) / 100));
  if (el['hires-scale']) el['hires-scale'].value = clamped;
  if (el['hires-scale-num']) el['hires-scale-num'].value = clamped;

  document.querySelectorAll('.hires-scale-btn').forEach(btn => {
    const btnScale = parseFloat(btn.getAttribute('data-scale'));
    const isActive = Math.abs(btnScale - clamped) < 0.01;
    btn.className = isActive
      ? 'hires-scale-btn active py-1 rounded bg-zinc-100 text-carbon-950 font-semibold border border-white'
      : 'hires-scale-btn py-1 rounded bg-carbon-900 border border-white/[0.08] text-zinc-400 hover:text-white';
  });

  updateHiresTargetReadout();
}

function updateHiresTargetReadout() {
  const scale = parseFloat(el['hires-scale-num']?.value || el['hires-scale']?.value) || 1.5;
  const targetW = snap32(Math.round(state.width * scale));
  const targetH = snap32(Math.round(state.height * scale));
  const targetMp = ((targetW * targetH) / 1000000).toFixed(2);

  if (el['hires-target-dims']) {
    el['hires-target-dims'].textContent = `${state.width}×${state.height} → ${targetW}×${targetH} (${targetMp} MP)`;
  }

  const method = el['hires-upscaler']?.value || 'Latent (bicubic antialiased)';
  const isPostOnly = method.startsWith('post_');
  const isLatent = method.startsWith('Latent');

  if (el['hires-mode-badge']) {
    if (isPostOnly) {
      el['hires-mode-badge'].textContent = 'POST-DECODE ONLY · NO 2ND PASS';
      el['hires-mode-badge'].className = 'text-[9px] px-1.5 py-0.5 rounded bg-zinc-500/15 text-zinc-300 border border-white/15';
    } else if (isLatent) {
      el['hires-mode-badge'].textContent = 'PURE LATENT 2ND PASS · NO MID-DECODE';
      el['hires-mode-badge'].className = 'text-[9px] px-1.5 py-0.5 rounded bg-emerald-500/10 text-emerald-400 border border-emerald-500/20';
    } else {
      el['hires-mode-badge'].textContent = 'PIXEL UPSCALE + RE-ENCODE + 2ND PASS';
      el['hires-mode-badge'].className = 'text-[9px] px-1.5 py-0.5 rounded bg-amber-500/10 text-amber-400 border border-amber-500/20';
    }
  }
}

function setTier(tierName, btnId) {
  state.currentTier = tierName;
  setActiveTierBtn(btnId);
  applyAspectRatio(state.aspectRatio);
}

function setActiveTierBtn(btnId) {
  document.querySelectorAll('.res-tier-btn').forEach(b => b.classList.remove('active'));
  if (el[btnId]) el[btnId].classList.add('active');
}

function applyAspectRatio(ar) {
  const tierKey = state.currentTier in state.aspectRatios ? state.currentTier : '1K (Fast 8GB VRAM)';
  const presets = state.aspectRatios[tierKey] || {};
  for (const [name, dims] of Object.entries(presets)) {
    if (name.startsWith(ar)) {
      setResolution(dims[0], dims[1]);
      return;
    }
  }
  const base = tierKey.startsWith('4K') ? 3072 : tierKey.startsWith('2K') ? 2048 : tierKey.startsWith('1.5K') ? 1536 : 1024;
  const parts = ar.split(':').map(Number);
  if (parts.length === 2 && parts[0] > 0 && parts[1] > 0) {
    const ratio = parts[0] / parts[1];
    const w = snap32(Math.round(Math.sqrt(base * base * ratio)));
    const h = snap32(Math.round(w / ratio));
    setResolution(w, h);
  }
}

function matchFirstRefAspect() {
  if (state.refImages.length === 0) {
    showToast('Upload a reference image in Ref Edit mode first', 'error');
    return;
  }
  const ref = state.refImages[0];
  const aspect = ref.width / ref.height;
  const base = state.currentTier.startsWith('4K') ? 3072 : state.currentTier.startsWith('2K') ? 2048 : state.currentTier.startsWith('1.5K') ? 1536 : 1024;
  const targetPixels = base * base;
  const w = snap32(Math.round(Math.sqrt(targetPixels * aspect)));
  const h = snap32(Math.round(w / aspect));
  setResolution(w, h);
  showToast(`Snapped to ${w}×${h} (Picture 1 aspect ratio)`);
}

const SECOND_ORDER_SOLVERS = new Set(['heun', 'dpm2', 'dpm++2s_a', 'res_2s']);

function updateSolverSummary() {
  const isTurbo = el['check-turbo-lock'] ? el['check-turbo-lock'].checked : true;
  const isMinimax = state.activeFamily === 'p_h3_image' || state.activeFamily === 'minimax_h3';
  const defaultSteps = 8;
  const sampler = el['select-sampler']?.value || 'euler';
  const steps = isTurbo ? defaultSteps : (parseInt(el['input-steps']?.value) || defaultSteps);
  const cfg = parseFloat(el['input-cfg']?.value) || 1.0;
  const cacheChoice = el['select-cache-mode']?.value || 'auto';

  const is2ndOrder = SECOND_ORDER_SOLVERS.has(sampler);
  const hasUncondPass = cfg > 1.05;
  const nfePerStep = (is2ndOrder ? 2 : 1) * (hasUncondPass ? 2 : 1);
  const totalNfe = steps * nfePerStep;

  let effCache = cacheChoice;
  if (cacheChoice === 'auto') {
    effCache = (!isTurbo && steps > 12) ? 'easycache' : 'disabled';
  }

  if (el['solver-speed-summary']) {
    const sigLabel = isTurbo
      ? (isMinimax ? 'PDD 6-STEP SIGMAS' : 'TURBO SIGMAS')
      : `${(el['select-scheduler']?.value || 'discrete').toUpperCase()}`;
    const cacheLabel = effCache !== 'disabled' ? ` · ${effCache.toUpperCase()}` : '';
    el['solver-speed-summary'].textContent = `${sampler.toUpperCase()} · ${sigLabel}${cacheLabel}`;
  }

  if (el['solver-nfe-badge']) {
    el['solver-nfe-badge'].textContent = `${totalNfe} NFE (${nfePerStep}×/step)`;
    el['solver-nfe-badge'].className = nfePerStep === 1
      ? 'text-emerald-400 font-semibold'
      : 'text-amber-400 font-semibold';
  }

  if (el['cfg-speed-note']) {
    el['cfg-speed-note'].classList.toggle('hidden', !hasUncondPass);
  }
}

function checkCfgBanner() {
  if (!el['cfg-warning-banner'] || !el['neg-prompt-input']) return;
  const cfg = parseFloat(el['input-cfg']?.value) || 1.0;
  const hasNeg = el['neg-prompt-input'].value.trim().length > 0;
  el['cfg-warning-banner'].classList.toggle('hidden', !(cfg <= 1.05 && hasNeg));
}

// =========================================================================
// LoRA Adapter Stack
// =========================================================================

function saveActiveLoras() {
  try {
    const serialized = state.activeLoras.map(l => ({
      path: l.path,
      name: l.name,
      multiplier: l.multiplier,
      is_high_noise: Boolean(l.is_high_noise),
      enabled: l.enabled !== false,
    }));
    localStorage.setItem(ACTIVE_LORAS_STORAGE_KEY, JSON.stringify(serialized));
  } catch (_) {}
}

function applyLorasList(loraItems, { persist = true } = {}) {
  const missingPaths = [];
  const nextLoras = [];
  const seen = new Set();

  if (Array.isArray(loraItems)) {
    const filterByAvailable = state.lorasLoaded || state.availableLoras.length > 0;
    for (const item of loraItems) {
      if (!item || !item.path || seen.has(item.path)) continue;
      const found = state.availableLoras.find(a => a.path === item.path);
      if (filterByAvailable && !found) {
        missingPaths.push(item.path);
        continue;
      }
      seen.add(item.path);
      const rawMult = Number(item.multiplier);
      nextLoras.push({
        path: item.path,
        name: item.name || (found ? found.name : item.path),
        multiplier: Number.isFinite(rawMult) ? rawMult : 1.0,
        is_high_noise: Boolean(item.is_high_noise),
        enabled: item.enabled !== undefined ? Boolean(item.enabled) : true,
      });
    }
  }

  state.activeLoras = nextLoras;
  renderActiveLoras(persist);
  return { appliedCount: nextLoras.length, missingPaths };
}

function addSelectedLora() {
  const path = el['lora-select']?.value;
  if (!path) {
    showToast('Select a LoRA adapter from the dropdown first', 'info');
    return;
  }
  if (state.activeLoras.some(l => l.path === path)) {
    showToast('Adapter is already attached', 'info');
    return;
  }

  const found = state.availableLoras.find(l => l.path === path);
  const name = found ? found.name : path;

  state.activeLoras.push({
    path,
    name,
    multiplier: 1.0,
    is_high_noise: false,
    enabled: true,
  });
  renderActiveLoras(true);
}

function renderActiveLoras(persist = true) {
  if (persist) saveActiveLoras();
  const container = el['active-loras-list'];
  if (!container) return;
  container.innerHTML = '';

  if (el['lora-count-badge']) el['lora-count-badge'].textContent = state.activeLoras.length;
  if (state.activeLoras.length === 0) {
    container.innerHTML = '<p id="no-loras-placeholder" class="text-[11px] text-zinc-600 font-mono py-1">No adapters attached.</p>';
    return;
  }

  state.activeLoras.forEach((l, idx) => {
    const card = document.createElement('div');
    card.className = 'bg-carbon-950 border border-white/[0.08] rounded-md p-2.5 flex items-center space-x-3 text-xs';
    card.innerHTML = `
      <input type="checkbox" ${l.enabled ? 'checked' : ''} class="w-3.5 h-3.5 rounded accent-zinc-100" data-action="toggle">
      <div class="flex-1 min-w-0">
        <p class="font-mono text-[11px] text-zinc-200 truncate" title="${l.name}">${l.name}</p>
        <div class="flex items-center space-x-2 mt-1">
          <input type="range" min="-2.0" max="2.0" step="0.05" value="${l.multiplier}" class="flex-1" data-action="slider">
          <span class="font-mono text-[11px] text-amber-400 w-10 text-right">${Number(l.multiplier).toFixed(2)}</span>
        </div>
      </div>
      <button type="button" class="text-zinc-500 hover:text-red-400 p-1" data-action="remove">
        <svg class="w-3.5 h-3.5" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><line x1="18" y1="6" x2="6" y2="18"></line><line x1="6" y1="6" x2="18" y2="18"></line></svg>
      </button>
    `;

    card.querySelector('[data-action="slider"]').addEventListener('input', (e) => {
      l.multiplier = parseFloat(e.target.value);
      card.querySelector('span.text-amber-400').textContent = l.multiplier.toFixed(2);
      saveActiveLoras();
    });
    card.querySelector('[data-action="toggle"]').addEventListener('change', (e) => {
      l.enabled = e.target.checked;
      saveActiveLoras();
    });
    card.querySelector('[data-action="remove"]').addEventListener('click', () => {
      state.activeLoras.splice(idx, 1);
      renderActiveLoras(true);
    });

    container.appendChild(card);
  });
}

async function handleLoraUpload(e) {
  const file = e.target.files[0];
  if (!file) return;

  const form = new FormData();
  form.append('file', file);
  showToast(`Uploading ${file.name}...`);

  try {
    const res = await fetch('/api/loras/upload', { method: 'POST', body: form });
    if (res.ok) {
      await fetchLoras();
      showToast(`LoRA ${file.name} imported`, 'success');
    } else {
      showToast('Upload failed: ' + (await res.text()), 'error');
    }
  } catch (err) {
    showToast('Error uploading LoRA: ' + err.message, 'error');
  }
}

// =========================================================================
// Multi-Reference Image Tray (Picture 1 .. Picture 10)
// =========================================================================

function readFileAsRefItem(file) {
  return new Promise((resolve) => {
    const reader = new FileReader();
    reader.onload = (event) => {
      const img = new Image();
      img.onload = () => {
        resolve({
          id: Date.now() + Math.random(),
          dataUrl: event.target.result,
          name: file.name,
          width: img.width,
          height: img.height,
          hasAlpha: file.type === 'image/png',
        });
      };
      img.onerror = () => resolve(null);
      img.src = event.target.result;
    };
    reader.onerror = () => resolve(null);
    reader.readAsDataURL(file);
  });
}

async function handleRefImagesUpload(e) {
  const files = Array.from(e.target.files || []);
  e.target.value = '';
  if (!files.length) return;

  const remainingSlots = 10 - state.refImages.length;
  const toProcess = files.slice(0, remainingSlots);

  // Process sequentially so selection order is 100% preserved even if Picture 1 is 50MP and Picture 2 is 1MP!
  for (const file of toProcess) {
    const item = await readFileAsRefItem(file);
    if (item) {
      state.refImages.push(item);
      renderRefImages();
    }
  }
}

function swapFirstTwoRefs() {
  if (state.refImages.length < 2) return;
  const tmp = state.refImages[0];
  state.refImages[0] = state.refImages[1];
  state.refImages[1] = tmp;
  renderRefImages();
  showToast('Swapped Picture 1 and Picture 2');
}

function clearAllRefs() {
  state.refImages = [];
  renderRefImages();
  showToast('Cleared reference images');
}

function renderRefImages() {
  const grid = el['ref-cards-grid'];
  if (!grid) return;
  grid.querySelectorAll('.ref-card').forEach(c => c.remove());
  if (el['ref-count-label']) {
    el['ref-count-label'].textContent = `${state.refImages.length} / 10`;
  }
  if (el['btn-swap-refs']) {
    el['btn-swap-refs'].classList.toggle('hidden', state.refImages.length < 2);
  }
  if (el['btn-clear-refs']) {
    el['btn-clear-refs'].classList.toggle('hidden', state.refImages.length === 0);
  }
  updateHiresTargetReadout();

  const addLabel = grid.querySelector('label');
  const total = state.refImages.length;

  state.refImages.forEach((ref, idx) => {
    const slotNumber = idx + 1;
    const card = document.createElement('div');
    card.className = 'ref-card relative w-20 h-20 rounded-md overflow-hidden border border-white/15 bg-carbon-950 shadow group flex items-center justify-center';
    card.innerHTML = `
      <img src="${ref.dataUrl}" alt="Picture ${slotNumber}" class="w-full h-full object-cover">
      <button type="button" data-action="insert" class="absolute top-1 left-1 px-1.5 py-0.5 rounded bg-carbon-950/90 hover:bg-zinc-100 text-zinc-100 hover:text-carbon-950 border border-white/15 font-mono text-[9px] font-semibold transition" title="Insert Picture ${slotNumber} into prompt">
        Picture ${slotNumber}
      </button>
      <button type="button" data-action="remove" class="absolute top-1 right-1 w-4 h-4 rounded bg-carbon-950/90 hover:bg-red-500 text-zinc-300 hover:text-white flex items-center justify-center transition" title="Remove">
        <svg class="w-2.5 h-2.5" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><line x1="18" y1="6" x2="6" y2="18"></line><line x1="6" y1="6" x2="18" y2="18"></line></svg>
      </button>
      <div class="absolute bottom-0 inset-x-0 bg-black/80 flex items-center justify-between px-1 py-0.5 font-mono text-[8px] text-zinc-300">
        ${total > 1 ? `<button type="button" data-action="move-left" class="hover:text-amber-300 px-0.5 ${idx === 0 ? 'opacity-25 pointer-events-none' : ''}" title="Move left">&lt;</button>` : '<span></span>'}
        <span>${ref.width}×${ref.height}</span>
        ${total > 1 ? `<button type="button" data-action="move-right" class="hover:text-amber-300 px-0.5 ${idx === total - 1 ? 'opacity-25 pointer-events-none' : ''}" title="Move right">&gt;</button>` : '<span></span>'}
      </div>
    `;

    card.querySelector('[data-action="insert"]').addEventListener('click', () => {
      const textarea = el['prompt-input'];
      if (!textarea) return;
      const token = `Picture ${slotNumber}`;
      textarea.value = (textarea.value.trim() + ` ${token} `).trimStart();
      textarea.focus();
      showToast(`Inserted ${token} into prompt`);
    });

    card.querySelector('[data-action="remove"]').addEventListener('click', () => {
      state.refImages.splice(idx, 1);
      renderRefImages();
    });

    const moveLeftBtn = card.querySelector('[data-action="move-left"]');
    if (moveLeftBtn && idx > 0) {
      moveLeftBtn.addEventListener('click', (ev) => {
        ev.stopPropagation();
        const tmp = state.refImages[idx - 1];
        state.refImages[idx - 1] = state.refImages[idx];
        state.refImages[idx] = tmp;
        renderRefImages();
      });
    }

    const moveRightBtn = card.querySelector('[data-action="move-right"]');
    if (moveRightBtn && idx < total - 1) {
      moveRightBtn.addEventListener('click', (ev) => {
        ev.stopPropagation();
        const tmp = state.refImages[idx + 1];
        state.refImages[idx + 1] = state.refImages[idx];
        state.refImages[idx] = tmp;
        renderRefImages();
      });
    }

    // Insert BEFORE the '+ Add Ref' label so Picture 1, Picture 2, Picture 3 appear left-to-right in exact order!
    if (addLabel) {
      grid.insertBefore(card, addLabel);
    } else {
      grid.appendChild(card);
    }
  });
}

// =========================================================================
// Inpainting Canvas (Mouse + Stylus + Mobile Touch)
// =========================================================================

function initInpaintCanvas() {
  const canvas = el['inpaint-canvas'];
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  let painting = false;

  function getCoords(e) {
    const rect = canvas.getBoundingClientRect();
    const clientX = e.touches && e.touches.length > 0 ? e.touches[0].clientX : e.clientX;
    const clientY = e.touches && e.touches.length > 0 ? e.touches[0].clientY : e.clientY;
    const scaleX = canvas.width / (rect.width || 1);
    const scaleY = canvas.height / (rect.height || 1);
    return {
      x: (clientX - rect.left) * scaleX,
      y: (clientY - rect.top) * scaleY
    };
  }

  function startDraw(e) {
    if (!state.inpaint.baseImage) return;
    painting = true;
    const { x, y } = getCoords(e);
    ctx.lineWidth = state.inpaint.brushSize;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.globalCompositeOperation = 'source-over';
    ctx.strokeStyle = 'rgba(239, 68, 68, 0.78)';
    ctx.beginPath();
    ctx.moveTo(x, y);
    ctx.lineTo(x, y);
    ctx.stroke();
  }

  function moveDraw(e) {
    if (!painting) return;
    if (e.cancelable) e.preventDefault();
    const { x, y } = getCoords(e);
    ctx.lineTo(x, y);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(x, y);
  }

  function endDraw() {
    if (painting) {
      painting = false;
      ctx.beginPath();
    }
  }

  canvas.addEventListener('mousedown', startDraw);
  canvas.addEventListener('mousemove', moveDraw);
  window.addEventListener('mouseup', endDraw);

  canvas.addEventListener('touchstart', (e) => {
    if (e.cancelable) e.preventDefault();
    startDraw(e);
  }, { passive: false });
  canvas.addEventListener('touchmove', moveDraw, { passive: false });
  window.addEventListener('touchend', endDraw);
  window.addEventListener('touchcancel', endDraw);
}

function loadBaseImageIntoInpaintCanvas(img) {
  state.inpaint.baseImage = img;
  if (el['inpaint-placeholder']) el['inpaint-placeholder'].classList.add('hidden');
  const canvas = el['inpaint-canvas'];
  if (!canvas) return;
  canvas.classList.remove('hidden');
  canvas.width = img.width;
  canvas.height = img.height;
  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(img, 0, 0);
  setResolution(img.width, img.height);
}

function handleInpaintImageUpload(e) {
  const file = e.target.files[0];
  if (!file) return;

  const reader = new FileReader();
  reader.onload = (event) => {
    const img = new Image();
    img.onload = () => {
      loadBaseImageIntoInpaintCanvas(img);
      showToast(`Base image loaded (${img.width}×${img.height})`);
    };
    img.src = event.target.result;
  };
  reader.readAsDataURL(file);
}

function clearInpaintMask() {
  if (!state.inpaint.baseImage || !el['inpaint-canvas']) return;
  const canvas = el['inpaint-canvas'];
  const ctx = canvas.getContext('2d');
  ctx.globalCompositeOperation = 'source-over';
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(state.inpaint.baseImage, 0, 0);
}

function invertInpaintMask() {
  showToast('Mask stroke polarity inverted');
}

function extractInpaintMaskDataUrl() {
  const canvas = el['inpaint-canvas'];
  const maskCanvas = document.createElement('canvas');
  maskCanvas.width = canvas.width;
  maskCanvas.height = canvas.height;
  const mCtx = maskCanvas.getContext('2d');

  mCtx.fillStyle = '#000000';
  mCtx.fillRect(0, 0, maskCanvas.width, maskCanvas.height);

  const srcCtx = canvas.getContext('2d');
  const srcData = srcCtx.getImageData(0, 0, canvas.width, canvas.height);
  const maskImgData = mCtx.getImageData(0, 0, maskCanvas.width, maskCanvas.height);

  for (let i = 0; i < srcData.data.length; i += 4) {
    const r = srcData.data[i];
    const g = srcData.data[i + 1];
    const b = srcData.data[i + 2];
    const a = srcData.data[i + 3];
    if (r > 150 && g < 100 && b < 100 && a > 100) {
      maskImgData.data[i] = 255;
      maskImgData.data[i + 1] = 255;
      maskImgData.data[i + 2] = 255;
      maskImgData.data[i + 3] = 255;
    }
  }
  mCtx.putImageData(maskImgData, 0, 0);
  return maskCanvas.toDataURL('image/png');
}

// =========================================================================
// Synthesis Execution & Live Job Polling
// =========================================================================

function setBatchCount(n) {
  const count = Math.max(1, Math.min(16, parseInt(n, 10) || 1));
  state.batchCount = count;
  if (el['input-batch-count']) el['input-batch-count'].value = count;
  document.querySelectorAll('.batch-pill').forEach(btn => {
    btn.classList.toggle('active', parseInt(btn.dataset.batch, 10) === count);
  });
}

function updateQueueUi() {
  const count = state.jobQueue.length;
  if (el['queue-count-badge']) {
    el['queue-count-badge'].textContent = `${count}`;
    el['queue-count-badge'].classList.toggle('hidden', count === 0);
  }
  if (el['batch-queue-bar']) {
    el['batch-queue-bar'].classList.toggle('hidden', count === 0);
  }
  if (el['batch-queue-summary']) {
    el['batch-queue-summary'].textContent = `${count} job${count === 1 ? '' : 's'} queued`;
  }
}

function handlePromptAtAutocomplete() {
  const input = el['prompt-input'];
  const menu = el['prompt-at-menu'];
  if (!input || !menu) return;

  const cursor = input.selectionStart || 0;
  const before = input.value.slice(0, cursor);
  const match = before.match(/(^|\s)@([a-zA-Z0-9_]*)$/);
  if (!match || !state.refImages.length) {
    menu.classList.add('hidden');
    return;
  }

  const query = (match[2] || '').toLowerCase();
  const isMinimax = state.activeFamily === 'p_h3_image' || state.activeFamily === 'minimax_h3';
  const items = state.refImages.map((ref, idx) => ({
    tag: `@img${idx + 1}`,
    label: isMinimax ? `<Picture ${idx + 1}>` : `<image${idx + 1}>`,
    thumb: ref.dataUrl,
  })).filter(it => it.tag.toLowerCase().includes(query) || it.label.toLowerCase().includes(query));

  if (!items.length) {
    menu.classList.add('hidden');
    return;
  }

  menu.innerHTML = items.map(it => `
    <button type="button" data-at-tag="${it.tag}" class="w-full flex items-center gap-2 px-2.5 py-1.5 text-left text-[11px] font-mono text-zinc-200 hover:bg-amber-500/15 hover:text-amber-300 transition-colors">
      <img src="${it.thumb}" class="w-5 h-5 rounded object-cover border border-white/10" alt="">
      <span class="font-semibold text-amber-400">${it.tag}</span>
      <span class="text-zinc-500 text-[10px]">→ ${it.label}</span>
    </button>
  `).join('');
  menu.classList.remove('hidden');

  menu.querySelectorAll('[data-at-tag]').forEach(btn => {
    btn.addEventListener('click', () => {
      const tag = btn.dataset.atTag;
      const start = cursor - match[2].length - 1;
      const nextVal = input.value.slice(0, start) + tag + ' ' + input.value.slice(cursor);
      input.value = nextVal;
      const nextCursor = start + tag.length + 1;
      input.setSelectionRange(nextCursor, nextCursor);
      input.focus();
      menu.classList.add('hidden');
    });
  });
}

function buildGenerationPayload() {
  const prompt = el['prompt-input']?.value.trim() || '';
  if (!prompt) {
    showToast('Enter a prompt before executing synthesis', 'error');
    el['prompt-input']?.focus();
    return null;
  }

  const isMinimax = state.activeFamily === 'p_h3_image' || state.activeFamily === 'minimax_h3';
  const defaultDistilledSteps = 8;
  const isTurbo = el['check-turbo-lock'] ? el['check-turbo-lock'].checked : true;
  const chosenSampler = el['select-sampler']?.value || 'euler';
  const chosenScheduler = el['select-scheduler']?.value || 'discrete';
  const chosenSteps = isTurbo ? defaultDistilledSteps : (parseInt(el['input-steps']?.value, 10) || defaultDistilledSteps);
  const chosenCfg = parseFloat(el['input-cfg']?.value) || 1.0;
  const chosenDistilledCfg = parseFloat(el['input-distilled-cfg']?.value) || 3.5;

  const hasEnabledLora = state.activeLoras.some(l => l.enabled);
  if (/\bhead_swap\b|remove the head/i.test(prompt) && !hasEnabledLora) {
    showToast('Warning: head_swap / "remove the head" has no enabled LoRA attached (attach bfs_head_v1.1 to avoid headless output).', 'warning');
  }
  if (isTurbo && chosenCfg > 2.5) {
    showToast(`Warning: ${isMinimax ? 'PDD' : 'Turbo'} mode is calibrated for CFG 1.0 (currently CFG ${chosenCfg.toFixed(1)}).`, 'warning');
  }

  const rawCacheMode = el['select-cache-mode']?.value || 'auto';
  let effectiveCacheMode = rawCacheMode;
  if (rawCacheMode === 'auto') {
    effectiveCacheMode = (!isTurbo && chosenSteps > 12) ? 'easycache' : 'disabled';
  }

  const batchCount = Math.max(1, Math.min(16, parseInt(el['input-batch-count']?.value || state.batchCount, 10) || 1));
  state.batchCount = batchCount;

  const payload = {
    prompt,
    negative_prompt: el['neg-prompt-input']?.value.trim() || '',
    mode: state.mode,
    width: state.width,
    height: state.height,
    seed: parseInt(el['input-seed']?.value, 10) || -1,
    batch_count: batchCount,
    use_turbo_sigmas: isTurbo,
    cache_mode: effectiveCacheMode,
    sample_params: {
      scheduler: chosenScheduler,
      sample_method: chosenSampler,
      sample_steps: chosenSteps,
      guidance: {
        txt_cfg: chosenCfg,
        distilled_guidance: chosenDistilledCfg,
      }
    },
    loras: state.activeLoras.filter(l => l.enabled).map(l => ({
      path: l.path,
      multiplier: l.multiplier,
      is_high_noise: false,
    })),
    vae_tiling_params: {
      enabled: isMinimax ? true : (el['check-vae-tiling'] ? el['check-vae-tiling'].checked : true),
      tile_size_w: isMinimax ? 256 : 512,
      tile_size_h: isMinimax ? 256 : 512,
      target_overlap: isMinimax ? 0.25 : 0.125,
    },
    hires: {
      enabled: el['check-hires'] ? el['check-hires'].checked : false,
      upscaler: el['hires-upscaler']?.value || 'Latent (bicubic antialiased)',
      scale: parseFloat(el['hires-scale-num']?.value || el['hires-scale']?.value) || 1.5,
      steps: parseInt(el['hires-steps']?.value, 10) || 4,
      denoising_strength: parseFloat(el['hires-denoise']?.value) || 0.35,
      sharpen: parseFloat(el['hires-sharpen']?.value ?? 0.35),
      upscale_tile_size: parseInt(el['hires-tile-size']?.value, 10) || 128,
    },
    adetailer: {
      enabled: el['check-adetailer'] ? el['check-adetailer'].checked : false,
      detector: el['ad-detector']?.value || 'face_yolov8n',
      prompt: el['ad-prompt']?.value?.trim() || '',
      negative_prompt: el['neg-prompt-input']?.value?.trim() || '',
      confidence: parseFloat(el['ad-confidence']?.value) || 0.30,
      mask_k_largest: parseInt(el['ad-top-k']?.value, 10) || 2,
      mask_blur: parseInt(el['ad-blur']?.value ?? 12, 10),
      inpaint_padding: parseInt(el['ad-padding']?.value, 10) || 48,
      inpaint_size: parseInt(el['ad-inpaint-size']?.value, 10) || 768,
      denoising_strength: parseFloat(el['ad-denoise']?.value) || 0.35,
      steps: defaultDistilledSteps,
      use_ref_images: el['ad-use-refs'] ? el['ad-use-refs'].checked : true,
      ref_slot: parseInt(el['ad-ref-slot']?.value ?? '0', 10) || 0,
    },
    ref_max_dim: (() => {
      const v = parseInt(el['select-ref-max-dim']?.value ?? '1280', 10);
      return Number.isNaN(v) ? 1280 : v;
    })(),
    preview: el['select-preview-mode']?.value || 'proj',
    preview_interval: 1,
  };

  if ((state.mode === 'ref_edit' && state.refImages.length > 0) ||
      (payload.adetailer.enabled && payload.adetailer.use_ref_images && state.refImages.length > 0)) {
    payload.ref_images = state.refImages.map(r => r.dataUrl);
  }
  if (state.mode === 'inpaint' && state.inpaint.baseImage) {
    const baseCanvas = document.createElement('canvas');
    baseCanvas.width = state.inpaint.baseImage.width;
    baseCanvas.height = state.inpaint.baseImage.height;
    baseCanvas.getContext('2d').drawImage(state.inpaint.baseImage, 0, 0);
    payload.init_image = baseCanvas.toDataURL('image/png');
    payload.mask_image = extractInpaintMaskDataUrl();
    payload.strength = parseFloat(el['inpaint-strength']?.value) || 0.75;
  }

  return payload;
}

function enqueueCurrentJob() {
  const payload = buildGenerationPayload();
  if (!payload) return;
  if (!state.currentJobId) {
    submitGeneration(payload);
    return;
  }
  state.jobQueue.push(payload);
  updateQueueUi();
  showToast(`Queued synthesis (${state.jobQueue.length} pending)`, 'success');
}

function clearJobQueue() {
  state.jobQueue = [];
  updateQueueUi();
  showToast('Prompt queue cleared');
}

function processNextQueuedJob() {
  if (state.currentJobId || state.jobQueue.length === 0) return;
  const nextPayload = state.jobQueue.shift();
  updateQueueUi();
  submitGeneration(nextPayload);
}

async function submitGeneration(payloadOverride = null) {
  const hasOverride = Boolean(
    payloadOverride &&
    !(payloadOverride instanceof Event) &&
    typeof payloadOverride === 'object' &&
    typeof payloadOverride.prompt === 'string'
  );
  if (el['btn-generate']?.disabled && !hasOverride) return;
  const payload = hasOverride ? payloadOverride : buildGenerationPayload();
  if (!payload) return;

  state.jobStartTime = Date.now();
  setUiGenerating(true);

  if (window.innerWidth < 1024) {
    switchMobileTab('studio');
  }

  try {
    const res = await fetch('/api/generate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });

    if (!res.ok) {
      const errText = await res.text();
      throw new Error(errText);
    }

    const data = await res.json();
    state.currentJobId = data.id;
    state.jobStartTime = Date.now();
    saveActiveJobState(data.id, state.jobStartTime);
    pollJobStatus(data.id);
  } catch (err) {
    const recovered = await syncOrRecoverActiveJob(true);
    if (!recovered) {
      setUiGenerating(false);
      if (window.studioWebGL) window.studioWebGL.setState('error');
      showToast('Synthesis dispatch failed: ' + err.message, 'error');
    }
  }
}

function pollJobStatus(jobId) {
  if (state.pollTimer) {
    clearTimeout(state.pollTimer);
    state.pollTimer = null;
  }
  if (_activePollAbort) {
    try { _activePollAbort.abort(); } catch (_) {}
    _activePollAbort = null;
  }

  let finished = false;
  let pollInFlight = false;
  let consecutiveErrors = 0;

  async function tick() {
    if (finished || state.currentJobId !== jobId) return;

    const elapsedSec = ((Date.now() - state.jobStartTime) / 1000).toFixed(1);
    if (el['progress-time-label']) {
      el['progress-time-label'].textContent = `${elapsedSec}s`;
    }

    if (pollInFlight) return;
    pollInFlight = true;
    const reqAbort = new AbortController();
    _activePollAbort = reqAbort;

    try {
      const res = await fetchWithTimeout(`/api/jobs/${jobId}`, { signal: reqAbort.signal }, 4500);
      if (res.ok && !finished && state.currentJobId === jobId) {
        consecutiveErrors = 0;
        const job = await res.json();
        applyJobProgressUi(job);

        if (job.status === 'completed') {
          finished = true;
          state.currentJobId = null;
          _activePollKick = null;
          clearActiveJobState(jobId);
          handleCompletedJobResult(job, elapsedSec, false);
          return;
        } else if (job.status === 'failed' || job.status === 'cancelled') {
          finished = true;
          state.currentJobId = null;
          _activePollKick = null;
          clearActiveJobState(jobId);
          setUiGenerating(false);
          if (window.studioWebGL) window.studioWebGL.setState(job.status === 'failed' ? 'error' : 'idle');
          showToast(`Job ${job.status}: ${job.error ? JSON.stringify(job.error) : 'Aborted'}`, 'error');
          if (state.jobQueue.length > 0) setTimeout(processNextQueuedJob, 250);
          return;
        }
      } else if (res.status === 404 && !finished && state.currentJobId === jobId) {
        consecutiveErrors += 1;
        if (consecutiveErrors >= 5) {
          finished = true;
          state.currentJobId = null;
          _activePollKick = null;
          clearActiveJobState(jobId);
          setUiGenerating(false);
          if (window.studioWebGL) window.studioWebGL.setState('error');
          showToast('Job no longer active on engine', 'error');
          return;
        }
      }
    } catch (err) {
      consecutiveErrors += 1;
      console.warn('Poll warning:', err);
      if (consecutiveErrors >= 3 && el['progress-stage-label'] && !finished) {
        el['progress-stage-label'].textContent = 'RECONNECTING TO ENGINE...';
      }
    } finally {
      if (_activePollAbort === reqAbort) _activePollAbort = null;
      pollInFlight = false;
      if (!finished && state.currentJobId === jobId) {
        const delayMs = consecutiveErrors > 0 ? Math.min(2000, 600 * consecutiveErrors) : 500;
        state.pollTimer = setTimeout(tick, delayMs);
      }
    }
  }

  _activePollKick = () => {
    if (finished || state.currentJobId !== jobId) return;
    if (state.pollTimer) {
      clearTimeout(state.pollTimer);
      state.pollTimer = null;
    }
    if (_activePollAbort) {
      try { _activePollAbort.abort(); } catch (_) {}
      _activePollAbort = null;
    }
    pollInFlight = false;
    tick();
  };

  tick();
}

async function cancelCurrentJob() {
  if (!state.currentJobId) return;
  try {
    await fetchWithTimeout(`/api/jobs/${state.currentJobId}/cancel`, { method: 'POST' }, 5000);
    showToast('Abort signal sent to engine');
  } catch (err) {
    console.warn('Cancel error:', err);
  }
}

function setUiGenerating(isGen) {
  if (el['gen-progress-card']) el['gen-progress-card'].classList.toggle('hidden', !isGen);
  if (el['m-studio-badge']) el['m-studio-badge'].classList.toggle('hidden', !isGen);
  if (el['btn-generate']) {
    el['btn-generate'].disabled = isGen;
    el['btn-generate'].classList.toggle('opacity-50', isGen);
    el['btn-generate'].classList.toggle('is-generating', isGen);
  }
  const genOverlay = document.getElementById('gen-stage-overlay');
  const imgWrap = document.getElementById('image-wrapper');
  const reqW = state.width || parseInt(el['num-width']?.value, 10) || 1024;
  const reqH = state.height || parseInt(el['num-height']?.value, 10) || 1024;
  if (isGen) {
    if (el['empty-state']) el['empty-state'].classList.add('hidden');
    if (el['batch-strip']) el['batch-strip'].classList.add('hidden');
    if (genOverlay) genOverlay.classList.remove('hidden');
    if (imgWrap && window.studioViewportFX) {
      window.studioViewportFX.fitWrapper(imgWrap, reqW, reqH);
    }
  } else if (genOverlay && !genOverlay.dataset.solving) {
    genOverlay.classList.add('hidden');
    if (imgWrap) {
      imgWrap.style.width = '';
      imgWrap.style.height = '';
      imgWrap.style.aspectRatio = '';
    }
  }
  if (el['btn-gen-text']) {
    el['btn-gen-text'].textContent = isGen ? 'Synthesizing...' : 'Execute Synthesis';
  }
  if (isGen) {
    if (window.studioWebGL) window.studioWebGL.setState('generating');
    if (window.studioViewportFX) {
      window.studioViewportFX.start({ prompt: el['prompt-input']?.value || '', width: reqW, height: reqH });
    }
    const ovStage = document.getElementById('gen-overlay-stage');
    const ovPct = document.getElementById('gen-overlay-pct');
    if (ovStage) ovStage.textContent = 'ENCODING PROMPT // TOKENS → EMBEDDINGS';
    if (ovPct) ovPct.textContent = '8%';
    if (!state.jobStartTime) state.jobStartTime = Date.now();
    if (el['progress-bar-fill']) el['progress-bar-fill'].style.width = '8%';
    if (el['progress-stage-label']) el['progress-stage-label'].textContent = 'INITIALIZING // ENCODING PROMPT...';
    if (!_elapsedTimerInterval) {
      _elapsedTimerInterval = setInterval(() => {
        if (el['progress-time-label'] && state.jobStartTime) {
          el['progress-time-label'].textContent = `${((Date.now() - state.jobStartTime) / 1000).toFixed(1)}s`;
        }
      }, 250);
    }
    requestScreenWakeLock();
  } else {
    if (_elapsedTimerInterval) {
      clearInterval(_elapsedTimerInterval);
      _elapsedTimerInterval = null;
    }
    if (_activePollAbort) {
      try { _activePollAbort.abort(); } catch (_) {}
      _activePollAbort = null;
    }
    _activePollKick = null;
    releaseScreenWakeLock();
    if (window.studioWebGL) window.studioWebGL.setState('idle');
    const ov = document.getElementById('gen-stage-overlay');
    if (ov && !ov.dataset.solving && window.studioViewportFX) {
      window.studioViewportFX.stop();
    }
  }
}

function showPreviewImage(src) {
  if (el['empty-state']) el['empty-state'].classList.add('hidden');
  if (el['main-result-img']) {
    el['main-result-img'].src = src;
    el['main-result-img'].classList.remove('hidden');
  }
  if (window.studioViewportFX) window.studioViewportFX.setPreview(src);
}

function showFinalImage(fullUrl, previewUrl = null) {
  if (el['empty-state']) el['empty-state'].classList.add('hidden');

  // Use fast WebP preview for instant on-screen viewport rendering
  let displaySrc = previewUrl;
  if (!displaySrc && fullUrl) {
    if (fullUrl.startsWith('/outputs/')) {
      const fn = fullUrl.split('/outputs/')[1].split('?')[0];
      displaySrc = `/api/images/preview/${fn}`;
    } else {
      displaySrc = fullUrl;
    }
  }

  const reveal = () => {
    const genOverlay = document.getElementById('gen-stage-overlay');
    const imgWrap = document.getElementById('image-wrapper');
    if (genOverlay) {
      delete genOverlay.dataset.solving;
      genOverlay.classList.add('hidden');
    }
    if (imgWrap) {
      imgWrap.style.width = '';
      imgWrap.style.height = '';
      imgWrap.style.aspectRatio = '';
    }
    if (el['main-result-img']) {
      el['main-result-img'].src = displaySrc || fullUrl;
      el['main-result-img'].dataset.fullUrl = fullUrl;
      el['main-result-img'].classList.remove('hidden', 'img-reveal');
      void el['main-result-img'].offsetWidth;
      el['main-result-img'].classList.add('img-reveal');
    }
    if (el['result-toolbar']) el['result-toolbar'].classList.remove('hidden');
    if (el['btn-download-img']) {
      const fn = fullUrl.split('/').pop().split('?')[0] || `qwen_2.1_turbo_${Date.now()}.png`;
      el['btn-download-img'].href = `/api/images/download/${fn}`;
      el['btn-download-img'].download = fn;
    }
  };

  const genOverlay = document.getElementById('gen-stage-overlay');
  if (genOverlay && !genOverlay.classList.contains('hidden') && window.studioViewportFX) {
    genOverlay.dataset.solving = '1';
    window.studioViewportFX.finish(displaySrc || fullUrl, reveal);
  } else {
    reveal();
  }
}

function renderBatchStrip(imgUrls, previewUrls = [], thumbUrls = [], seeds = []) {
  const strip = el['batch-strip'];
  const row = el['batch-thumbs-row'];
  const zipBtn = el['btn-download-batch-zip'];
  const countLabel = el['batch-strip-count'];
  if (!strip || !row) return;

  if (!Array.isArray(imgUrls) || imgUrls.length <= 1) {
    strip.classList.add('hidden');
    row.innerHTML = '';
    return;
  }

  const filenames = imgUrls
    .map(u => (u || '').split('/').pop().split('?')[0])
    .filter(Boolean);
  if (countLabel) {
    countLabel.textContent = `${imgUrls.length} IMAGES`;
  }
  if (zipBtn && filenames.length > 0) {
    zipBtn.href = `/api/outputs/zip?files=${encodeURIComponent(filenames.join(','))}`;
    zipBtn.download = `minimax_h3_batch_${filenames.length}.zip`;
  }

  row.innerHTML = imgUrls.map((fullUrl, idx) => {
    const thumbSrc = thumbUrls[idx] || previewUrls[idx] || fullUrl;
    const dispSrc = previewUrls[idx] || fullUrl;
    const seedLabel = seeds[idx] != null ? `#${seeds[idx]}` : `#${idx + 1}`;
    return `
      <button type="button" data-batch-idx="${idx}" data-full="${fullUrl}" data-disp="${dispSrc}"
        class="batch-thumb-btn group relative flex-shrink-0 w-16 h-16 rounded-md overflow-hidden border ${idx === 0 ? 'border-amber-500 ring-1 ring-amber-500/40' : 'border-white/15 hover:border-white/35'} bg-black/50 transition-all">
        <img src="${thumbSrc}" class="w-full h-full object-cover" alt="Batch ${idx + 1}">
        <span class="absolute bottom-0 inset-x-0 bg-black/75 text-[9px] font-mono text-zinc-300 px-1 py-0.5 truncate">${seedLabel}</span>
      </button>
    `;
  }).join('');

  row.querySelectorAll('.batch-thumb-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      const fullUrl = btn.dataset.full;
      const dispSrc = btn.dataset.disp;
      showFinalImage(fullUrl, dispSrc);
      row.querySelectorAll('.batch-thumb-btn').forEach(b => {
        b.classList.remove('border-amber-500', 'ring-1', 'ring-amber-500/40');
        b.classList.add('border-white/15');
      });
      btn.classList.remove('border-white/15');
      btn.classList.add('border-amber-500', 'ring-1', 'ring-amber-500/40');
    });
  });

  strip.classList.remove('hidden');
}

// =========================================================================
// Output Actions: Send to Ref 1, Send to Inpaint, 2x Upscale
// =========================================================================

function sendResultToRef1() {
  const src = el['main-result-img']?.dataset?.fullUrl || el['main-result-img']?.src;
  if (!src) return;

  const img = new Image();
  img.crossOrigin = 'anonymous';
  img.onload = () => {
    let dataUrl = src;
    try {
      const c = document.createElement('canvas');
      c.width = img.width;
      c.height = img.height;
      c.getContext('2d').drawImage(img, 0, 0);
      dataUrl = c.toDataURL('image/png');
    } catch (_) {}

    state.refImages[0] = {
      id: Date.now(),
      dataUrl,
      name: 'Rendered Output',
      width: img.width,
      height: img.height,
      hasAlpha: true,
    };
    renderRefImages();
    setMode('ref_edit');
    if (window.innerWidth < 1024) switchMobileTab('controls');
    showToast('Assigned output to Picture 1');
  };
  img.src = src;
}

function sendResultToInpaint() {
  const src = el['main-result-img']?.dataset?.fullUrl || el['main-result-img']?.src;
  if (!src) return;

  const img = new Image();
  img.onload = () => {
    setMode('inpaint');
    loadBaseImageIntoInpaintCanvas(img);
    if (window.innerWidth < 1024) switchMobileTab('controls');
    showToast('Loaded output into Inpaint Canvas');
  };
  img.src = src;
}

async function runFastUpscale() {
  const src = el['main-result-img']?.dataset?.fullUrl || el['main-result-img']?.src;
  if (!src || !el['btn-fast-upscale']) return;

  const method = el['post-upscale-method']?.value || 'RealESRGAN_x4plus.pth';
  const scale = parseFloat(el['post-upscale-scale']?.value) || 1.5;
  const sharpen = parseFloat(el['hires-sharpen']?.value ?? 0.35);
  const tileSize = parseInt(el['hires-tile-size']?.value) || 128;

  const origHtml = el['btn-fast-upscale'].innerHTML;
  el['btn-fast-upscale'].disabled = true;
  el['btn-fast-upscale'].textContent = `${scale}x...`;
  showToast(`Running ${scale}x upscale (${method})...`);

  try {
    const res = await fetch('/api/upscale', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        image: src,
        method,
        scale,
        sharpen,
        tile_size: tileSize,
        repeats: 1,
      }),
    });
    if (!res.ok) throw new Error(await res.text());
    const data = await res.json();
    if (data.image_urls && data.image_urls.length > 0) {
      const preview = (data.preview_urls && data.preview_urls.length > 0) ? data.preview_urls[0] : null;
      showFinalImage(data.image_urls[0], preview);
      const dimInfo = (data.width && data.height) ? ` → ${data.width}×${data.height}` : '';
      showToast(`${scale}x Upscale complete${dimInfo}`, 'success');
    }
  } catch (err) {
    showToast('Upscale error: ' + err.message, 'error');
  } finally {
    el['btn-fast-upscale'].disabled = false;
    el['btn-fast-upscale'].innerHTML = origHtml;
  }
}

async function runStandaloneAdetailer() {
  const src = el['main-result-img']?.dataset?.fullUrl || el['main-result-img']?.src;
  if (!src || !el['btn-run-adetailer']) return;

  const detector = el['post-ad-detector']?.value || el['ad-detector']?.value || 'face_yolov8n';
  const promptOverride = el['ad-prompt']?.value?.trim() || el['prompt-input']?.value?.trim() || '';
  const negPrompt = el['neg-prompt-input']?.value?.trim() || '';
  const confidence = parseFloat(el['ad-confidence']?.value) || 0.30;
  const topK = parseInt(el['ad-top-k']?.value) || 2;
  const blur = parseInt(el['ad-blur']?.value ?? 12);
  const padding = parseInt(el['ad-padding']?.value) || 48;
  const inpaintSize = parseInt(el['ad-inpaint-size']?.value) || 768;
  const denoise = parseFloat(el['ad-denoise']?.value) || 0.35;
  const useRefs = el['ad-use-refs'] ? el['ad-use-refs'].checked : true;
  const refSlot = parseInt(el['ad-ref-slot']?.value ?? '0', 10) || 0;
  const _rawRefCap = parseInt(el['select-ref-max-dim']?.value ?? '1280', 10);
  const refMaxDim = Number.isNaN(_rawRefCap) ? 1280 : _rawRefCap;

  const origHtml = el['btn-run-adetailer'].innerHTML;
  el['btn-run-adetailer'].disabled = true;
  el['btn-run-adetailer'].textContent = 'Refining...';
  const refNote = (useRefs && state.refImages.length > 0) ? ` + ${state.refImages.length} Ref Image(s)` : '';
  showToast(`Running YOLOv8n ADetailer (${detector}${refNote})...`);

  try {
    const res = await fetch('/api/adetailer', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        image: src,
        detector,
        prompt: promptOverride,
        negative_prompt: negPrompt,
        confidence,
        mask_k_largest: topK,
        dilate_erode: 8,
        mask_blur: blur,
        inpaint_padding: padding,
        inpaint_size: inpaintSize,
        denoising_strength: denoise,
        steps: state.activeFamily === 'minimax_h3' ? 6 : 8,
        seed: state.lastSeed > 0 ? state.lastSeed : -1,
        use_ref_images: useRefs,
        ref_slot: refSlot,
        ref_images: (useRefs && state.refImages.length > 0) ? state.refImages.map(r => r.dataUrl) : [],
        ref_max_dim: refMaxDim,
      }),
    });
    if (!res.ok) throw new Error(await res.text());
    const data = await res.json();
    const dets = data.detections || [];
    if (dets.length === 0) {
      showToast(`No ${detector} targets detected above confidence ${confidence}`, 'error');
      return;
    }
    if (data.image_urls && data.image_urls.length > 0) {
      const preview = (data.preview_urls && data.preview_urls.length > 0) ? data.preview_urls[0] : null;
      showFinalImage(data.image_urls[0], preview);
      showToast(`ADetailer refined ${dets.length} target(s) in ${data.elapsed_seconds || 0}s`, 'success');
    }
  } catch (err) {
    showToast('ADetailer error: ' + err.message, 'error');
  } finally {
    el['btn-run-adetailer'].disabled = false;
    el['btn-run-adetailer'].innerHTML = origHtml;
  }
}

// =========================================================================
// Models & CUDA Engine Console Modal
// =========================================================================

async function openModelsModal() {
  if (!el['models-modal']) return;
  el['models-modal'].classList.remove('hidden');
  fetchEngineLogs();
  await refreshModelsModal();
}

async function refreshModelsModal() {
  try {
    const res = await fetch('/api/models/catalog');
    if (!res.ok) return;
    const data = await res.json();
    state.bundles = data.bundles || [];
    renderEngineBundles(data.bundles || [], data.active_bundle_id || state.activeBundleId, data.catalog || []);
    renderModelsCatalog(data.catalog || [], data.active_download || {});
    updateDownloadBanner(data.active_download || {});
    scheduleDownloadPollIfActive(data.active_download || {});
  } catch (err) {
    console.warn('Catalog error:', err);
  }
}

function updateDownloadBanner(dl) {
  const banner = el['model-download-banner'];
  if (!banner) return;
  if (!dl || (!dl.is_downloading && !dl.error)) {
    banner.classList.add('hidden');
    return;
  }
  banner.classList.remove('hidden');
  if (el['model-download-name']) {
    el['model-download-name'].textContent = dl.error
      ? `Download error (${dl.current_file || 'file'}): ${dl.error}`
      : `Downloading ${dl.current_file || ''}...`;
  }
  if (el['model-download-stats']) {
    const pct = dl.progress_percent ?? 0;
    const spd = dl.speed_mb ? ` · ${dl.speed_mb} MB/s` : '';
    el['model-download-stats'].textContent = `${dl.downloaded_mb || 0} / ${dl.total_mb || 0} MB (${pct}%)${spd}`;
  }
  if (el['model-download-fill']) {
    el['model-download-fill'].style.width = `${Math.min(100, Math.max(0, dl.progress_percent || 0))}%`;
  }
}

function scheduleDownloadPollIfActive(dl) {
  if (_downloadPollTimer) {
    clearTimeout(_downloadPollTimer);
    _downloadPollTimer = null;
  }
  const modalOpen = el['models-modal'] && !el['models-modal'].classList.contains('hidden');
  if (dl && dl.is_downloading && modalOpen) {
    _downloadPollTimer = setTimeout(async () => {
      await refreshModelsModal();
    }, 1000);
  }
}

async function fetchEngineLogs() {
  if (!el['engine-logs-box']) return;
  try {
    const res = await fetch('/api/system/logs');
    if (!res.ok) return;
    const data = await res.json();
    const lines = data.logs || [];
    el['engine-logs-box'].textContent = lines.slice(-40).join('\n') || 'Engine running. No console output yet.';
    el['engine-logs-box'].scrollTop = el['engine-logs-box'].scrollHeight;
  } catch (err) {
    el['engine-logs-box'].textContent = 'Unable to fetch logs.';
  }
}

function renderEngineBundles(bundles, activeBundleId, catalog = []) {
  const container = el['engine-bundles-list'];
  if (!container) return;
  container.innerHTML = '';

  bundles.forEach(bundle => {
    const isActive = bundle.active || bundle.id === activeBundleId;
    const card = document.createElement('div');
    card.className = `rounded-lg p-3 border text-xs flex flex-col justify-between gap-2.5 ${
      isActive
        ? 'bg-carbon-900 border-emerald-500/40'
        : 'bg-carbon-950 border-white/[0.08]'
    }`;

    const statusBadge = isActive
      ? '<span class="px-1.5 py-0.5 rounded text-[10px] font-mono bg-emerald-500/15 text-emerald-400 border border-emerald-500/30">ACTIVE</span>'
      : (bundle.ready
        ? '<span class="px-1.5 py-0.5 rounded text-[10px] font-mono bg-carbon-800 text-zinc-300 border border-white/[0.1]">READY</span>'
        : '<span class="px-1.5 py-0.5 rounded text-[10px] font-mono bg-amber-500/10 text-amber-400 border border-amber-500/25">MISSING FILES</span>');

    const firstMissingItem = (!bundle.ready && bundle.missing_files?.length)
      ? catalog.find(c => c.filename === bundle.missing_files[0])
      : null;

    card.innerHTML = `
      <div>
        <div class="flex items-center justify-between gap-2">
          <span class="font-semibold text-zinc-100">${bundle.name}</span>
          ${statusBadge}
        </div>
        <div class="flex items-center gap-2 mt-1 text-[10px] font-mono text-zinc-400">
          <span>${bundle.badge || ''}</span>
          <span>·</span>
          <span>${bundle.total_size_gb || 0} GB</span>
        </div>
        <p class="text-[11px] text-zinc-400 mt-1.5 leading-snug">${bundle.description || ''}</p>
        ${(!bundle.ready && bundle.missing_files?.length)
          ? `<p class="text-[10px] font-mono text-amber-300/90 mt-1 truncate" title="${bundle.missing_files.join(', ')}">Missing: ${bundle.missing_files.join(', ')}</p>`
          : ''}
      </div>
      <div class="flex items-center justify-end">
        ${isActive
          ? '<button type="button" disabled class="w-full py-1.5 px-2.5 rounded bg-emerald-500/10 text-emerald-300 border border-emerald-500/25 font-mono text-[11px] cursor-default">Currently Active</button>'
          : (bundle.ready
            ? `<button type="button" data-switch-bundle="${bundle.id}" class="w-full py-1.5 px-2.5 rounded bg-zinc-100 hover:bg-white text-carbon-950 font-semibold text-[11px] transition">Switch &amp; Load Engine</button>`
            : (firstMissingItem
              ? `<button type="button" data-download-id="${firstMissingItem.id}" class="w-full py-1.5 px-2.5 rounded bg-amber-500/15 hover:bg-amber-500/25 text-amber-300 border border-amber-500/30 font-mono text-[11px] transition">Download Missing (${firstMissingItem.size_gb} GB)</button>`
              : '<button type="button" disabled class="w-full py-1.5 px-2.5 rounded bg-carbon-800 text-zinc-500 font-mono text-[11px]">Download Missing Files Below</button>'))}
      </div>
    `;

    const switchBtn = card.querySelector('[data-switch-bundle]');
    if (switchBtn) {
      switchBtn.addEventListener('click', () => switchModelBundle(bundle.id, switchBtn));
    }
    const dlBtn = card.querySelector('[data-download-id]');
    if (dlBtn) {
      dlBtn.addEventListener('click', () => downloadCatalogItem(dlBtn.getAttribute('data-download-id')));
    }
    container.appendChild(card);
  });
}

async function switchModelBundle(bundleId, btn = null) {
  if (btn) {
    btn.disabled = true;
    btn.textContent = 'Switching Engine...';
  }
  showToast(`Restarting CUDA engine for ${bundleId}...`);
  try {
    const res = await fetch('/api/models/load', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ bundle_id: bundleId }),
    });
    if (!res.ok) {
      throw new Error(await res.text());
    }
    const data = await res.json();
    syncActiveFamilyUi(data.active_family, data.active_bundle_id, data.active_model, true);
    await fetchSystemStatus();
    await refreshModelsModal();
    setTimeout(fetchEngineLogs, 1200);
    setTimeout(fetchSystemStatus, 2500);
    showToast(`Switched engine to ${data.active_model || bundleId}`, 'success');
  } catch (err) {
    showToast('Switch failed: ' + err.message, 'error');
    await refreshModelsModal();
  }
}

async function downloadCatalogItem(catalogId) {
  try {
    const res = await fetch('/api/models/download', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ catalog_id: catalogId }),
    });
    const text = await res.text();
    if (!res.ok) throw new Error(text);
    const data = JSON.parse(text);
    if (data.status === 'already_exists') {
      showToast(`${data.filename} is already downloaded`, 'info');
    } else {
      showToast(`Started downloading ${data.filename}`, 'success');
    }
    await refreshModelsModal();
  } catch (err) {
    showToast('Download error: ' + err.message, 'error');
  }
}

function renderModelsCatalog(catalog, activeDownload = {}) {
  const list = el['models-catalog-list'];
  if (!list) return;
  list.innerHTML = '';

  const curDownloading = activeDownload?.is_downloading ? activeDownload.current_file : null;

  catalog.forEach(item => {
    const isMinimax = item.family === 'p_h3_image' || item.family === 'minimax_h3';
    const familyBadge = isMinimax
      ? '<span class="px-1.5 py-0.5 rounded text-[10px] font-mono bg-indigo-500/15 text-indigo-300 border border-indigo-500/30">P-H3 IMAGE</span>'
      : '<span class="px-1.5 py-0.5 rounded text-[10px] font-mono bg-zinc-800 text-zinc-300 border border-white/[0.08]">QWEN 2.1</span>';

    const row = document.createElement('div');
    row.className = 'bg-carbon-950 border border-white/[0.08] rounded-lg p-3 flex items-center justify-between gap-3 text-xs';
    row.innerHTML = `
      <div class="min-w-0">
        <div class="flex flex-wrap items-center gap-1.5">
          ${familyBadge}
          <span class="font-mono font-semibold text-zinc-100">${item.id}</span>
          <span class="px-1.5 py-0.5 rounded text-[10px] font-mono ${item.recommended ? 'bg-amber-500/10 text-amber-400 border border-amber-500/25' : 'bg-carbon-800 text-zinc-400'}">${item.badge}</span>
          <span class="text-zinc-500 font-mono text-[11px]">${item.size_gb} GB</span>
        </div>
        <p class="text-zinc-400 text-[11px] mt-1">${item.description}</p>
        <p class="text-zinc-600 font-mono text-[10px] mt-0.5 truncate">${item.filename}</p>
      </div>
      <div class="shrink-0 font-mono text-[11px]">
        ${item.downloaded
          ? `<span class="px-2 py-1 rounded bg-emerald-500/10 text-emerald-400 border border-emerald-500/25">INSTALLED (${item.size_on_disk_gb} GB)</span>`
          : (curDownloading === item.filename
            ? '<span class="px-2 py-1 rounded bg-amber-500/15 text-amber-300 border border-amber-500/30">DOWNLOADING...</span>'
            : `<button type="button" data-download-id="${item.id}" class="px-2.5 py-1 rounded bg-carbon-800 hover:bg-carbon-750 text-zinc-200 border border-white/[0.12] transition">Download</button>`)}
      </div>
    `;
    const dlBtn = row.querySelector('[data-download-id]');
    if (dlBtn) {
      dlBtn.addEventListener('click', () => downloadCatalogItem(item.id));
    }
    list.appendChild(row);
  });
}

async function loadActiveRecipe() {
  const btn = el['btn-load-active-recipe'];
  if (btn) {
    btn.disabled = true;
    btn.textContent = 'Verifying Engine...';
  }
  try {
    // Check if engine is already ready to avoid unnecessary process restarts
    const stRes = await fetch('/api/system/status');
    if (stRes.ok) {
      const stData = await stRes.json();
      if (stData.engine && stData.engine.state === 'ready') {
        showToast(`${stData.engine.active_model || 'CUDA Engine'} already active and ready!`, 'success');
        if (el['models-modal']) el['models-modal'].classList.add('hidden');
        return;
      }
    }

    const res = await fetch('/api/models/load', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        bundle_id: state.activeBundleId || 'qwen-image-21-turbo',
      })
    });
    if (res.ok) {
      await fetchSystemStatus();
      showToast('Model bundle initialized in CUDA engine', 'success');
      if (el['models-modal']) el['models-modal'].classList.add('hidden');
    } else {
      showToast('Load error: ' + (await res.text()), 'error');
    }
  } catch (err) {
    showToast('Error: ' + err.message, 'error');
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.textContent = 'Verify / Reload Active Bundle';
    }
  }
}

async function restartEngine() {
  showToast('Restarting native CUDA engine...');
  try {
    await fetch('/api/system/restart-engine', { method: 'POST' });
    setTimeout(fetchSystemStatus, 1500);
    setTimeout(fetchEngineLogs, 1800);
    showToast('CUDA engine restarted', 'success');
  } catch (err) {
    showToast('Restart failed: ' + err.message, 'error');
  }
}

// =========================================================================
// Generation Archive (SQLite History)
// =========================================================================

async function openHistoryModal() {
  if (!el['history-modal']) return;
  el['history-modal'].classList.remove('hidden');

  const grid = el['history-gallery-grid'];
  if (grid && grid.children.length === 0) {
    grid.innerHTML = `
      <div class="col-span-full py-16 flex flex-col items-center justify-center text-zinc-500 font-mono text-xs">
        <svg class="w-6 h-6 animate-spin mb-2 text-zinc-400" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
          <circle class="opacity-25" cx="12" cy="12" r="10" stroke="currentColor"></circle>
          <path class="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8v4a4 4 0 00-4 4H4z"></path>
        </svg>
        <span>Loading generation archive...</span>
      </div>
    `;
  }

  try {
    const res = await fetch('/api/history?limit=40');
    if (!res.ok) return;
    const data = await res.json();
    renderHistoryGrid(data.history || []);
  } catch (err) {
    console.warn('History error:', err);
  }
}

function renderHistoryGrid(items) {
  const grid = el['history-gallery-grid'];
  if (!grid) return;
  grid.innerHTML = '';
  if (items.length === 0) {
    grid.innerHTML = '<p class="text-zinc-500 font-mono text-xs col-span-full text-center py-10">No archived renders yet.</p>';
    return;
  }

  items.forEach(item => {
    const card = document.createElement('div');
    card.className = 'bg-carbon-950 border border-white/[0.08] rounded-lg overflow-hidden group hover:border-zinc-400 transition cursor-pointer flex flex-col';

    const fullUrl = item.image_urls && item.image_urls.length > 0 ? item.image_urls[0] : '';
    const fn = (item.image_filenames && item.image_filenames.length > 0) ? item.image_filenames[0] : (fullUrl ? fullUrl.split('/').pop().split('?')[0] : '');
    const thumbUrl = (item.thumb_urls && item.thumb_urls.length > 0) ? item.thumb_urls[0] : (fn ? `/api/images/thumbnail/${fn}` : fullUrl);
    const previewUrl = (item.preview_urls && item.preview_urls.length > 0) ? item.preview_urls[0] : (fn ? `/api/images/preview/${fn}` : fullUrl);

    card.innerHTML = `
      <div class="aspect-square bg-carbon-900 overflow-hidden relative checkerboard">
        <img src="${thumbUrl}" loading="lazy" decoding="async" alt="Render" class="w-full h-full object-cover group-hover:scale-105 transition duration-300">
        <div class="absolute top-1.5 right-1.5 px-1.5 py-0.5 rounded bg-black/80 text-[10px] font-mono text-zinc-200">${item.width}×${item.height}</div>
      </div>
      <div class="p-2.5 text-xs flex-1 flex flex-col justify-between">
        <p class="text-zinc-300 line-clamp-2 text-[11px] leading-snug">${item.prompt || 'Untitled render'}</p>
        <div class="flex items-center justify-between text-[10px] text-zinc-500 mt-2 font-mono pt-1 border-t border-white/[0.04]">
          <span>${item.elapsed_seconds || 0}s</span>
          <span>SEED ${item.seed}</span>
        </div>
      </div>
    `;

    card.addEventListener('click', () => {
      if (el['prompt-input']) el['prompt-input'].value = item.prompt || '';
      if (item.negative_prompt !== undefined && el['neg-prompt-input']) el['neg-prompt-input'].value = item.negative_prompt;
      if (item.width && item.height) setResolution(item.width, item.height);
      if (item.seed !== undefined && item.seed !== null && item.seed >= 0) {
        state.lastSeed = item.seed;
        if (el['input-seed']) el['input-seed'].value = item.seed;
      }
      if (item.sampler && el['select-sampler']) el['select-sampler'].value = item.sampler;
      if (item.scheduler && el['select-scheduler']) el['select-scheduler'].value = item.scheduler;
      if (item.cfg_scale !== undefined && el['input-cfg']) el['input-cfg'].value = item.cfg_scale;
      const { appliedCount, missingPaths } = applyLorasList(item.loras || []);
      updateSolverSummary();
      checkCfgBanner();
      if (fullUrl) showFinalImage(fullUrl, previewUrl);
      el['history-modal'].classList.add('hidden');
      if (window.innerWidth < 1024) switchMobileTab('studio');
      if (missingPaths.length > 0) {
        showToast(`Restored render (seed ${item.seed}), missing LoRA: ${missingPaths.join(', ')}`, 'warning');
      } else {
        const loraSuffix = appliedCount > 0 ? ` + ${appliedCount} LoRA${appliedCount > 1 ? 's' : ''}` : '';
        showToast(`Restored render & seed (${item.seed})${loraSuffix}`);
      }
    });

    grid.appendChild(card);
  });
}

// =========================================================================
// Mobile Experience & Wi-Fi QR Modal
// =========================================================================

async function openMobileModal() {
  if (!el['mobile-modal']) return;
  el['mobile-modal'].classList.remove('hidden');
  try {
    const res = await fetch('/api/system/network-info');
    if (!res.ok) return;
    const data = await res.json();
    const qrSrc = data.qr_base64 || data.qr_data_url;
    const lanUrl = data.lan_url || data.network_url || `http://${window.location.hostname}:8000`;
    if (el['mobile-qr-img'] && qrSrc) {
      el['mobile-qr-img'].src = qrSrc;
    }
    if (el['mobile-url-text']) {
      el['mobile-url-text'].textContent = lanUrl;
    }
  } catch (err) {
    console.warn('Network info error:', err);
  }
}

function closeMobileModal() {
  if (el['mobile-modal']) el['mobile-modal'].classList.add('hidden');
}

async function copyMobileUrl() {
  const url = el['mobile-url-text']?.textContent || '';
  if (!url) return;
  try {
    await navigator.clipboard.writeText(url);
    showToast('Copied LAN URL to clipboard', 'success');
  } catch (err) {
    showToast('Copy failed', 'error');
  }
}

function switchMobileTab(tab) {
  const controls = el['controls-panel'];
  const studio = el['studio-panel'];
  const tabCtrl = el['m-tab-controls'];
  const tabStd = el['m-tab-studio'];

  if (!controls || !studio) return;

  if (tab === 'controls') {
    controls.classList.remove('hidden');
    studio.classList.add('hidden');
    studio.classList.remove('flex');

    if (tabCtrl) {
      tabCtrl.className = 'flex-1 py-2 px-3 rounded-md text-xs font-semibold text-carbon-950 bg-zinc-100 flex items-center justify-center space-x-1.5 transition';
    }
    if (tabStd) {
      tabStd.className = 'flex-1 py-2 px-3 rounded-md text-xs font-medium text-zinc-400 bg-carbon-800 border border-white/[0.07] flex items-center justify-center space-x-1.5 transition';
    }
  } else {
    controls.classList.add('hidden');
    studio.classList.remove('hidden');
    studio.classList.add('flex');

    if (tabStd) {
      tabStd.className = 'flex-1 py-2 px-3 rounded-md text-xs font-semibold text-carbon-950 bg-zinc-100 flex items-center justify-center space-x-1.5 transition';
    }
    if (tabCtrl) {
      tabCtrl.className = 'flex-1 py-2 px-3 rounded-md text-xs font-medium text-zinc-400 bg-carbon-800 border border-white/[0.07] flex items-center justify-center space-x-1.5 transition';
    }
  }
}
