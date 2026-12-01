/**
 * Studio Viewport Synthesis FX — Industrial Precision Canvas + WebGL Grain Engine
 * Phase 1 (Text Encoding): Procedural streaming matrix of ALL prompt tokens -> token IDs -> embedding floats -> latent bars.
 * Phase 2 (Image Sampling): Literal fine pixel-grain synthesis (~4,000–8,500 individual pixel particles) using live preview frames
 *                           or a Carbon/Zinc/Amber/Emerald latent grain field when live previews are unavailable (e.g. DGL jobs).
 * Phase 3 (Hires / Upscale): Multi-tile super-resolution sweep with 2x2 sub-pixel quad subdivision & Emerald lock corners.
 * Phase 4 (ADetailer): Precision YOLOv8n radar scanline + locked corner-bracket ROI with localized inpaint micro-grain refinement.
 * Strictly uses the existing Carbon (#070709 / #0f1014), Zinc (#e4e4e7 / #a1a1aa), Amber (#f59e0b), Emerald (#10b981) palette.
 */
(function () {
  'use strict';

  const NOOP = {
    start: () => {},
    setStage: () => {},
    setPreview: () => {},
    finish: (_, cb) => cb && cb(),
    stop: () => {},
    fitWrapper: () => {},
  };

  const matrixCanvas = document.getElementById('gen-stage-canvas');
  const grainCanvas = document.getElementById('gen-grain-canvas');
  if (!matrixCanvas) {
    window.studioViewportFX = NOOP;
    return;
  }
  const mCtx = matrixCanvas.getContext('2d', { alpha: false });
  if (!mCtx) {
    window.studioViewportFX = NOOP;
    return;
  }

  const reducedMotion = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  // WebGL1 Point Renderer for literal fine pixel grains (falls back to 2D fillRect if unavailable)
  let gl = null;
  let glProg = null;
  let glPosBuf = null;
  let glColBuf = null;
  let glLoc = null;

  function initGrainWebGL() {
    if (!grainCanvas || gl) return !!gl;
    const ctx = grainCanvas.getContext('webgl', {
      alpha: false,
      antialias: false,
      depth: false,
      stencil: false,
      powerPreference: 'low-power',
    }) || grainCanvas.getContext('experimental-webgl');
    if (!ctx) return false;

    const VS = `
      attribute vec2 a_pos;
      attribute vec3 a_col;
      uniform float u_pt_size;
      varying vec3 v_col;
      void main() {
        v_col = a_col;
        gl_Position = vec4(a_pos.x * 2.0 - 1.0, 1.0 - a_pos.y * 2.0, 0.0, 1.0);
        gl_PointSize = u_pt_size;
      }
    `;
    const FS = `
      precision mediump float;
      varying vec3 v_col;
      void main() {
        gl_FragColor = vec4(v_col, 1.0);
      }
    `;
    const compile = (type, src) => {
      const s = ctx.createShader(type);
      ctx.shaderSource(s, src);
      ctx.compileShader(s);
      if (!ctx.getShaderParameter(s, ctx.COMPILE_STATUS)) {
        ctx.deleteShader(s);
        return null;
      }
      return s;
    };
    const vs = compile(ctx.VERTEX_SHADER, VS);
    const fs = compile(ctx.FRAGMENT_SHADER, FS);
    if (!vs || !fs) return false;

    const prog = ctx.createProgram();
    ctx.attachShader(prog, vs);
    ctx.attachShader(prog, fs);
    ctx.linkProgram(prog);
    if (!ctx.getProgramParameter(prog, ctx.LINK_STATUS)) return false;

    ctx.useProgram(prog);
    gl = ctx;
    glProg = prog;
    glPosBuf = ctx.createBuffer();
    glColBuf = ctx.createBuffer();
    glLoc = {
      aPos: ctx.getAttribLocation(prog, 'a_pos'),
      aCol: ctx.getAttribLocation(prog, 'a_col'),
      uPtSize: ctx.getUniformLocation(prog, 'u_pt_size'),
    };
    return true;
  }

  const state = {
    active: false,
    finishing: false,
    mode: 'encoding', // 'encoding' | 'grains' | 'hires' | 'adetailer'
    rafId: 0,
    t0: 0,
    modeT0: 0,
    lastShuffleAt: 0,
    progress: 0.05,
    targetProgress: 0.08,
    aspect: 1.0,
    tokens: [],
    tokenCursor: 0,
    cells: [], // [{ cycleNum, tokenText }]
    previewImg: null,
    grains: null, // { cols, rows, count, homeX, homeY, curX, curY, tx, ty, lockThresh, posArr, colArr }
    stageMeta: {
      message: '',
      pass: 1,
      completed: 0,
      total: 0,
      detector: 'YOLOv8n',
    },
    adParticles: [], // micro-grain particles inside ADetailer ROI
    sampleCanvas: document.createElement('canvas'),
    sampleCtx: null,
    onFinishCb: null,
    finishStartedAt: 0,
    cssW: 512,
    cssH: 512,
  };
  state.sampleCtx = state.sampleCanvas.getContext('2d', { willReadFrequently: true });

  function tokenizePrompt(prompt) {
    const raw = (prompt || '').trim();
    if (!raw) {
      return ['LATENT', 'PROMPT', 'EMBED', 'VECTOR', 'TOKEN', 'ATTN', 'SPACE', 'FLOW', 'QWEN', '2.1', 'STEP', 'NOISE'];
    }
    const parts = raw
      .replace(/<Picture\s+(\d+)>/gi, 'PIC_$1')
      .split(/[\s,.;:!?()[\]{}"']+/)
      .filter(Boolean);
    return parts.length ? parts : ['LATENT', 'PROMPT', 'EMBED', 'VECTOR'];
  }

  function hashStr(s) {
    let h = 2166136261;
    for (let i = 0; i < s.length; i++) {
      h ^= s.charCodeAt(i);
      h = Math.imul(h, 16777619);
    }
    return h >>> 0;
  }

  function fitWrapper(imgWrap, reqW, reqH) {
    if (!imgWrap) return;
    const aspect = Math.max(0.25, Math.min(4.0, (reqW || 1024) / Math.max(1, reqH || 1024)));
    state.aspect = aspect;
    const isMobile = window.innerWidth < 1024;
    const stageParent = imgWrap.parentElement;
    const availW = Math.max(240, (stageParent ? stageParent.clientWidth : window.innerWidth) - (isMobile ? 24 : 64));
    const maxW = Math.min(availW, isMobile ? 540 : 720);
    const maxH = Math.max(260, Math.floor(window.innerHeight * (isMobile ? 0.58 : 0.72)));

    let fitW = maxW;
    let fitH = fitW / aspect;
    if (fitH > maxH) {
      fitH = maxH;
      fitW = fitH * aspect;
    }
    fitW = Math.max(200, Math.round(fitW));
    fitH = Math.max(200, Math.round(fitH));

    imgWrap.style.width = `${fitW}px`;
    imgWrap.style.height = `${fitH}px`;
    imgWrap.style.aspectRatio = `${aspect.toFixed(4)}`;
  }

  function resizeCanvases() {
    const parent = matrixCanvas.parentElement;
    const w = Math.max(200, parent ? parent.clientWidth : 480);
    const h = Math.max(200, parent ? parent.clientHeight : 480);
    const dpr = Math.min(window.devicePixelRatio || 1, 2);

    if (state.cssW !== w || state.cssH !== h || matrixCanvas.width !== Math.floor(w * dpr) || matrixCanvas.height !== Math.floor(h * dpr)) {
      state.cssW = w;
      state.cssH = h;
      matrixCanvas.width = Math.floor(w * dpr);
      matrixCanvas.height = Math.floor(h * dpr);
      mCtx.setTransform(dpr, 0, 0, dpr, 0, 0);

      if (grainCanvas) {
        grainCanvas.width = Math.floor(w * dpr);
        grainCanvas.height = Math.floor(h * dpr);
        if (gl) gl.viewport(0, 0, grainCanvas.width, grainCanvas.height);
      }
    }
  }

  function show2DCanvas() {
    if (grainCanvas) grainCanvas.classList.add('hidden');
    matrixCanvas.classList.remove('hidden');
  }

  function showGrainCanvas() {
    if (grainCanvas) {
      initGrainWebGL();
      grainCanvas.classList.remove('hidden');
    }
    matrixCanvas.classList.add('hidden');
  }

  function switchMode(newMode) {
    if (state.mode !== newMode) {
      state.mode = newMode;
      state.modeT0 = performance.now();
    }
    resizeCanvases();
    if (newMode === 'grains') {
      showGrainCanvas();
    } else {
      show2DCanvas();
    }
  }

  // =========================================================================
  // Phase 2: WebGL Fine Pixel-Grain Synthesis
  // =========================================================================

  function initGrains(img) {
    const aspect = (img && img.naturalWidth && img.naturalHeight)
      ? (img.naturalWidth / img.naturalHeight)
      : state.aspect;

    const isMobile = window.innerWidth < 768;
    const maxSide = isMobile ? 74 : 96;
    let cols, rows;
    if (aspect >= 1) {
      cols = maxSide;
      rows = Math.max(32, Math.round(maxSide / aspect));
    } else {
      rows = maxSide;
      cols = Math.max(32, Math.round(maxSide * aspect));
    }
    const count = cols * rows;

    const homeX = new Float32Array(count);
    const homeY = new Float32Array(count);
    const curX = new Float32Array(count);
    const curY = new Float32Array(count);
    const tx = new Float32Array(count);
    const ty = new Float32Array(count);
    const lockThresh = new Float32Array(count);
    const posArr = new Float32Array(count * 2);
    const colArr = new Float32Array(count * 3);

    const perm = new Int32Array(count);
    for (let i = 0; i < count; i++) perm[i] = i;
    for (let i = count - 1; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1));
      const tmp = perm[i];
      perm[i] = perm[j];
      perm[j] = tmp;
    }

    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const i = r * cols + c;
        const hx = (c + 0.5) / cols;
        const hy = (r + 0.5) / rows;
        homeX[i] = hx;
        homeY[i] = hy;

        const pIdx = perm[i];
        const px = ((pIdx % cols) + 0.5) / cols;
        const py = (Math.floor(pIdx / cols) + 0.5) / rows;
        curX[i] = px;
        curY[i] = py;
        tx[i] = px;
        ty[i] = py;

        const wave = 0.5 + 0.25 * Math.sin(hx * 7.5 + hy * 5.2) * Math.cos(hy * 6.3 - hx * 4.1);
        lockThresh[i] = Math.min(0.96, Math.max(0.06, wave * 0.45 + Math.random() * 0.55));
      }
    }

    state.grains = { cols, rows, count, homeX, homeY, curX, curY, tx, ty, lockThresh, posArr, colArr };
    if (img) {
      sampleImageColors(img);
    } else {
      fillProceduralGrainColors();
    }
  }

  function fillProceduralGrainColors() {
    if (!state.grains) return;
    const { count, homeX, homeY, colArr } = state.grains;
    for (let i = 0; i < count; i++) {
      const hx = homeX[i];
      const hy = homeY[i];
      const c = i * 3;
      const n = Math.random();
      const dx = hx - 0.5;
      const dy = hy - 0.45;
      const radial = Math.exp(-(dx * dx + dy * dy) * 5.0);
      const wave = 0.5 + 0.5 * Math.sin(hx * 9.0 + hy * 6.5) * Math.cos(hy * 8.0 - hx * 5.0);
      const lum = 0.05 + radial * 0.145 + wave * 0.055 + n * 0.065;

      if (n > 0.94 && radial > 0.22) {
        const k = 0.45 + radial * 0.52;
        colArr[c] = Math.min(1, 0.96 * k);
        colArr[c + 1] = Math.min(1, 0.62 * k);
        colArr[c + 2] = Math.min(1, 0.06 * k);
      } else if (n < 0.035 && wave > 0.52) {
        const k = 0.36 + wave * 0.46;
        colArr[c] = Math.min(1, 0.06 * k);
        colArr[c + 1] = Math.min(1, 0.72 * k);
        colArr[c + 2] = Math.min(1, 0.50 * k);
      } else {
        colArr[c] = lum * 0.94;
        colArr[c + 1] = lum * 0.96;
        colArr[c + 2] = lum * 1.04;
      }
    }
  }

  function sampleImageColors(img) {
    if (!state.grains || !state.sampleCtx || !img) return;
    const { cols, rows, count, colArr } = state.grains;
    state.sampleCanvas.width = cols;
    state.sampleCanvas.height = rows;
    state.sampleCtx.drawImage(img, 0, 0, cols, rows);
    const data = state.sampleCtx.getImageData(0, 0, cols, rows).data;
    for (let i = 0; i < count; i++) {
      const o = i * 4;
      const c = i * 3;
      colArr[c] = data[o] / 255;
      colArr[c + 1] = data[o + 1] / 255;
      colArr[c + 2] = data[o + 2] / 255;
    }
  }

  function reshuffleUnlockedGrains() {
    if (!state.grains || state.finishing) return;
    const { count, tx, ty, lockThresh } = state.grains;
    const effProg = state.progress;
    const unlocked = [];
    for (let i = 0; i < count; i++) {
      if (lockThresh[i] > effProg) unlocked.push(i);
    }
    const swaps = Math.min(unlocked.length >> 1, 220);
    for (let s = 0; s < swaps; s++) {
      const a = unlocked[Math.floor(Math.random() * unlocked.length)];
      const b = unlocked[Math.floor(Math.random() * unlocked.length)];
      if (a === b) continue;
      const tmpX = tx[a];
      const tmpY = ty[a];
      tx[a] = tx[b];
      ty[a] = ty[b];
      tx[b] = tmpX;
      ty[b] = tmpY;
    }
  }

  function drawGrains(now) {
    if (!state.grains) return;
    if (!state.finishing && now - state.lastShuffleAt > 240) {
      state.lastShuffleAt = now;
      reshuffleUnlockedGrains();
    }

    const { cols, rows, count, homeX, homeY, curX, curY, tx, ty, lockThresh, posArr, colArr } = state.grains;
    const effProg = state.finishing ? 1.0 : state.progress;
    const springLock = state.finishing ? 0.26 : 0.16;
    const springDrift = 0.08;

    let maxErr = 0;
    for (let i = 0; i < count; i++) {
      const isLocked = state.finishing || lockThresh[i] <= effProg;
      const goalX = isLocked ? homeX[i] : tx[i];
      const goalY = isLocked ? homeY[i] : ty[i];
      const k = isLocked ? springLock : springDrift;
      curX[i] += (goalX - curX[i]) * k;
      curY[i] += (goalY - curY[i]) * k;

      const p = i * 2;
      posArr[p] = curX[i];
      posArr[p + 1] = curY[i];

      if (state.finishing) {
        maxErr = Math.max(maxErr, Math.abs(curX[i] - homeX[i]), Math.abs(curY[i] - homeY[i]));
      }
    }

    if (gl && grainCanvas) {
      gl.clearColor(0.027, 0.027, 0.035, 1.0);
      gl.clear(gl.COLOR_BUFFER_BIT);

      const ptW = grainCanvas.width / cols;
      const ptH = grainCanvas.height / rows;
      const ptSize = Math.max(2.0, Math.ceil(Math.max(ptW, ptH)) + 0.75);
      gl.uniform1f(glLoc.uPtSize, ptSize);

      gl.bindBuffer(gl.ARRAY_BUFFER, glPosBuf);
      gl.bufferData(gl.ARRAY_BUFFER, posArr, gl.DYNAMIC_DRAW);
      gl.enableVertexAttribArray(glLoc.aPos);
      gl.vertexAttribPointer(glLoc.aPos, 2, gl.FLOAT, false, 0, 0);

      gl.bindBuffer(gl.ARRAY_BUFFER, glColBuf);
      gl.bufferData(gl.ARRAY_BUFFER, colArr, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(glLoc.aCol);
      gl.vertexAttribPointer(glLoc.aCol, 3, gl.FLOAT, false, 0, 0);

      gl.drawArrays(gl.POINTS, 0, count);
    } else if (grainCanvas) {
      const gCtx = grainCanvas.getContext('2d');
      if (gCtx) {
        const gw = grainCanvas.width;
        const gh = grainCanvas.height;
        const pw = Math.ceil(gw / cols) + 1;
        const ph = Math.ceil(gh / rows) + 1;
        gCtx.fillStyle = '#070709';
        gCtx.fillRect(0, 0, gw, gh);
        for (let i = 0; i < count; i++) {
          const c = i * 3;
          gCtx.fillStyle = `rgb(${(colArr[c] * 255) | 0},${(colArr[c + 1] * 255) | 0},${(colArr[c + 2] * 255) | 0})`;
          gCtx.fillRect(curX[i] * gw - pw * 0.5, curY[i] * gh - ph * 0.5, pw, ph);
        }
      }
    }

    if (state.finishing) {
      const elapsed = now - state.finishStartedAt;
      if ((maxErr < 0.004 && elapsed > 360) || elapsed > 700) {
        completeFinish();
      }
    }
  }

  // =========================================================================
  // Phase 1: Text Encoding Token -> Embedding Matrix
  // =========================================================================

  function drawEncodingMatrix(now) {
    const w = state.cssW;
    const h = state.cssH;
    const t = (now - state.t0) * 0.001;

    mCtx.fillStyle = '#070709';
    mCtx.fillRect(0, 0, w, h);

    const isMobile = w < 420;
    const cols = isMobile ? 4 : 6;
    const padX = isMobile ? 12 : 20;
    const padTop = isMobile ? 14 : 20;
    const padBot = 46;
    const usableW = w - padX * 2;
    const usableH = h - padTop - padBot;
    const rows = Math.max(5, Math.min(12, Math.floor(usableH / 40)));
    const gap = 6;
    const cellW = (usableW - gap * (cols - 1)) / cols;
    const cellH = (usableH - gap * (rows - 1)) / rows;
    const totalCells = cols * rows;

    const tokens = state.tokens;
    if (state.cells.length !== totalCells) {
      state.cells = [];
      for (let i = 0; i < totalCells; i++) {
        state.cells.push({
          cycleNum: -1,
          tokenText: tokens[state.tokenCursor++ % tokens.length],
        });
      }
    }

    const speed = 1.15 + state.progress * 0.85;
    const wavePos = (t * speed) % (cols + rows + 4);

    mCtx.textAlign = 'center';
    mCtx.textBaseline = 'middle';

    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const idx = r * cols + c;
        const cell = state.cells[idx];
        const diag = r * 0.65 + c * 0.85;
        const rawStep = t * 0.55 + diag * 0.22;
        const cycleNum = Math.floor(rawStep / 4.0);
        const cycle = rawStep - cycleNum * 4.0;

        if (cell.cycleNum !== cycleNum) {
          if (cell.cycleNum !== -1) {
            cell.tokenText = tokens[state.tokenCursor++ % tokens.length];
          }
          cell.cycleNum = cycleNum;
        }

        const tok = cell.tokenText;
        const hVal = hashStr(`${tok}_${idx}_${cycleNum}`);
        const x = padX + c * (cellW + gap);
        const y = padTop + r * (cellH + gap);
        const waveHit = Math.exp(-Math.pow((r + c) - wavePos, 2) * 0.45);

        mCtx.fillStyle = cycle < 1.0 ? '#0f1014' : (cycle < 2.0 ? '#16181d' : '#0b0c10');
        mCtx.fillRect(x, y, cellW, cellH);

        if (waveHit > 0.35 || (cycle >= 1.0 && cycle < 1.85)) {
          mCtx.strokeStyle = `rgba(245, 158, 11, ${(0.22 + waveHit * 0.45).toFixed(2)})`;
        } else if (cycle >= 3.0) {
          mCtx.strokeStyle = 'rgba(16, 185, 129, 0.16)';
        } else {
          mCtx.strokeStyle = 'rgba(255, 255, 255, 0.06)';
        }
        mCtx.lineWidth = 1;
        mCtx.strokeRect(x + 0.5, y + 0.5, cellW - 1, cellH - 1);

        const cx = x + cellW * 0.5;
        const cy = y + cellH * 0.5;
        const fontSize = isMobile ? 10 : 11;
        mCtx.font = `500 ${fontSize}px "JetBrains Mono", monospace`;

        if (cycle < 1.0) {
          const maxChars = Math.max(5, Math.floor(cellW / 8.5));
          const label = tok.length > maxChars ? tok.slice(0, maxChars - 1) + '…' : tok;
          mCtx.fillStyle = '#e4e4e7';
          mCtx.fillText(label, cx, cy);
        } else if (cycle < 2.0) {
          const tid = `#${(hVal % 89999) + 10000}`;
          mCtx.fillStyle = '#fbbf24';
          mCtx.fillText(tid, cx, cy);
        } else if (cycle < 3.0) {
          const f = (((hVal % 2000) / 1000) - 1.0).toFixed(2);
          const signed = Number(f) >= 0 ? `+${f}` : `${f}`;
          mCtx.fillStyle = '#a1a1aa';
          mCtx.fillText(signed, cx, cy - 4);
          const barW = Math.max(8, (cellW - 16) * (0.25 + ((hVal % 75) / 100)));
          mCtx.fillStyle = 'rgba(245, 158, 11, 0.45)';
          mCtx.fillRect(cx - barW * 0.5, cy + 8, barW, 2);
        } else {
          const bars = 4;
          const bw = 3;
          const bgap = 3;
          const startX = cx - ((bars * bw + (bars - 1) * bgap) * 0.5);
          for (let b = 0; b < bars; b++) {
            const bh = 4 + (((hVal >> (b * 4)) & 0xf) / 15) * Math.min(16, cellH * 0.48);
            mCtx.fillStyle = b === 0 ? 'rgba(16, 185, 129, 0.65)' : 'rgba(228, 228, 231, 0.35)';
            mCtx.fillRect(startX + b * (bw + bgap), cy + 8 - bh, bw, bh);
          }
        }
      }
    }
  }

  // =========================================================================
  // Phase 3: Hires / Super-Resolution Sub-Pixel Tile Subdivision Sweep
  // =========================================================================

  function drawBackgroundImage(w, h, dimAlpha) {
    mCtx.fillStyle = '#070709';
    mCtx.fillRect(0, 0, w, h);
    if (state.previewImg && state.previewImg.complete && state.previewImg.naturalWidth) {
      mCtx.save();
      mCtx.globalAlpha = 1.0 - dimAlpha;
      mCtx.drawImage(state.previewImg, 0, 0, w, h);
      mCtx.restore();
    } else {
      // Subtle carbon radial vignette
      const grad = mCtx.createRadialGradient(w * 0.5, h * 0.45, w * 0.05, w * 0.5, h * 0.5, Math.max(w, h) * 0.72);
      grad.addColorStop(0, '#14161c');
      grad.addColorStop(1, '#070709');
      mCtx.fillStyle = grad;
      mCtx.fillRect(0, 0, w, h);
    }
  }

  function drawCornerBrackets(ctx, x, y, bw, bh, len, color, lw) {
    ctx.strokeStyle = color;
    ctx.lineWidth = lw;
    ctx.beginPath();
    // Top-left
    ctx.moveTo(x, y + len); ctx.lineTo(x, y); ctx.lineTo(x + len, y);
    // Top-right
    ctx.moveTo(x + bw - len, y); ctx.lineTo(x + bw, y); ctx.lineTo(x + bw, y + len);
    // Bottom-right
    ctx.moveTo(x + bw, y + bh - len); ctx.lineTo(x + bw, y + bh); ctx.lineTo(x + bw - len, y + bh);
    // Bottom-left
    ctx.moveTo(x + len, y + bh); ctx.lineTo(x, y + bh); ctx.lineTo(x, y + bh - len);
    ctx.stroke();
  }

  function drawHiresFX(now) {
    const w = state.cssW;
    const h = state.cssH;
    const t = (now - state.modeT0) * 0.001;
    const effProg = state.finishing ? 1.0 : Math.min(0.99, Math.max(0.05, state.progress));

    drawBackgroundImage(w, h, state.finishing ? 0.08 : 0.26);

    const isMobile = w < 420;
    const aspect = w / Math.max(1, h);
    const baseCols = isMobile ? 5 : 7;
    const cols = aspect >= 1 ? Math.round(baseCols * Math.min(1.4, aspect)) : baseCols;
    const rows = Math.max(4, Math.round(cols / aspect));
    const tileW = w / cols;
    const tileH = h / rows;

    // Continuous diagonal refinement wave modulated by progress
    const totalTiles = cols * rows;
    const settledCount = Math.floor(effProg * totalTiles);
    const waveCycle = (t * 0.55) % 1.0;
    const sweepY = waveCycle * (h + 90) - 45;

    // Draw subtle tile lattice + 2x2 sub-pixel subdivision on refined/active tiles
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const idx = r * cols + c;
        const x = c * tileW;
        const y = r * tileH;
        const cy = y + tileH * 0.5;
        const distToBeam = Math.abs(cy - sweepY);
        const beamHit = Math.exp(-(distToBeam * distToBeam) / (tileH * tileH * 1.4));
        const isSettled = idx < settledCount;
        const isActiveTile = !state.finishing && (idx === settledCount || idx === settledCount + 1 || beamHit > 0.55);

        if (!isSettled && !state.finishing) {
          // Slightly veiled un-refined tile
          mCtx.fillStyle = `rgba(7, 7, 9, ${(0.36 - beamHit * 0.22).toFixed(2)})`;
          mCtx.fillRect(x, y, tileW, tileH);
        }

        // Outer tile border
        mCtx.strokeStyle = isActiveTile
          ? `rgba(245, 158, 11, ${(0.35 + beamHit * 0.45).toFixed(2)})`
          : isSettled
            ? 'rgba(16, 185, 129, 0.16)'
            : 'rgba(255, 255, 255, 0.05)';
        mCtx.lineWidth = 1;
        mCtx.strokeRect(x + 0.5, y + 0.5, tileW - 1, tileH - 1);

        // 2x2 Sub-pixel quad subdivision lines inside active & settled tiles
        if (isSettled || isActiveTile) {
          mCtx.strokeStyle = isActiveTile
            ? 'rgba(245, 158, 11, 0.28)'
            : 'rgba(228, 228, 231, 0.08)';
          mCtx.beginPath();
          mCtx.moveTo(x + tileW * 0.5, y + 3);
          mCtx.lineTo(x + tileW * 0.5, y + tileH - 3);
          mCtx.moveTo(x + 3, y + tileH * 0.5);
          mCtx.lineTo(x + tileW - 3, y + tileH * 0.5);
          mCtx.stroke();
        }

        // Active tile amber precision brackets + center crosshair
        if (isActiveTile && idx === settledCount) {
          drawCornerBrackets(mCtx, x + 2, y + 2, tileW - 4, tileH - 4, Math.min(10, tileW * 0.28), '#f59e0b', 1.5);
          const cx = x + tileW * 0.5;
          mCtx.fillStyle = '#fbbf24';
          mCtx.fillRect(cx - 1.5, cy - 1.5, 3, 3);
        } else if (isSettled && ((r + c) % 3 === 0)) {
          // Minimal emerald lock pip at tile corner
          mCtx.fillStyle = 'rgba(16, 185, 129, 0.55)';
          mCtx.fillRect(x + 3, y + 3, 2, 2);
        }
      }
    }

    // Horizontal Amber refinement scan beam
    if (!state.finishing) {
      const beamGrad = mCtx.createLinearGradient(0, sweepY - 36, 0, sweepY + 12);
      beamGrad.addColorStop(0, 'rgba(245, 158, 11, 0)');
      beamGrad.addColorStop(0.75, 'rgba(245, 158, 11, 0.14)');
      beamGrad.addColorStop(1, 'rgba(245, 158, 11, 0)');
      mCtx.fillStyle = beamGrad;
      mCtx.fillRect(0, sweepY - 36, w, 48);

      mCtx.strokeStyle = 'rgba(245, 158, 11, 0.65)';
      mCtx.lineWidth = 1.25;
      mCtx.beginPath();
      mCtx.moveTo(0, sweepY);
      mCtx.lineTo(w, sweepY);
      mCtx.stroke();
    }

    // Minimal top-left HUD telemetry tag
    const pad = isMobile ? 10 : 14;
    const tagText = state.stageMeta.pass >= 2
      ? `HIRES PASS 2 // 2x SUBDIV · TILE ${Math.min(totalTiles, settledCount + 1)}/${totalTiles}`
      : `SUPER-RES // TILE ${Math.min(totalTiles, settledCount + 1)}/${totalTiles}`;
    mCtx.font = `600 ${isMobile ? 9 : 10}px "JetBrains Mono", monospace`;
    const tw = mCtx.measureText(tagText).width + 18;
    mCtx.fillStyle = 'rgba(7, 7, 9, 0.78)';
    mCtx.fillRect(pad, pad, tw, 22);
    mCtx.strokeStyle = state.finishing ? 'rgba(16, 185, 129, 0.6)' : 'rgba(245, 158, 11, 0.45)';
    mCtx.lineWidth = 1;
    mCtx.strokeRect(pad + 0.5, pad + 0.5, tw - 1, 21);
    mCtx.fillStyle = state.finishing ? '#10b981' : '#fbbf24';
    mCtx.textAlign = 'left';
    mCtx.textBaseline = 'middle';
    mCtx.fillText(tagText, pad + 9, pad + 11.5);

    if (state.finishing) {
      const elapsed = now - state.finishStartedAt;
      // Brief emerald flash ring on completion
      const flashAlpha = Math.max(0, 1 - elapsed / 380) * 0.45;
      mCtx.strokeStyle = `rgba(16, 185, 129, ${flashAlpha.toFixed(2)})`;
      mCtx.lineWidth = 2;
      mCtx.strokeRect(2, 2, w - 4, h - 4);
      if (elapsed > 380) completeFinish();
    }
  }

  // =========================================================================
  // Phase 4: ADetailer Computer-Vision Detection & Localized Inpaint Refiner
  // =========================================================================

  function ensureAdParticles(count) {
    if (state.adParticles.length === count) return;
    state.adParticles = [];
    for (let i = 0; i < count; i++) {
      state.adParticles.push({
        x: Math.random(),
        y: Math.random(),
        vx: (Math.random() - 0.5) * 0.35,
        vy: (Math.random() - 0.5) * 0.35,
        tone: Math.random(),
      });
    }
  }

  function drawADetailerFX(now) {
    const w = state.cssW;
    const h = state.cssH;
    const t = (now - state.modeT0) * 0.001;
    const effProg = state.finishing ? 1.0 : Math.min(0.99, Math.max(0.05, state.progress));
    const msg = (state.stageMeta.message || '').toUpperCase();
    const isDetecting = !state.finishing && (msg.includes('DETECT') || (state.stageMeta.completed === 0 && !msg.includes('STEP') && !msg.includes('REFIN')));

    drawBackgroundImage(w, h, state.finishing ? 0.1 : 0.34);

    // Subtle precision coordinate reticle grid
    const gridStep = Math.max(36, Math.round(Math.min(w, h) / 9));
    mCtx.strokeStyle = 'rgba(255, 255, 255, 0.035)';
    mCtx.lineWidth = 1;
    mCtx.beginPath();
    for (let gx = gridStep; gx < w; gx += gridStep) {
      mCtx.moveTo(gx + 0.5, 0);
      mCtx.lineTo(gx + 0.5, h);
    }
    for (let gy = gridStep; gy < h; gy += gridStep) {
      mCtx.moveTo(0, gy + 0.5);
      mCtx.lineTo(w, gy + 0.5);
    }
    mCtx.stroke();

    const isMobile = w < 420;
    const pad = isMobile ? 10 : 14;

    if (isDetecting) {
      // Sub-phase A: YOLOv8n Radar Sweep + Candidate Keypoint Pings
      const sweepY = ((t * 0.65) % 1.0) * h;
      const sweepX = ((t * 0.42 + 0.35) % 1.0) * w;

      const band = mCtx.createLinearGradient(0, sweepY - 56, 0, sweepY + 8);
      band.addColorStop(0, 'rgba(245, 158, 11, 0)');
      band.addColorStop(0.82, 'rgba(245, 158, 11, 0.16)');
      band.addColorStop(1, 'rgba(245, 158, 11, 0)');
      mCtx.fillStyle = band;
      mCtx.fillRect(0, sweepY - 56, w, 64);

      mCtx.strokeStyle = 'rgba(245, 158, 11, 0.72)';
      mCtx.lineWidth = 1.25;
      mCtx.beginPath();
      mCtx.moveTo(0, sweepY);
      mCtx.lineTo(w, sweepY);
      mCtx.stroke();

      // Faint vertical hair
      mCtx.strokeStyle = 'rgba(16, 185, 129, 0.25)';
      mCtx.lineWidth = 1;
      mCtx.beginPath();
      mCtx.moveTo(sweepX, 0);
      mCtx.lineTo(sweepX, h);
      mCtx.stroke();

      // Candidate keypoint pings that light up as radar crosses them
      const candidates = [
        { rx: 0.50, ry: 0.28, label: 'ROI_01' },
        { rx: 0.36, ry: 0.42, label: 'KP_02' },
        { rx: 0.64, ry: 0.38, label: 'KP_03' },
        { rx: 0.48, ry: 0.58, label: 'KP_04' },
      ];
      mCtx.font = `500 9px "JetBrains Mono", monospace`;
      mCtx.textAlign = 'left';
      mCtx.textBaseline = 'middle';
      for (const kp of candidates) {
        const kx = kp.rx * w;
        const ky = kp.ry * h;
        const dist = Math.abs(ky - sweepY);
        const glow = Math.exp(-(dist * dist) / (46 * 46));
        const alpha = 0.18 + glow * 0.78;
        mCtx.strokeStyle = glow > 0.45
          ? `rgba(245, 158, 11, ${alpha.toFixed(2)})`
          : `rgba(161, 161, 170, ${alpha.toFixed(2)})`;
        mCtx.lineWidth = 1;
        mCtx.beginPath();
        mCtx.moveTo(kx - 7, ky); mCtx.lineTo(kx + 7, ky);
        mCtx.moveTo(kx, ky - 7); mCtx.lineTo(kx, ky + 7);
        mCtx.stroke();
        if (glow > 0.35) {
          mCtx.fillStyle = `rgba(251, 191, 36, ${alpha.toFixed(2)})`;
          mCtx.fillText(kp.label, kx + 10, ky);
        }
      }
    } else {
      // Sub-phase B: Locked ROI Bounding Box + Localized Inpaint Micro-Grain Field
      const boxW = Math.max(96, Math.min(w * 0.46, 210));
      const boxH = Math.max(96, Math.min(h * 0.38, boxW * 1.15));
      const driftX = Math.sin(t * 0.7) * 4;
      const driftY = Math.cos(t * 0.55) * 3;
      const bx = (w - boxW) * 0.5 + driftX;
      const by = Math.max(pad + 28, h * 0.22 - boxH * 0.15) + driftY;

      // Dim outside ROI slightly to spotlight the active inpaint region
      mCtx.fillStyle = 'rgba(7, 7, 9, 0.28)';
      mCtx.fillRect(0, 0, w, by);
      mCtx.fillRect(0, by + boxH, w, h - (by + boxH));
      mCtx.fillRect(0, by, bx, boxH);
      mCtx.fillRect(bx + boxW, by, w - (bx + boxW), boxH);

      // Localized fine micro-grain synthesis strictly inside the ROI
      ensureAdParticles(180);
      const pulse = 0.5 + 0.5 * Math.sin(t * 3.2);
      mCtx.save();
      mCtx.beginPath();
      mCtx.rect(bx + 2, by + 2, boxW - 4, boxH - 4);
      mCtx.clip();

      // Soft feathered radial mask tint inside ROI
      const maskGrad = mCtx.createRadialGradient(
        bx + boxW * 0.5, by + boxH * 0.5, boxW * 0.08,
        bx + boxW * 0.5, by + boxH * 0.5, boxW * 0.65
      );
      maskGrad.addColorStop(0, `rgba(16, 185, 129, ${(0.08 + pulse * 0.05).toFixed(2)})`);
      maskGrad.addColorStop(1, 'rgba(245, 158, 11, 0.03)');
      mCtx.fillStyle = maskGrad;
      mCtx.fillRect(bx, by, boxW, boxH);

      // Shimmering micro-grains inside ROI converging as effProg approaches 1
      const jitterScale = state.finishing ? 0.0 : (1.0 - effProg * 0.75);
      for (let i = 0; i < state.adParticles.length; i++) {
        const pt = state.adParticles[i];
        pt.x = (pt.x + pt.vx * 0.012 * (0.3 + jitterScale) + 1) % 1;
        pt.y = (pt.y + pt.vy * 0.012 * (0.3 + jitterScale) + 1) % 1;
        const px = bx + 4 + pt.x * (boxW - 8);
        const py = by + 4 + pt.y * (boxH - 8);
        if (pt.tone > 0.72) {
          mCtx.fillStyle = `rgba(245, 158, 11, ${(0.35 + jitterScale * 0.45).toFixed(2)})`;
        } else if (pt.tone < 0.25) {
          mCtx.fillStyle = `rgba(16, 185, 129, ${(0.40 + (1 - jitterScale) * 0.40).toFixed(2)})`;
        } else {
          mCtx.fillStyle = `rgba(228, 228, 231, ${(0.18 + jitterScale * 0.25).toFixed(2)})`;
        }
        mCtx.fillRect(px, py, 2, 2);
      }

      // Inner micro-scanline inside ROI
      if (!state.finishing) {
        const innerY = by + ((t * 0.9) % 1.0) * boxH;
        mCtx.strokeStyle = 'rgba(16, 185, 129, 0.55)';
        mCtx.lineWidth = 1;
        mCtx.beginPath();
        mCtx.moveTo(bx, innerY);
        mCtx.lineTo(bx + boxW, innerY);
        mCtx.stroke();
      }
      mCtx.restore();

      // Dashed ROI guide + crisp Emerald/Amber corner brackets
      mCtx.save();
      mCtx.setLineDash([4, 4]);
      mCtx.strokeStyle = 'rgba(16, 185, 129, 0.35)';
      mCtx.lineWidth = 1;
      mCtx.strokeRect(bx + 0.5, by + 0.5, boxW - 1, boxH - 1);
      mCtx.restore();

      drawCornerBrackets(
        mCtx,
        bx - 2,
        by - 2,
        boxW + 4,
        boxH + 4,
        14,
        state.finishing ? '#10b981' : '#f59e0b',
        2
      );

      // ROI bottom progress bar
      mCtx.fillStyle = 'rgba(7, 7, 9, 0.8)';
      mCtx.fillRect(bx, by + boxH + 6, boxW, 4);
      mCtx.fillStyle = state.finishing ? '#10b981' : '#f59e0b';
      mCtx.fillRect(bx, by + boxH + 6, Math.max(4, boxW * effProg), 4);

      // ROI label pill above box
      const roiMatch = msg.match(/(FACE|HAND|PERSON|TARGET)\s*(\d+\s*\/\s*\d+)?/);
      const roiLabel = roiMatch ? `${roiMatch[0]} · LOCK` : 'ROI_01 · INPAINT LOCK';
      mCtx.font = `600 9px "JetBrains Mono", monospace`;
      const rw = mCtx.measureText(roiLabel).width + 14;
      mCtx.fillStyle = 'rgba(7, 7, 9, 0.86)';
      mCtx.fillRect(bx, by - 22, rw, 18);
      mCtx.strokeStyle = 'rgba(16, 185, 129, 0.55)';
      mCtx.lineWidth = 1;
      mCtx.strokeRect(bx + 0.5, by - 21.5, rw - 1, 17);
      mCtx.fillStyle = '#10b981';
      mCtx.textAlign = 'left';
      mCtx.textBaseline = 'middle';
      mCtx.fillText(roiLabel, bx + 7, by - 13);
    }

    // Top-left HUD badge
    const hudText = isDetecting
      ? 'ADETAILER // YOLOv8n SCAN'
      : `ADETAILER // LOCAL INPAINT · ${Math.round(effProg * 100)}%`;
    mCtx.font = `600 ${isMobile ? 9 : 10}px "JetBrains Mono", monospace`;
    const hw = mCtx.measureText(hudText).width + 18;
    mCtx.fillStyle = 'rgba(7, 7, 9, 0.80)';
    mCtx.fillRect(pad, pad, hw, 22);
    mCtx.strokeStyle = isDetecting ? 'rgba(245, 158, 11, 0.5)' : 'rgba(16, 185, 129, 0.55)';
    mCtx.lineWidth = 1;
    mCtx.strokeRect(pad + 0.5, pad + 0.5, hw - 1, 21);
    mCtx.fillStyle = isDetecting ? '#fbbf24' : '#10b981';
    mCtx.textAlign = 'left';
    mCtx.textBaseline = 'middle';
    mCtx.fillText(hudText, pad + 9, pad + 11.5);

    if (state.finishing) {
      const elapsed = now - state.finishStartedAt;
      if (elapsed > 380) completeFinish();
    }
  }

  // =========================================================================
  // Master Loop & Lifecycle
  // =========================================================================

  function completeFinish() {
    state.active = false;
    state.finishing = false;
    state.rafId = 0;
    const cb = state.onFinishCb;
    state.onFinishCb = null;
    if (cb) cb();
  }

  function tick(now) {
    if (!state.active) {
      state.rafId = 0;
      return;
    }
    resizeCanvases();
    state.progress += (state.targetProgress - state.progress) * 0.1;

    if (state.mode === 'grains' && state.grains) {
      drawGrains(now);
    } else if (state.mode === 'hires') {
      drawHiresFX(now);
    } else if (state.mode === 'adetailer') {
      drawADetailerFX(now);
    } else {
      drawEncodingMatrix(now);
    }

    if (state.active && !reducedMotion && !document.hidden) {
      state.rafId = requestAnimationFrame(tick);
    } else {
      state.rafId = 0;
    }
  }

  document.addEventListener('visibilitychange', () => {
    if (!document.hidden && state.active && !reducedMotion && !state.rafId) {
      state.rafId = requestAnimationFrame(tick);
    }
  });

  window.addEventListener('resize', () => {
    if (state.active) {
      const imgWrap = document.getElementById('image-wrapper');
      if (imgWrap) fitWrapper(imgWrap, state.aspect * 1000, 1000);
      resizeCanvases();
    }
  }, { passive: true });

  window.studioViewportFX = {
    fitWrapper,
    start(opts = {}) {
      state.active = true;
      state.finishing = false;
      state.mode = 'encoding';
      state.t0 = performance.now();
      state.modeT0 = state.t0;
      state.lastShuffleAt = state.t0;
      state.progress = 0.05;
      state.targetProgress = 0.10;
      state.tokens = tokenizePrompt(opts.prompt || '');
      state.tokenCursor = 0;
      state.cells = [];
      state.previewImg = null;
      state.grains = null;
      state.stageMeta = { message: '', pass: 1, completed: 0, total: 0, detector: 'YOLOv8n' };
      state.onFinishCb = null;

      show2DCanvas();

      const imgWrap = document.getElementById('image-wrapper');
      if (imgWrap) fitWrapper(imgWrap, opts.width || 1024, opts.height || 1024);
      resizeCanvases();

      if (reducedMotion) {
        drawEncodingMatrix(state.t0);
      } else if (!state.rafId && !document.hidden) {
        state.rafId = requestAnimationFrame(tick);
      }
    },
    setStage(stageName, pct, meta = null) {
      if (typeof pct === 'number' && !Number.isNaN(pct)) {
        state.targetProgress = Math.min(1, Math.max(0.05, pct));
      }
      if (meta && typeof meta === 'object') {
        state.stageMeta = { ...state.stageMeta, ...meta };
      }

      if (stageName === 'adetailer') {
        switchMode('adetailer');
        if (reducedMotion) drawADetailerFX(performance.now());
      } else if (stageName === 'hires' || stageName === 'upscale' || stageName === 'upscaling') {
        switchMode('hires');
        if (reducedMotion) drawHiresFX(performance.now());
      } else if (
        stageName === 'sampling' ||
        stageName === 'vae_decode' ||
        stageName === 'decoding' ||
        stageName === 'post_process'
      ) {
        if (state.mode !== 'grains' || !state.grains) {
          switchMode('grains');
          if (!state.grains) initGrains(state.previewImg);
          if (reducedMotion) drawGrains(performance.now());
        }
      } else if (stageName === 'conditioning' && !state.previewImg && state.mode === 'encoding') {
        switchMode('encoding');
      }
    },
    setPreview(src) {
      if (!src || !state.active) return;
      const img = new Image();
      img.onload = () => {
        if (!state.active) return;
        state.previewImg = img;
        const imgWrap = document.getElementById('image-wrapper');
        if (img.naturalWidth && img.naturalHeight && imgWrap) {
          fitWrapper(imgWrap, img.naturalWidth, img.naturalHeight);
        }
        resizeCanvases();
        // If we are in hires or adetailer, keep those specialized overlays active while updating the backing image!
        if (state.mode === 'hires' || state.mode === 'adetailer') {
          if (reducedMotion) {
            if (state.mode === 'hires') drawHiresFX(performance.now());
            else drawADetailerFX(performance.now());
          }
          return;
        }
        switchMode('grains');
        if (!state.grains) {
          initGrains(img);
        } else {
          sampleImageColors(img);
        }
        if (reducedMotion) drawGrains(performance.now());
      };
      img.src = src;
    },
    finish(finalSrc, onComplete) {
      if (!state.active || reducedMotion) {
        state.active = false;
        state.finishing = false;
        if (onComplete) onComplete();
        return;
      }
      const beginSolve = (img) => {
        if (img) state.previewImg = img;
        if (!state.previewImg) {
          completeFinish();
          if (onComplete) onComplete();
          return;
        }
        // If finishing from hires or adetailer, do a crisp Emerald lock reveal rather than re-scrambling grains
        if (state.mode === 'hires' || state.mode === 'adetailer') {
          state.finishing = true;
          state.finishStartedAt = performance.now();
          state.targetProgress = 1.0;
          state.progress = 1.0;
          state.onFinishCb = onComplete || null;
          if (!state.rafId && !document.hidden) {
            state.rafId = requestAnimationFrame(tick);
          }
          return;
        }
        switchMode('grains');
        if (!state.grains) {
          initGrains(state.previewImg);
        } else {
          sampleImageColors(state.previewImg);
        }
        state.finishing = true;
        state.finishStartedAt = performance.now();
        state.targetProgress = 1.0;
        state.progress = 1.0;
        state.onFinishCb = onComplete || null;
        if (!state.rafId && !document.hidden) {
          state.rafId = requestAnimationFrame(tick);
        }
      };

      if (finalSrc) {
        const img = new Image();
        let settled = false;
        const done = (loaded) => {
          if (settled) return;
          settled = true;
          beginSolve(loaded ? img : null);
        };
        img.onload = () => done(true);
        img.onerror = () => done(false);
        img.src = finalSrc;
        setTimeout(() => done(false), 350);
      } else {
        beginSolve(null);
      }
    },
    stop() {
      state.active = false;
      state.finishing = false;
      state.onFinishCb = null;
      show2DCanvas();
      if (state.rafId) {
        cancelAnimationFrame(state.rafId);
        state.rafId = 0;
      }
    },
  };
})();
