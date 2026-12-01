/**
 * Studio WebGL Ambient Shader — Dynamic Desktop & Mobile Background
 * Pure WebGL1 volumetric caustic/aurora field tailored to Industrial Precision Carbon.
 * Exposes window.studioWebGL = { setState(mode), setProgress(p), pulse(type) }.
 */
(function () {
  'use strict';

  const canvas = document.getElementById('webgl-bg-canvas');
  if (!canvas) return;

  const gl = canvas.getContext('webgl', {
    alpha: false,
    antialias: false,
    depth: false,
    stencil: false,
    powerPreference: 'low-power',
    preserveDrawingBuffer: false,
  }) || canvas.getContext('experimental-webgl');

  if (!gl) {
    canvas.style.display = 'none';
    window.studioWebGL = { setState: () => {}, setProgress: () => {}, pulse: () => {} };
    return;
  }

  const VERT_SRC = `
    attribute vec2 a_pos;
    varying vec2 v_uv;
    void main() {
      v_uv = a_pos * 0.5 + 0.5;
      gl_Position = vec4(a_pos, 0.0, 1.0);
    }
  `;

  const FRAG_SRC = `
    precision mediump float;
    varying vec2 v_uv;

    uniform float u_time;
    uniform vec2 u_res;
    uniform vec2 u_pointer;
    uniform float u_pointer_active;
    uniform float u_energy;
    uniform float u_progress;
    uniform vec3 u_accent;
    uniform float u_pulse;
    uniform vec3 u_pulse_color;

    float hash(vec2 p) {
      return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453123);
    }

    float noise(vec2 p) {
      vec2 i = floor(p);
      vec2 f = fract(p);
      vec2 u = f * f * (3.0 - 2.0 * f);
      return mix(
        mix(hash(i + vec2(0.0, 0.0)), hash(i + vec2(1.0, 0.0)), u.x),
        mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), u.x),
        u.y
      );
    }

    float fbm(vec2 p) {
      float v = 0.0;
      float a = 0.5;
      mat2 rot = mat2(0.80, -0.60, 0.60, 0.80);
      for (int i = 0; i < 4; i++) {
        v += a * noise(p);
        p = rot * p * 2.02 + vec2(1.7, 9.2);
        a *= 0.5;
      }
      return v;
    }

    void main() {
      vec2 aspect = vec2(u_res.x / max(u_res.y, 1.0), 1.0);
      vec2 p = (v_uv - 0.5) * aspect;
      vec2 ptr = (u_pointer - 0.5) * aspect;

      float dist = length(p - ptr);
      float ptr_influence = exp(-dist * 2.6) * u_pointer_active;
      vec2 warp_dir = normalize(p - ptr + vec2(0.0001));
      p += warp_dir * ptr_influence * 0.085;

      float t = u_time * (0.12 + u_energy * 0.22);
      vec2 q = vec2(fbm(p * 1.45 + vec2(t * 0.35, -t * 0.25)),
                    fbm(p * 1.45 + vec2(-t * 0.28, t * 0.42) + vec2(5.2, 1.3)));
      float f = fbm(p * 1.85 + 1.4 * q + vec2(t * 0.18, -t * 0.15));

      float ridge = pow(clamp(1.0 - abs(f - 0.52) * 3.1, 0.0, 1.0), 2.2);
      float bloom = smoothstep(0.32, 0.88, f);

      vec3 carbon = vec3(0.024, 0.027, 0.036);
      vec3 slate  = vec3(0.065, 0.075, 0.105);
      vec3 col = mix(carbon, slate, bloom * 0.72);

      float filament_gain = 0.14 + u_energy * 0.26 + u_progress * 0.12;
      col += u_accent * ridge * filament_gain;
      col += u_accent * ptr_influence * (0.14 + u_energy * 0.12);
      col += u_pulse_color * u_pulse * (0.18 + ridge * 0.32);

      // Subtle edge vignette
      float vig = 1.0 - smoothstep(0.45, 1.35, length((v_uv - 0.5) * aspect));
      col *= (0.78 + 0.22 * vig);

      gl_FragColor = vec4(col, 1.0);
    }
  `;

  function compileShader(type, src) {
    const s = gl.createShader(type);
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
      gl.deleteShader(s);
      return null;
    }
    return s;
  }

  const vs = compileShader(gl.VERTEX_SHADER, VERT_SRC);
  const fs = compileShader(gl.FRAGMENT_SHADER, FRAG_SRC);
  if (!vs || !fs) {
    canvas.style.display = 'none';
    window.studioWebGL = { setState: () => {}, setProgress: () => {}, pulse: () => {} };
    return;
  }

  const prog = gl.createProgram();
  gl.attachShader(prog, vs);
  gl.attachShader(prog, fs);
  gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    canvas.style.display = 'none';
    window.studioWebGL = { setState: () => {}, setProgress: () => {}, pulse: () => {} };
    return;
  }
  gl.useProgram(prog);

  const buf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, buf);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
  const aPos = gl.getAttribLocation(prog, 'a_pos');
  gl.enableVertexAttribArray(aPos);
  gl.vertexAttribPointer(aPos, 2, gl.FLOAT, false, 0, 0);

  const loc = {
    time: gl.getUniformLocation(prog, 'u_time'),
    res: gl.getUniformLocation(prog, 'u_res'),
    pointer: gl.getUniformLocation(prog, 'u_pointer'),
    pointerActive: gl.getUniformLocation(prog, 'u_pointer_active'),
    energy: gl.getUniformLocation(prog, 'u_energy'),
    progress: gl.getUniformLocation(prog, 'u_progress'),
    accent: gl.getUniformLocation(prog, 'u_accent'),
    pulse: gl.getUniformLocation(prog, 'u_pulse'),
    pulseColor: gl.getUniformLocation(prog, 'u_pulse_color'),
  };

  const COLORS = {
    idle: [0.063, 0.725, 0.506],       // emerald #10b981
    generating: [0.961, 0.620, 0.043], // amber   #f59e0b
    complete: [0.063, 0.725, 0.506],   // emerald #10b981
    error: [0.937, 0.267, 0.267],      // crimson #ef4444
  };

  const st = {
    mode: 'idle',
    energy: 0.0,
    targetEnergy: 0.0,
    progress: 0.0,
    targetProgress: 0.0,
    accent: [...COLORS.idle],
    targetAccent: [...COLORS.idle],
    pulse: 0.0,
    pulseColor: [...COLORS.complete],
    px: 0.5,
    py: 0.5,
    tx: 0.5,
    ty: 0.5,
    pActive: 0.0,
    targetPActive: 0.0,
    rafId: 0,
    contextLost: false,
  };

  function resize() {
    const isMobile = window.innerWidth < 1024;
    const dpr = Math.min(window.devicePixelRatio || 1, isMobile ? 1.0 : 1.25) * 0.65;
    const w = Math.max(1, Math.floor(window.innerWidth * dpr));
    const h = Math.max(1, Math.floor(window.innerHeight * dpr));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
      gl.viewport(0, 0, w, h);
    }
  }
  resize();
  window.addEventListener('resize', resize, { passive: true });

  // Desktop pointer tracking
  window.addEventListener('pointermove', (e) => {
    st.tx = Math.min(1, Math.max(0, e.clientX / Math.max(1, window.innerWidth)));
    st.ty = Math.min(1, Math.max(0, 1.0 - e.clientY / Math.max(1, window.innerHeight)));
    st.targetPActive = 1.0;
  }, { passive: true });

  window.addEventListener('pointerleave', () => {
    st.targetPActive = 0.0;
  }, { passive: true });

  // Mobile touch tracking
  function handleTouch(e) {
    if (!e.touches || !e.touches.length) return;
    const t = e.touches[0];
    st.tx = Math.min(1, Math.max(0, t.clientX / Math.max(1, window.innerWidth)));
    st.ty = Math.min(1, Math.max(0, 1.0 - t.clientY / Math.max(1, window.innerHeight)));
    st.targetPActive = 1.0;
  }
  window.addEventListener('touchstart', handleTouch, { passive: true });
  window.addEventListener('touchmove', handleTouch, { passive: true });
  window.addEventListener('touchend', () => { st.targetPActive = 0.35; }, { passive: true });

  // Mobile tilt parallax (passive, never prompts)
  try {
    if (window.DeviceOrientationEvent && typeof window.DeviceOrientationEvent.requestPermission !== 'function') {
      window.addEventListener('deviceorientation', (e) => {
        if (typeof e.gamma === 'number' && typeof e.beta === 'number') {
          st.tx = Math.min(1, Math.max(0, 0.5 + e.gamma / 70.0));
          st.ty = Math.min(1, Math.max(0, 0.5 - (e.beta - 35.0) / 70.0));
          st.targetPActive = Math.max(st.targetPActive, 0.65);
        }
      }, { passive: true });
    }
  } catch (_) {}

  canvas.addEventListener('webglcontextlost', (e) => {
    e.preventDefault();
    st.contextLost = true;
    if (st.rafId) cancelAnimationFrame(st.rafId);
    canvas.style.display = 'none';
  });

  const reducedMotion = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const t0 = performance.now();

  function renderFrame(now) {
    if (st.contextLost) return;
    const elapsed = (now - t0) * 0.001;

    // Smooth spring damping
    st.px += (st.tx - st.px) * 0.08;
    st.py += (st.ty - st.py) * 0.08;
    st.pActive += (st.targetPActive - st.pActive) * 0.05;
    st.energy += (st.targetEnergy - st.energy) * 0.06;
    st.progress += (st.targetProgress - st.progress) * 0.08;
    st.pulse *= 0.93;
    for (let i = 0; i < 3; i++) {
      st.accent[i] += (st.targetAccent[i] - st.accent[i]) * 0.06;
    }

    gl.uniform1f(loc.time, elapsed);
    gl.uniform2f(loc.res, canvas.width, canvas.height);
    gl.uniform2f(loc.pointer, st.px, st.py);
    gl.uniform1f(loc.pointerActive, st.pActive);
    gl.uniform1f(loc.energy, st.energy);
    gl.uniform1f(loc.progress, st.progress);
    gl.uniform3f(loc.accent, st.accent[0], st.accent[1], st.accent[2]);
    gl.uniform1f(loc.pulse, st.pulse);
    gl.uniform3f(loc.pulseColor, st.pulseColor[0], st.pulseColor[1], st.pulseColor[2]);

    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

    if (!reducedMotion && !document.hidden) {
      st.rafId = requestAnimationFrame(renderFrame);
    } else {
      st.rafId = 0;
    }
  }

  document.addEventListener('visibilitychange', () => {
    if (!document.hidden && !reducedMotion && !st.contextLost && !st.rafId) {
      st.rafId = requestAnimationFrame(renderFrame);
    }
  });

  st.rafId = requestAnimationFrame(renderFrame);

  window.studioWebGL = {
    setState(mode) {
      st.mode = mode || 'idle';
      if (mode === 'generating') {
        st.targetEnergy = 1.0;
        st.targetAccent = [...COLORS.generating];
      } else if (mode === 'complete') {
        st.targetEnergy = 0.0;
        st.targetProgress = 0.0;
        st.targetAccent = [...COLORS.idle];
        st.pulseColor = [...COLORS.complete];
        st.pulse = 1.0;
      } else if (mode === 'error') {
        st.targetEnergy = 0.0;
        st.targetProgress = 0.0;
        st.targetAccent = [...COLORS.idle];
        st.pulseColor = [...COLORS.error];
        st.pulse = 1.0;
      } else {
        st.targetEnergy = 0.0;
        st.targetProgress = 0.0;
        st.targetAccent = [...COLORS.idle];
      }
    },
    setProgress(p) {
      const clamped = Math.min(1, Math.max(0, Number(p) || 0));
      st.targetProgress = clamped;
    },
    pulse(type) {
      st.pulseColor = [...(COLORS[type] || COLORS.complete)];
      st.pulse = 1.0;
    },
  };
})();
