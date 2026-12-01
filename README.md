# MiniMax H3 & Qwen 2.1 Studio

A high-performance, self-hosted image synthesis and editing studio powered by a custom-patched [`stable-diffusion.cpp`](https://github.com/leejet/stable-diffusion.cpp) (`sd-server`) engine and a sleek **Carbon / Zinc / Amber / Emerald** web studio (`frontend/`).

Optimized for **Google Colab A100 40GB** (with fast batch generation, warm VRAM/RAM weight residency, and 4K presets) as well as local Windows/Linux GPUs.

---

## Key Features

- **MiniMax-H3-Image (33B) Full Variant Support**:
  - `minimax-h3-image` — **INT8 ConvRot DiT** (`19.54 GiB`) + **32B INT8 ConvRot TE** (`25.28 GiB`) *(Colab A100 Default)*
  - `minimax-h3-bf16` — **Full Unquantized BF16 DiT** (`37.47 GiB`) + **32B INT8 ConvRot TE**
  - `minimax-h3-q8` — **Q8_0 GGUF DiT** (`19.97 GiB`) + **Q4_K_M TE**
  - `minimax-h3-q6` — **Unsloth Dynamic `UD-Q6_K_XL` GGUF DiT** (`16.38 GiB`)
  - `minimax-h3-w4a8` — **Official W4A8 DiT** (`11.69 GiB`)
  - Plus **Qwen-Image 2.1 Turbo / INT8** with 64-Ch RGBA native alpha support.
- **Fast Batch Synthesis & Rapid Prompt Queue**:
  - Generate `1x` to `16x` batches with shared text/reference encoding (`DGL` + `--batch-count`), interactive batch contact strip, and one-click `.zip` batch download (`/api/outputs/zip`).
  - Queue additional prompts (`+ Queue`) while synthesis is running; jobs auto-dispatch sequentially without unloading model weights.
- **Zero-Rebuild Warm Residency on A100 40GB**:
  - Automatic hardware tiering (`high_vram >= 32GB`) keeps weights hot in VRAM/RAM (`--weight-residency-ttl -1`, `--conditioning-cache-size 12`) and unlocks native **4K (16MP)** resolution presets.
- **Production Post-Processing & Editing**:
  - `@img1` / `@img2` autocomplete for multi-reference editing, inpainting canvas, **Hires.fix** (Latent & `RealESRGAN_x4plus`), and **ADetailer** (`face_yolov8n` / `hand_yolov8n`).
  - Live step previews (`proj` / `tae`) + dynamic WebGL / Matrix / Grain / Hires / ADetailer stage animations.

---

## 1-Click Google Colab Launch (A100 40GB)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NikoDhrmwn/minimax-h3-colab-studio/blob/main/colab_studio.ipynb)

Or run directly in any Colab GPU cell:

```python
!git clone https://github.com/NikoDhrmwn/minimax-h3-colab-studio.git /content/studio
%cd /content/studio

# Optional environment overrides:
# %env H3_VARIANT=INT8_CONVROT   # INT8_CONVROT | BF16 | Q8_0 | UD_Q6_K_XL | W4A8
# %env TE_VARIANT=INT8_CONVROT   # INT8_CONVROT | Q4_K_M
# %env USE_DRIVE=1               # Persist weights, compiled sd-server, and outputs to Drive
# %env INCLUDE_QWEN_21=1         # Also download Qwen-Image 2.1 Turbo

!python colab_launcher.py
```

`colab_launcher.py` automatically:
1. Detects your GPU compute capability (`sm_80` for A100, `sm_89` for L4, `sm_90` for H100) and builds `sd-server` (`3d0df00` + `engine/sdcpp_3d0df00_studio.patch`).
2. Downloads the selected weights using `hf_transfer` for maximum throughput.
3. Starts FastAPI + Uvicorn on port `8000` and opens a `cloudflared` (or `ngrok`) tunnel with a clickable link and QR code.

---

## Local Development (Windows / Linux)

```bash
pip install -r requirements.txt
# Place your compiled patched sd-server binary in ./bin/
python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

Open `http://127.0.0.1:8000` in your browser.
