import asyncio
import base64
import io
import json
import math
import os
import random
import re
import shutil
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional

import zipfile

import httpx
from fastapi import FastAPI, HTTPException, UploadFile, File, Form, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageFilter, ImageOps

from .config import (
    BASE_DIR,
    FRONTEND_DIR,
    MODELS_DIR,
    OUTPUTS_DIR,
    SD_SERVER_URL,
    OFFICIAL_TURBO_SIGMAS,
    OFFICIAL_MINIMAX_H3_SIGMAS,
    MODEL_BUNDLES,
    ASPECT_RATIO_PRESETS,
    QUANTIZATION_CATALOG,
    WEBUI_PORT,
    USE_DRIVE,
    get_local_ip,
)
from .dgl_builder import build_qwen21_edit_dgl, build_upscale_dgl, save_dgl_ref_images
from .drive_sync import setup_drive_links, schedule_output_sync, is_drive_ready
from .database import (
    init_db,
    add_generation,
    get_generations,
    toggle_favorite,
    delete_generation,
    get_presets,
    save_preset,
    delete_preset,
)
from .engine_manager import engine
from .adetailer import ADETAILER_MODELS, run_adetailer_pipeline
from .schemas import (
    GenerateRequest,
    ModelLoadRequest,
    ModelDownloadRequest,
    PresetSaveRequest,
    StandaloneUpscaleRequest,
    StandaloneAdetailerRequest,
)

# Background download tracking state
_download_lock = threading.Lock()
active_download_info: Dict[str, Any] = {
    "is_downloading": False,
    "current_file": None,
    "progress_percent": 0.0,
    "downloaded_mb": 0.0,
    "total_mb": 0.0,
    "speed_mb": 0.0,
    "error": None,
}

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: ensure directories and database exist, start native engine
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    (MODELS_DIR / "diffusion_models").mkdir(parents=True, exist_ok=True)
    (MODELS_DIR / "text_encoders").mkdir(parents=True, exist_ok=True)
    (MODELS_DIR / "vae").mkdir(parents=True, exist_ok=True)
    (MODELS_DIR / "loras").mkdir(parents=True, exist_ok=True)
    (MODELS_DIR / "upscalers").mkdir(parents=True, exist_ok=True)
    (MODELS_DIR / "recipes").mkdir(parents=True, exist_ok=True)

    init_db()
    ensure_cache_dirs()
    drive_info = setup_drive_links()
    if drive_info.get("enabled"):
        print(f"[DriveSync] Active at {drive_info['drive_root']} (loras={drive_info['linked_loras']}, upscalers={drive_info['linked_upscalers']})")
    # Pre-generate lightweight thumbnails & previews for existing outputs in background thread
    asyncio.get_event_loop().run_in_executor(None, prewarm_image_cache)
    engine.start_server()
    yield
    # Shutdown: cancel active background job watchers and stop engine cleanly
    for task in list(_active_watcher_tasks.values()) + list(_active_finalizing_tasks.values()):
        if not task.done():
            task.cancel()
    engine.stop_server()

app = FastAPI(title="MiniMax H3 & Qwen 2.1 Studio Backend", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.middleware("http")
async def disable_frontend_cache(request, call_next):
    response = await call_next(request)
    path = request.url.path
    if path == "/" or path.endswith((".html", ".js", ".css")):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
    return response


# =========================================================================
# System & Engine Endpoints
# =========================================================================

def _bundle_file_status(bundle: Dict[str, Any]) -> Dict[str, Any]:
    """Computes readiness, missing filenames, and disk footprint for a model bundle."""
    slot_dirs = [
        ("diffusion_model", "diffusion_models"),
        ("llm", "text_encoders"),
        ("llm_vision", "text_encoders"),
        ("embeddings_connectors", "text_encoders"),
        ("vae", "vae"),
    ]
    missing_files: List[str] = []
    total_bytes = 0
    for key, folder in slot_dirs:
        fname = bundle.get(key)
        if not fname:
            continue
        fpath = MODELS_DIR / folder / fname
        if fpath.exists() and fpath.stat().st_size > 1024 * 1024:
            total_bytes += fpath.stat().st_size
        else:
            missing_files.append(fname)

    # Fallback: if size_gb on catalog exists for missing files, estimate total bundle GB
    catalog_size_map = {it["filename"]: it["size_gb"] for it in QUANTIZATION_CATALOG}
    est_gb = sum(catalog_size_map.get(bundle.get(k) or "", 0.0) for k, _ in slot_dirs if bundle.get(k))
    return {
        "id": bundle["id"],
        "name": bundle["name"],
        "short_label": bundle["short_label"],
        "family": bundle["family"],
        "badge": bundle.get("badge", ""),
        "description": bundle.get("description", ""),
        "diffusion_model": bundle["diffusion_model"],
        "llm": bundle["llm"],
        "llm_vision": bundle.get("llm_vision"),
        "embeddings_connectors": bundle.get("embeddings_connectors"),
        "vae": bundle["vae"],
        "sigmas_preset": bundle.get("sigmas_preset"),
        "default_steps": bundle.get("default_steps", 8),
        "default_cfg": bundle.get("default_cfg", 1.0),
        "default_sampler": bundle.get("default_sampler", "euler"),
        "default_scheduler": bundle.get("default_scheduler", "discrete"),
        "ready": len(missing_files) == 0,
        "active": engine.active_bundle_id == bundle["id"],
        "missing_files": missing_files,
        "total_size_gb": round(total_bytes / (1024**3), 2) if total_bytes > 0 and len(missing_files) == 0 else round(est_gb, 2),
    }


@app.get("/api/system/status")
@app.get("/api/health")
async def get_system_status():
    hw = engine.get_hardware_stats()
    eng = await engine.get_engine_status()
    return {
        "hardware": hw,
        "engine": eng,
        "active_bundle_id": engine.active_bundle_id,
        "active_family": engine.active_family,
        "drive": {"enabled": USE_DRIVE, "mounted": is_drive_ready()},
        "turbo_sigmas": OFFICIAL_TURBO_SIGMAS,
        "minimax_h3_sigmas": OFFICIAL_MINIMAX_H3_SIGMAS,
        "aspect_ratios": ASPECT_RATIO_PRESETS,
        "bundles": [_bundle_file_status(b) for b in MODEL_BUNDLES.values()],
    }

@app.get("/api/system/logs")
async def get_system_logs():
    return {"logs": engine.get_logs()}

@app.post("/api/system/restart-engine")
async def restart_engine():
    success = engine.restart_server()
    return {"success": success}

@app.get("/api/system/network-info")
async def get_network_info():
    ip = get_local_ip()
    url = f"http://{ip}:{WEBUI_PORT}"
    qr_data_url = None
    try:
        import qrcode
        qr = qrcode.QRCode(box_size=6, border=2)
        qr.add_data(url)
        qr.make(fit=True)
        img = qr.make_image(fill_color="black", back_color="white")
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        qr_data_url = f"data:image/png;base64,{b64}"
    except Exception as e:
        pass

    return {
        "local_ip": ip,
        "port": WEBUI_PORT,
        "lan_url": url,
        "network_url": url,
        "local_url": f"http://127.0.0.1:{WEBUI_PORT}",
        "qr_base64": qr_data_url,
        "qr_data_url": qr_data_url,
    }


# =========================================================================
# Model Catalog & Lifecycle Endpoints
# =========================================================================

@app.get("/api/models/catalog")
async def get_model_catalog():
    catalog = []
    for item in QUANTIZATION_CATALOG:
        target_path = MODELS_DIR / item["category"] / item["filename"]
        exists = target_path.exists()
        size_on_disk = target_path.stat().st_size if exists else 0
        catalog.append({
            **item,
            "downloaded": exists and size_on_disk > 1024 * 1024,
            "size_on_disk_gb": round(size_on_disk / (1024**3), 2) if exists else 0.0,
        })
    return {
        "catalog": catalog,
        "bundles": [_bundle_file_status(b) for b in MODEL_BUNDLES.values()],
        "active_bundle_id": engine.active_bundle_id,
        "active_family": engine.active_family,
        "active_download": active_download_info,
    }


@app.post("/api/models/load")
async def load_model(req: ModelLoadRequest):
    if req.bundle_id and req.bundle_id in MODEL_BUNDLES:
        bundle = MODEL_BUNDLES[req.bundle_id]
    elif req.diffusion_model and ("p-h3" in req.diffusion_model.lower() or "p-image" in req.diffusion_model.lower()):
        bundle = MODEL_BUNDLES["p-h3-image-w4a8"]
    else:
        bundle = MODEL_BUNDLES["qwen-image-21-turbo"]

    diff_name = req.diffusion_model or bundle["diffusion_model"]
    llm_name = req.llm or bundle["llm"]
    using_default_llm = (req.llm is None) or (req.llm == bundle["llm"])
    vision_name = req.llm_vision if req.llm_vision is not None else (bundle.get("llm_vision") if using_default_llm else None)
    conn_name = req.embeddings_connectors if req.embeddings_connectors is not None else (bundle.get("embeddings_connectors") if using_default_llm else None)
    vae_name = req.vae or bundle["vae"]
    sigmas_preset = req.sigmas_preset or bundle.get("sigmas_preset")

    diff_path = MODELS_DIR / "diffusion_models" / diff_name
    llm_path = MODELS_DIR / "text_encoders" / llm_name
    vae_path = MODELS_DIR / "vae" / vae_name
    vision_path = (MODELS_DIR / "text_encoders" / vision_name) if vision_name else None
    conn_path = (MODELS_DIR / "text_encoders" / conn_name) if conn_name else None

    missing = []
    for label_path in [diff_path, llm_path, vae_path, conn_path]:
        if label_path is not None and (not label_path.exists() or label_path.stat().st_size <= 1024 * 1024):
            missing.append(label_path.name)
    if vision_name and vision_path is not None and (not vision_path.exists() or vision_path.stat().st_size <= 1024 * 1024):
        missing.append(vision_path.name)

    if missing:
        raise HTTPException(status_code=400, detail=f"Missing required model file(s): {', '.join(missing)}")

    args = [
        "--diffusion-model", str(diff_path),
        "--llm", str(llm_path),
        "--vae", str(vae_path),
    ]
    if sigmas_preset:
        args.extend(["--sigmas", sigmas_preset])
    if vision_path and vision_path.exists():
        args.extend(["--llm_vision", str(vision_path)])
    if conn_path and conn_path.exists():
        args.extend(["--embeddings-connectors", str(conn_path)])

    qtag = engine._extract_quant_tag(diff_name, "W4A8" if bundle["family"] == "p_h3_image" else "Q6_K")
    prefix_label = "P-H3" if bundle["family"] == "p_h3_image" else "Qwen 2.1"
    short_label = f"{prefix_label} · {qtag}"

    engine.set_active_bundle(
        bundle_id=bundle["id"],
        family=bundle["family"],
        label=short_label,
        overrides={
            "diffusion_model": diff_name,
            "llm": llm_name,
            "llm_vision": vision_name,
            "embeddings_connectors": conn_name,
            "vae": vae_name,
            "sigmas_preset": sigmas_preset,
        },
    )

    success = engine.restart_server(extra_args=args, bundle_id=bundle["id"])
    if not success:
        raise HTTPException(status_code=500, detail="Failed to restart native engine with selected models")

    await asyncio.sleep(1.5)
    return {
        "status": "success",
        "message": f"Engine restarted with {diff_name}",
        "recipe": bundle["id"],
        "active_bundle_id": bundle["id"],
        "active_family": bundle["family"],
        "active_model": short_label,
    }


def _download_catalog_worker(item: Dict[str, Any], target_path: Path) -> None:
    part_path = target_path.with_suffix(target_path.suffix + ".part")
    url = f"https://huggingface.co/{item['repo_id']}/resolve/main/{item['repo_path']}"
    try:
        target_path.parent.mkdir(parents=True, exist_ok=True)
        existing_bytes = part_path.stat().st_size if part_path.exists() else 0
        headers = {"Range": f"bytes={existing_bytes}-"} if existing_bytes > 0 else {}

        with httpx.Client(follow_redirects=True, timeout=60.0) as client:
            with client.stream("GET", url, headers=headers) as resp:
                if resp.status_code == 416:
                    existing_bytes = 0
                resp.raise_for_status()

                is_resumed = (resp.status_code == 206 and existing_bytes > 0)
                if not is_resumed:
                    existing_bytes = 0

                content_len = int(resp.headers.get("content-length") or 0)
                total_bytes = existing_bytes + content_len
                if total_bytes <= 0:
                    total_bytes = int(item.get("size_gb", 0) * (1024**3))

                active_download_info["total_mb"] = round(total_bytes / (1024**2), 1) if total_bytes > 0 else 0.0
                downloaded = existing_bytes
                last_t = time.time()
                last_b = downloaded
                mode = "ab" if is_resumed else "wb"

                with open(part_path, mode) as out_f:
                    for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                        if not chunk:
                            continue
                        out_f.write(chunk)
                        downloaded += len(chunk)
                        now = time.time()
                        if now - last_t >= 0.4:
                            dt = max(0.05, now - last_t)
                            speed = ((downloaded - last_b) / (1024**2)) / dt
                            active_download_info.update({
                                "downloaded_mb": round(downloaded / (1024**2), 1),
                                "speed_mb": round(speed, 2),
                                "progress_percent": round(min(99.9, (downloaded / total_bytes) * 100.0), 1) if total_bytes > 0 else 0.0,
                            })
                            last_t = now
                            last_b = downloaded

        os.replace(part_path, target_path)
        active_download_info.update({
            "is_downloading": False,
            "progress_percent": 100.0,
            "downloaded_mb": round(target_path.stat().st_size / (1024**2), 1),
            "speed_mb": 0.0,
            "error": None,
        })
    except Exception as e:
        active_download_info.update({
            "is_downloading": False,
            "speed_mb": 0.0,
            "error": str(e),
        })


@app.post("/api/models/download")
async def download_catalog_model(req: ModelDownloadRequest):
    item = next((it for it in QUANTIZATION_CATALOG if it["id"] == req.catalog_id), None)
    if not item:
        raise HTTPException(status_code=404, detail=f"Catalog item '{req.catalog_id}' not found")

    target_path = MODELS_DIR / item["category"] / item["filename"]
    if target_path.exists() and target_path.stat().st_size > 1024 * 1024:
        return {"status": "already_exists", "filename": item["filename"]}

    with _download_lock:
        if active_download_info.get("is_downloading"):
            raise HTTPException(
                status_code=409,
                detail=f"Already downloading {active_download_info.get('current_file')}",
            )
        active_download_info.update({
            "is_downloading": True,
            "current_file": item["filename"],
            "progress_percent": 0.0,
            "downloaded_mb": 0.0,
            "total_mb": round(item["size_gb"] * 1024, 1),
            "speed_mb": 0.0,
            "error": None,
        })
        t = threading.Thread(target=_download_catalog_worker, args=(item, target_path), daemon=True)
        t.start()

    return {"status": "started", "filename": item["filename"], "catalog_id": req.catalog_id}


@app.post("/api/models/unload")
async def unload_model():
    async with httpx.AsyncClient(timeout=30.0) as client:
        try:
            res = await client.post(f"{SD_SERVER_URL}/sdcpp/v1/models/unload")
            return res.json()
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))


# =========================================================================
# LoRA Endpoints
# =========================================================================

@app.get("/api/loras")
async def get_loras():
    loras_dir = MODELS_DIR / "loras"
    loras = []
    if loras_dir.exists():
        for ext in ["*.safetensors", "*.gguf"]:
            for f in loras_dir.glob(ext):
                loras.append({
                    "name": f.stem,
                    "filename": f.name,
                    "path": f.name,
                    "size_mb": round(f.stat().st_size / (1024**2), 1),
                })
    return {"loras": loras}


@app.post("/api/loras/upload")
async def upload_lora(file: UploadFile = File(...)):
    loras_dir = MODELS_DIR / "loras"
    loras_dir.mkdir(parents=True, exist_ok=True)
    target_path = loras_dir / file.filename

    with open(target_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    return {
        "success": True,
        "filename": file.filename,
        "size_mb": round(target_path.stat().st_size / (1024**2), 1)
    }


# =========================================================================
# Generation & Jobs Endpoints
# =========================================================================

THUMBS_DIR = OUTPUTS_DIR / ".cache" / "thumbs"
PREVIEWS_DIR = OUTPUTS_DIR / ".cache" / "previews"


def ensure_cache_dirs():
    THUMBS_DIR.mkdir(parents=True, exist_ok=True)
    PREVIEWS_DIR.mkdir(parents=True, exist_ok=True)


def generate_image_derivatives(filename: str):
    """
    Creates lightweight WebP derivatives for an output image:
      1. Preview: max 1080px, WebP quality 88 (~80-150 KB) for instant Viewport display over LAN/mobile
      2. Thumbnail: max 320px, WebP quality 80 (~15-25 KB) for blazing-fast Archive gallery loading
    The master image in OUTPUTS_DIR remains untouched, full size, and uncompressed.
    """
    ensure_cache_dirs()
    src_path = OUTPUTS_DIR / filename
    if not src_path.is_file():
        return

    stem = Path(filename).stem
    thumb_path = THUMBS_DIR / f"{stem}.webp"
    preview_path = PREVIEWS_DIR / f"{stem}.webp"

    try:
        with Image.open(src_path) as img:
            # 1. Preview (max 1080px, WebP quality 88)
            if not preview_path.exists():
                pw, ph = img.size
                if max(pw, ph) > 1080:
                    scale = 1080.0 / max(pw, ph)
                    p_w = max(32, int(round(pw * scale)))
                    p_h = max(32, int(round(ph * scale)))
                    p_img = img.resize((p_w, p_h), Image.Resampling.BICUBIC)
                else:
                    p_img = img.copy()
                p_img.save(preview_path, format="WEBP", quality=88)

            # 2. Thumbnail (max 320px, WebP quality 80)
            if not thumb_path.exists():
                t_img = img.copy()
                t_img.thumbnail((320, 320), Image.Resampling.BICUBIC)
                t_img.save(thumb_path, format="WEBP", quality=80)
    except Exception as e:
        print(f"[W] Failed to create derivatives for {filename}: {e}")


def prewarm_image_cache():
    """Background task to pre-generate thumbnails and previews for existing outputs."""
    try:
        ensure_cache_dirs()
        for f in sorted(OUTPUTS_DIR.glob("*.png"), key=lambda x: x.stat().st_mtime, reverse=True):
            stem = f.stem
            thumb_path = THUMBS_DIR / f"{stem}.webp"
            preview_path = PREVIEWS_DIR / f"{stem}.webp"
            if not thumb_path.exists() or not preview_path.exists():
                generate_image_derivatives(f.name)
    except Exception as e:
        print(f"[W] Prewarm cache error: {e}")


def snap_to_32(dim: int, max_dim: int = 4096) -> int:
    """Enforces strict 32-pixel increments for H3 / Qwen 2.1 VAE & vision tokens."""
    return max(256, min(max_dim, round(dim / 32) * 32))


def normalize_picture_refs(prompt: str, family: str = "p_h3_image") -> str:
    """Normalizes @imgN / <Picture N> / Picture N to match the active engine family's vision tag."""
    if not prompt:
        return prompt
    if family == "p_h3_image":
        # VERSION_P_H3_IMAGE in sd.cpp conditioner.hpp:2767 prefixes vision slots with "<Picture N>: "
        text = re.sub(r"@img(\d+)\b", r"<Picture \1>", prompt, flags=re.IGNORECASE)
        text = re.sub(r"(?<!<)\bPicture\s+(\d+)\b(?!>)", r"<Picture \1>", text, flags=re.IGNORECASE)
        return text
    if family == "minimax_h3":
        text = re.sub(r"@img(\d+)\b", r"Picture \1", prompt, flags=re.IGNORECASE)
        text = re.sub(r"<\s*Picture\s+(\d+)\s*>", r"Picture \1", text, flags=re.IGNORECASE)
        return text
    # Qwen-Image 2.1 vision slots in sd.cpp conditioner.hpp:2913 use <image1>, <image2>, ...
    text = re.sub(r"@img(\d+)\b", r"<image\1>", prompt, flags=re.IGNORECASE)
    text = re.sub(r"<?\bPicture\s+(\d+)\b>?", r"<image\1>", text, flags=re.IGNORECASE)
    return text


def strip_data_url_prefix(b64_or_url: str) -> str:
    if "," in b64_or_url and b64_or_url.startswith("data:"):
        return b64_or_url.split(",", 1)[1]
    return b64_or_url


def resize_reference_image_b64(data_url_or_b64: str, max_dim: int = 1280) -> str:
    """
    Normalizes reference images for Qwen-Image-2.1:
    1. Resolves local /outputs/ or /api/images/ URLs if 'Use as Picture 1' was clicked.
    2. Applies EXIF orientation transpose so phone/camera portraits are never rotated or flipped.
    3. Resizes to a 32px-aligned pixel area budget (~max_dim * max_dim, e.g. 1024x1568 for 2:3 at 1280 cap,
       or preserves native resolution snapped to 32px when max_dim <= 0)
       using high-precision Lanczos so Qwen3-VL vision slots and VAE reference latents match 1:1.
    """
    try:
        img_bytes: Optional[bytes] = None
        s = (data_url_or_b64 or "").strip()
        if s.startswith(("/outputs/", "/api/images/", "http://", "https://")):
            fname = s.split("?")[0].rstrip("/").split("/")[-1]
            local_file = resolve_output_png(fname)
            if local_file and local_file.exists():
                img_bytes = local_file.read_bytes()
        if img_bytes is None:
            raw_b64 = strip_data_url_prefix(s)
            img_bytes = base64.b64decode(raw_b64)

        img = Image.open(io.BytesIO(img_bytes))
        img = ImageOps.exif_transpose(img)
        w, h = img.size

        if max_dim > 0:
            max_area = float(max_dim * max_dim)
            cur_area = float(w * h)
            if cur_area > max_area:
                scale = math.sqrt(max_area / cur_area)
                new_w = snap_to_32(int(round(w * scale)))
                new_h = snap_to_32(int(round(h * scale)))
            else:
                new_w = snap_to_32(w)
                new_h = snap_to_32(h)
        else:
            # Native mode (0): preserve input resolution, snapped only to Qwen-Image-2.1's 32px grid
            new_w = snap_to_32(w)
            new_h = snap_to_32(h)

        if (new_w, new_h) != (w, h):
            img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
        print(f"[Ref] Reference image prepared: {w}x{h} -> {new_w}x{new_h} (cap={max_dim if max_dim > 0 else 'native'})")

        buf = io.BytesIO()
        img.save(buf, format="PNG")
        encoded = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:image/png;base64,{encoded}"
    except Exception:
        return data_url_or_b64


async def perform_image_upscale(
    img_bytes: bytes,
    method: str = "RealESRGAN_x4plus.pth",
    scale: float = 2.0,
    sharpen: float = 0.35,
    tile_size: int = 128,
) -> tuple[bytes, int, int]:
    """
    Executes VRAM-safe Highres / Post-Render upscaling across arbitrary scales (1.1x - 4.0x)
    and methods (RealESRGAN 4x+ Neural, Lanczos Crisp, Lanczos Pure, Bicubic, Bilinear, Nearest).
    """
    img = Image.open(io.BytesIO(img_bytes))
    orig_w, orig_h = img.size
    has_alpha = img.mode == "RGBA"
    alpha_ch = img.getchannel("A") if has_alpha else None
    rgb_img = img.convert("RGB")
    scale = max(1.05, min(4.0, float(scale)))
    target_w = max(64, int(round((orig_w * scale) / 8.0) * 8))
    target_h = max(64, int(round((orig_h * scale) / 8.0) * 8))

    method_norm = (method or "RealESRGAN_x4plus.pth").strip()
    upscaled_img: Optional[Image.Image] = None

    # 1. Try native tiled CUDA RealESRGAN when selected (sd-server requires 3-ch RGB and 4x output <= 64 MP)
    if (
        method_norm in ("RealESRGAN_x4plus.pth", "RealESRGAN_x4plus", "RealESRGAN (2nd-Pass DiT)", "realesrgan")
        and (orig_w * orig_h * 16) <= 64_000_000
    ):
        esrgan_model_path = MODELS_DIR / "upscalers" / "RealESRGAN_x4plus.pth"
        temp_up_in: Optional[Path] = None
        try:
            rgb_buf = io.BytesIO()
            rgb_img.save(rgb_buf, format="PNG")
            b64_in = base64.b64encode(rgb_buf.getvalue()).decode("ascii")
            esrgan_payload = {
                "image": f"data:image/png;base64,{b64_in}",
                "repeats": 1,
                "tile_size": tile_size or 128,
                "output_format": "png",
            }
            async with httpx.AsyncClient(timeout=120.0) as client:
                res = await client.post(f"{SD_SERVER_URL}/sdcpp/v1/upscale", json=esrgan_payload)
                if res.status_code == 200:
                    data = res.json()
                    imgs = data.get("images", [])
                    if imgs and imgs[0].get("b64_json"):
                        esr_bytes = base64.b64decode(imgs[0]["b64_json"])
                        upscaled_img = Image.open(io.BytesIO(esr_bytes)).convert("RGB")
                elif res.status_code == 404 and esrgan_model_path.exists():
                    # sd-server 3d0df00 routes standalone RealESRGAN through DGL
                    tmp_dir = OUTPUTS_DIR / ".dgl_tmp"
                    tmp_dir.mkdir(parents=True, exist_ok=True)
                    temp_up_in = tmp_dir / f"upscale_{int(time.time() * 1000)}.png"
                    temp_up_in.write_bytes(rgb_buf.getvalue())
                    dgl_src = build_upscale_dgl(
                        upscaler_path=esrgan_model_path,
                        input_path=temp_up_in,
                        tile_size=tile_size or 128,
                    )
                    sub_res = await client.post(f"{SD_SERVER_URL}/sdcpp/v1/dgl/jobs", json={"source": dgl_src})
                    if sub_res.status_code in (200, 202):
                        up_jid = sub_res.json().get("id")
                        for _ in range(180):
                            await asyncio.sleep(0.5)
                            jr = await client.get(f"{SD_SERVER_URL}/sdcpp/v1/jobs/{up_jid}")
                            if jr.status_code != 200:
                                continue
                            jdata = jr.json()
                            if jdata.get("status") == "completed":
                                media = (jdata.get("result") or {}).get("media") or []
                                if media and media[0].get("b64_json"):
                                    esr_bytes = base64.b64decode(media[0]["b64_json"])
                                    upscaled_img = Image.open(io.BytesIO(esr_bytes)).convert("RGB")
                                break
                            if jdata.get("status") in ("failed", "cancelled"):
                                break
                else:
                    print(f"[Upscale] RealESRGAN returned HTTP {res.status_code}: {res.text[:200]}")

                if upscaled_img is not None and upscaled_img.size != (target_w, target_h):
                    upscaled_img = upscaled_img.resize((target_w, target_h), Image.Resampling.LANCZOS)
        except Exception as up_err:
            print(f"[Upscale] RealESRGAN fallback to Lanczos: {up_err}")
            upscaled_img = None
        finally:
            if temp_up_in is not None:
                temp_up_in.unlink(missing_ok=True)

    # 2. Fallback or explicit algorithmic resamplers
    if upscaled_img is None:
        if method_norm in ("nearest", "Nearest"):
            resample_filter = Image.Resampling.NEAREST
        elif method_norm in ("bilinear", "Bilinear"):
            resample_filter = Image.Resampling.BILINEAR
        elif method_norm in ("bicubic", "Bicubic (Smooth)"):
            resample_filter = Image.Resampling.BICUBIC
        else:
            resample_filter = Image.Resampling.LANCZOS

        upscaled_img = rgb_img.resize((target_w, target_h), resample_filter)

    # 3. Optional Micro-Contrast / Edge Crispening Pass
    effective_sharpen = sharpen
    if method_norm in ("lanczos_crisp", "Lanczos (Crisp Detail + Unsharp)") and effective_sharpen < 0.25:
        effective_sharpen = 0.45

    if effective_sharpen > 0.02 and method_norm not in ("nearest", "Nearest", "lanczos", "Lanczos (Pure)"):
        percent = int(min(250, max(20, effective_sharpen * 160)))
        upscaled_img = upscaled_img.convert("RGB").filter(
            ImageFilter.UnsharpMask(radius=1.15, percent=percent, threshold=2)
        )

    if has_alpha and alpha_ch is not None:
        resized_alpha = alpha_ch.resize((target_w, target_h), Image.Resampling.LANCZOS)
        r, g, b = upscaled_img.convert("RGB").split()
        upscaled_img = Image.merge("RGBA", (r, g, b, resized_alpha))

    out_buf = io.BytesIO()
    upscaled_img.save(out_buf, format="PNG")
    return out_buf.getvalue(), target_w, target_h


POST_PASS_ONLY_UPSCALERS = {
    "post_esrgan": "RealESRGAN_x4plus.pth",
    "post_lanczos_crisp": "lanczos_crisp",
    "post_lanczos": "lanczos",
    "post_bicubic": "bicubic",
}

NATIVE_HIRES_UPSCALER_MAP = {
    "RealESRGAN_x4plus.pth": "RealESRGAN_x4plus",
    "RealESRGAN_x4plus": "RealESRGAN_x4plus",
    "RealESRGAN (2nd-Pass DiT)": "RealESRGAN_x4plus",
    "Latent (bicubic antialiased)": "Latent (bicubic antialiased)",
    "Latent (bicubic)": "Latent (bicubic)",
    "Latent (antialiased)": "Latent (antialiased)",
    "Latent (nearest-exact)": "Latent (nearest-exact)",
    "Latent (nearest)": "Latent (nearest)",
    "Latent": "Latent",
    "Lanczos": "Lanczos",
    "lanczos_crisp": "Lanczos",
    "lanczos": "Lanczos",
    "bicubic": "Latent (bicubic)",
    "bilinear": "Latent (antialiased)",
    "Nearest": "Nearest",
    "nearest": "Nearest",
}


@app.post("/api/generate")
async def generate_image(req: GenerateRequest):
    if not engine.is_running():
        raise HTTPException(status_code=503, detail="sd-server backend is not running")

    hw = engine.get_hardware_stats()
    is_high_vram = hw.get("tier") == "high_vram"
    is_mid_vram = hw.get("tier") == "mid_vram"
    max_canvas_dim = int(hw.get("max_dim", 2752))

    # Enforce strict 32px multiples
    w = snap_to_32(req.width, max_dim=max_canvas_dim)
    h = snap_to_32(req.height, max_dim=max_canvas_dim)

    is_minimax = (engine.active_family in ("p_h3_image", "minimax_h3"))
    if is_minimax and req.ref_images and min(w, h) < 1024:
        scale_1k = 1024.0 / float(min(w, h))
        w = snap_to_32(int(round(w * scale_1k)), max_dim=max_canvas_dim)
        h = snap_to_32(int(round(h * scale_1k)), max_dim=max_canvas_dim)

    # Resolve random seed (-1) upfront so the exact reproducible seed is sent and stored
    actual_seed = req.seed if (req.seed is not None and req.seed >= 0) else random.randint(1, 2147483647)
    req.seed = actual_seed
    batch_count = max(1, min(16, int(req.batch_count or 1)))
    eff_prompt = normalize_picture_refs(req.prompt, family=engine.active_family)

    # Build native /sdcpp/v1/img_gen payload
    payload: Dict[str, Any] = {
        "prompt": eff_prompt,
        "negative_prompt": req.negative_prompt,
        "width": w,
        "height": h,
        "strength": req.strength,
        "seed": actual_seed,
        "batch_count": batch_count,
        "output_format": req.output_format,
        "output_compression": req.output_compression,
        "preview": req.preview,
        "preview_interval": max(1, req.preview_interval),
    }

    active_sigmas = list(OFFICIAL_MINIMAX_H3_SIGMAS) if is_minimax else list(OFFICIAL_TURBO_SIGMAS)
    active_default_steps = 8

    # Reference images & hardware-aware resolution cap
    capped_refs: List[str] = []
    if req.ref_images:
        if is_minimax:
            if is_high_vram:
                max_cap = 2048
            elif is_mid_vram or len(req.ref_images) == 1:
                max_cap = 1536
            else:
                max_cap = 1280
        elif is_high_vram:
            max_cap = 1536 if len(req.ref_images) >= 2 else 2048
        elif is_mid_vram:
            max_cap = 1280 if len(req.ref_images) >= 2 else 1536
        else:
            max_cap = 1024 if len(req.ref_images) >= 2 else 1280

        if is_high_vram:
            eff_ref_max_dim = min(req.ref_max_dim, 2048) if req.ref_max_dim > 0 else max_cap
        elif is_minimax or len(req.ref_images) >= 2:
            eff_ref_max_dim = min(req.ref_max_dim, max_cap) if req.ref_max_dim > 0 else max_cap
        else:
            eff_ref_max_dim = req.ref_max_dim
        capped_refs = [resize_reference_image_b64(r, eff_ref_max_dim) for r in req.ref_images]
        payload["ref_images"] = capped_refs

    if req.init_image:
        payload["init_image"] = req.init_image
    if req.mask_image:
        payload["mask_image"] = req.mask_image
    if req.image_preprocess:
        payload["image_preprocess"] = req.image_preprocess

    # Sampling parameters
    sigmas = active_sigmas if req.use_turbo_sigmas else (req.sample_params.custom_sigmas or [])
    eff_scheduler = "discrete" if (is_minimax and req.use_turbo_sigmas) else req.sample_params.scheduler
    eff_method = req.sample_params.sample_method or "euler"
    sample_params_payload: Dict[str, Any] = {
        "scheduler": eff_scheduler,
        "sample_method": eff_method,
        "sample_steps": active_default_steps if req.use_turbo_sigmas else req.sample_params.sample_steps,
        "custom_sigmas": sigmas,
        "flow_shift": req.sample_params.flow_shift,
        "guidance": {
            "txt_cfg": req.sample_params.guidance.txt_cfg,
            "distilled_guidance": req.sample_params.guidance.distilled_guidance,
        }
    }
    if req.sample_params.guidance.img_cfg is not None:
        sample_params_payload["guidance"]["img_cfg"] = req.sample_params.guidance.img_cfg
    payload["sample_params"] = sample_params_payload

    # DiT Acceleration Caching (easycache / dbcache / taylorseer / cache-dit)
    cache_mode_norm = (req.cache_mode or "disabled").strip()
    if cache_mode_norm == "cache_dit":
        cache_mode_norm = "cache-dit"
    if cache_mode_norm and cache_mode_norm != "disabled":
        payload["cache_mode"] = cache_mode_norm
        if req.cache_option and req.cache_option.strip():
            payload["cache_option"] = req.cache_option.strip()
        elif cache_mode_norm == "easycache":
            payload["cache_option"] = "threshold=0.20,start=0.15,end=0.90"
        elif cache_mode_norm in ("dbcache", "taylorseer", "cache-dit"):
            payload["cache_option"] = "Fn=8,Bn=8,threshold=0.12,warmup=2"

    # LoRAs
    if req.loras:
        payload["lora"] = [
            {"path": l.path, "multiplier": l.multiplier, "is_high_noise": l.is_high_noise}
            for l in req.loras
        ]

    # Auto-enable VAE tiling: > 4 MP on high-VRAM A100, or >= 1.2 MP on 8GB GPUs; MiniMax-H3 uses 256x256 ViT tiles
    if is_minimax:
        h3_tile_needed = (not is_high_vram) or req.vae_tiling_params.enabled or req.hires.enabled or (w * h > 4_194_304)
        payload["vae_tiling_params"] = {
            "enabled": h3_tile_needed,
            "temporal_tiling": False,
            "tile_size_w": 512 if is_high_vram else 256,
            "tile_size_h": 512 if is_high_vram else 256,
            "target_overlap": 0.25,
            "extra_tiling_args": req.vae_tiling_params.extra_tiling_args or "",
        }
    else:
        auto_tile = req.vae_tiling_params.enabled or req.hires.enabled or (w * h > 4_194_304 if is_high_vram else (w * h >= 1280 * 1024 or bool(req.ref_images)))
        payload["vae_tiling_params"] = {
            "enabled": auto_tile,
            "temporal_tiling": False,
            "tile_size_w": max(512, req.vae_tiling_params.tile_size_w or 0),
            "tile_size_h": max(512, req.vae_tiling_params.tile_size_h or 0),
            "target_overlap": min(0.125, req.vae_tiling_params.target_overlap or 0.125),
            "extra_tiling_args": req.vae_tiling_params.extra_tiling_args or "",
        }

    # Highres Fix: Native 2nd-Pass DiT in sd-server (with 32px-aligned target_width & target_height)
    post_upscale_cfg: Optional[Dict[str, Any]] = None
    eff_out_w, eff_out_h = w, h
    if req.hires.enabled:
        target_w = snap_to_32(int(round(w * req.hires.scale)), max_dim=8192 if is_high_vram else 5120)
        target_h = snap_to_32(int(round(h * req.hires.scale)), max_dim=8192 if is_high_vram else 5120)
        eff_out_w, eff_out_h = target_w, target_h
        upscaler_choice = (req.hires.upscaler or "Latent (bicubic antialiased)").strip()

        if upscaler_choice in POST_PASS_ONLY_UPSCALERS:
            post_upscale_cfg = {
                "enabled": True,
                "method": POST_PASS_ONLY_UPSCALERS[upscaler_choice],
                "scale": req.hires.scale,
                "sharpen": req.hires.sharpen,
                "tile_size": req.hires.upscale_tile_size or 128,
            }
        else:
            native_upscaler = NATIVE_HIRES_UPSCALER_MAP.get(
                upscaler_choice,
                upscaler_choice.replace(" (2nd-Pass DiT)", "").replace(".pth", ""),
            )
            max_native_dit_pixels = 8_500_000 if is_high_vram else (4_500_000 if is_mid_vram else 2_600_000)
            force_post_upscale = (
                (not is_minimax and native_upscaler == "RealESRGAN_x4plus")
                or (not is_minimax and bool(capped_refs) and (w * h > 1024 * 1024) and not is_high_vram)
                or (target_w * target_h > max_native_dit_pixels)
            )
            if force_post_upscale:
                post_method = "RealESRGAN_x4plus.pth" if native_upscaler == "RealESRGAN_x4plus" else "lanczos_crisp"
                post_upscale_cfg = {
                    "enabled": True,
                    "method": post_method,
                    "scale": req.hires.scale,
                    "sharpen": req.hires.sharpen,
                    "tile_size": req.hires.upscale_tile_size or 128,
                }
                print(f"[Hires] Routing {w}x{h} -> {target_w}x{target_h} ({upscaler_choice}) via VRAM/RGB-safe post_upscale ({post_method})")
            else:
                payload["hires"] = {
                    "enabled": True,
                    "upscaler": native_upscaler,
                    "scale": req.hires.scale,
                    "target_width": target_w,
                    "target_height": target_h,
                    "steps": req.hires.steps,
                    "denoising_strength": req.hires.denoising_strength,
                    "custom_sigmas": req.hires.custom_sigmas if req.hires.custom_sigmas else [],
                    "upscale_tile_size": req.hires.upscale_tile_size or 128,
                }

    # Qwen 2.1 multi-ref / high-res (>1 MP) DGL route:
    # sd-server 3d0df00's /sdcpp/v1/img_gen hardcodes reference resizing to width*height for Qwen 2.1
    # (generation_image.cpp:39), causing 1.5K/2K edits to OOM 8GB GPUs. Routing via /sdcpp/v1/dgl/jobs
    # caps references and supports batch_count > 1 via shared prompt encoding!
    use_qwen21_dgl = (
        (not is_minimax)
        and bool(capped_refs)
        and ((w * h > 1024 * 1024) or (batch_count > 1))
        and (not req.init_image)
        and (not req.mask_image)
        and ("hires" not in payload)
    )

    dgl_temp_files: List[Path] = []
    endpoint_url = f"{SD_SERVER_URL}/sdcpp/v1/img_gen"
    request_body: Dict[str, Any] = payload

    if use_qwen21_dgl:
        mpaths = engine.get_active_model_paths()
        if (
            mpaths.get("diffusion_model")
            and mpaths.get("llm")
            and mpaths.get("vae")
        ):
            if is_high_vram:
                max_ref_area = 1536 * 1536
            else:
                max_ref_area = (896 * 896) if (len(capped_refs) >= 2 and (w * h) >= 1536 * 2048) else (1024 * 1024)
            dgl_temp_files, ref_sizes = save_dgl_ref_images(
                capped_refs,
                OUTPUTS_DIR / ".dgl_tmp",
                max_area=max_ref_area,
            )
            dgl_source = build_qwen21_edit_dgl(
                model_path=mpaths["diffusion_model"],
                text_path=mpaths["llm"],
                vision_path=mpaths.get("llm_vision"),
                vae_path=mpaths["vae"],
                lora_dir=mpaths["lora_dir"] or (MODELS_DIR / "loras"),
                ref_paths=dgl_temp_files,
                ref_sizes=ref_sizes,
                prompt=payload["prompt"],
                negative_prompt=payload["negative_prompt"],
                width=w,
                height=h,
                seed=actual_seed,
                batch_count=batch_count,
                steps=sample_params_payload["sample_steps"],
                scheduler=eff_scheduler,
                method=eff_method,
                custom_sigmas=sigmas,
                txt_cfg=req.sample_params.guidance.txt_cfg,
                distilled_guidance=req.sample_params.guidance.distilled_guidance,
                loras=payload.get("lora") or [],
                cache_mode=payload.get("cache_mode", "disabled"),
                cache_option=payload.get("cache_option", ""),
                enable_preview=(req.preview != "none"),
                vae_tiling=payload.get("vae_tiling_params") or {},
            )
            endpoint_url = f"{SD_SERVER_URL}/sdcpp/v1/dgl/jobs"
            request_body = {"source": dgl_source}
            print(f"[DGL] Routing Qwen 2.1 {w}x{h} (batch={batch_count}, {len(dgl_temp_files)} refs @ {ref_sizes}) via /sdcpp/v1/dgl/jobs")

    # Forward request to sd-server
    async with httpx.AsyncClient(timeout=30.0) as client:
        try:
            res = await client.post(endpoint_url, json=request_body)
            if res.status_code in [200, 202]:
                data = res.json()
                job_id = data.get("id")
                submitted_at = time.time()
                # Pre-save lightweight parameters (without raw base64 images) for database recording upon completion
                req_dict = req.model_dump() if hasattr(req, "model_dump") else req.dict()
                if req_dict.get("ref_images"):
                    req_dict["ref_images_count"] = len(req_dict["ref_images"])
                    req_dict.pop("ref_images", None)
                req_dict.pop("init_image", None)
                req_dict.pop("mask_image", None)
                job_meta_path = OUTPUTS_DIR / f"{job_id}.meta.json"
                ad_cfg_dump = (
                    (req.adetailer.model_dump() if hasattr(req.adetailer, "model_dump") else req.adetailer.dict())
                    if (req.adetailer and req.adetailer.enabled)
                    else None
                )
                with open(job_meta_path, "w", encoding="utf-8") as f:
                    json.dump({
                        "request": req_dict,
                        "submitted_at": submitted_at,
                        "effective_width": eff_out_w,
                        "effective_height": eff_out_h,
                        "post_upscale": post_upscale_cfg,
                        "adetailer_cfg": ad_cfg_dump,
                        "adetailer_refs": capped_refs if (ad_cfg_dump and req.adetailer.use_ref_images) else [],
                        "dgl_temp_files": [str(p) for p in dgl_temp_files],
                    }, f)
                if job_id:
                    _tracked_jobs[job_id] = {
                        "id": job_id,
                        "status": data.get("status") or "queued",
                        "submitted_at": submitted_at,
                        "updated_at": submitted_at,
                        "progress": data.get("progress") or {"stage": "queued", "completed": 0, "total": 1},
                        "error": None,
                    }
                    _prune_tracked_jobs()
                    if job_id not in _active_watcher_tasks:
                        _active_watcher_tasks[job_id] = asyncio.create_task(_watch_job_until_done(job_id))
                    data["submitted_at"] = submitted_at
                    data["server_time"] = submitted_at
                return data
            else:
                for tf in dgl_temp_files:
                    tf.unlink(missing_ok=True)
                raise HTTPException(status_code=res.status_code, detail=res.text)
        except Exception as e:
            for tf in dgl_temp_files:
                tf.unlink(missing_ok=True)
            raise HTTPException(status_code=500, detail=f"Failed submitting job: {e}")


# In-memory cache, server-side watchers, and per-job locks so completed jobs are finalized ONCE
_completed_jobs_cache: Dict[str, Dict[str, Any]] = {}
_job_completion_locks: Dict[str, asyncio.Lock] = {}
_job_post_progress: Dict[str, Dict[str, Any]] = {}
_active_finalizing_tasks: Dict[str, asyncio.Task] = {}
_active_watcher_tasks: Dict[str, asyncio.Task] = {}
_tracked_jobs: Dict[str, Dict[str, Any]] = {}
_RECENT_JOB_TTL_SEC = 1800


def _get_job_lock(job_id: str) -> asyncio.Lock:
    lock = _job_completion_locks.get(job_id)
    if lock is None:
        lock = asyncio.Lock()
        _job_completion_locks[job_id] = lock
    return lock


def _prune_tracked_jobs():
    if len(_tracked_jobs) <= 40:
        return
    sorted_items = sorted(_tracked_jobs.items(), key=lambda kv: kv[1].get("updated_at", 0.0))
    for jid, info in sorted_items:
        if len(_tracked_jobs) <= 30:
            break
        if info.get("status") in ("completed", "failed", "cancelled"):
            _tracked_jobs.pop(jid, None)
            _completed_jobs_cache.pop(jid, None)
            _job_completion_locks.pop(jid, None)


def _cleanup_job_meta_and_temps(job_id: str) -> None:
    meta_file = OUTPUTS_DIR / f"{job_id}.meta.json"
    if meta_file.exists():
        try:
            with open(meta_file, "r", encoding="utf-8") as f:
                meta = json.load(f)
            for tf_str in meta.get("dgl_temp_files") or []:
                try:
                    Path(tf_str).unlink(missing_ok=True)
                except Exception:
                    pass
        except Exception:
            pass
        meta_file.unlink(missing_ok=True)


def _seed_post_progress_from_meta(job_id: str):
    if job_id in _job_post_progress or job_id in _completed_jobs_cache:
        return
    meta_file = OUTPUTS_DIR / f"{job_id}.meta.json"
    if not meta_file.exists():
        return
    try:
        with open(meta_file, "r", encoding="utf-8") as f:
            meta = json.load(f)
        post_up = meta.get("post_upscale")
        ad_cfg = meta.get("adetailer_cfg")
        if post_up and post_up.get("enabled"):
            _job_post_progress[job_id] = {
                "stage": "upscale",
                "completed": 1,
                "total": 1,
                "message": f"UPSCALE // {post_up.get('scale', 1.5)}x REFINER...",
            }
        elif ad_cfg and ad_cfg.get("enabled"):
            _job_post_progress[job_id] = {
                "stage": "adetailer",
                "completed": 0,
                "total": 8,
                "message": "ADETAILER // DETECTING TARGETS (YOLOv8n)...",
            }
    except Exception:
        pass


async def _finalize_job(job_id: str, job: Dict[str, Any]) -> Dict[str, Any]:
    """Lock-protected background finalizer for completed jobs (handles upscale, ADetailer, and database recording)."""
    async with _get_job_lock(job_id):
        if job_id in _completed_jobs_cache:
            return _completed_jobs_cache[job_id]
        try:
            saved_urls = []
            saved_filenames = []
            result = job.get("result") or {}
            images = result.get("images") or result.get("media") or []

            # Read job metadata
            meta_file = OUTPUTS_DIR / f"{job_id}.meta.json"
            meta = {}
            if meta_file.exists():
                try:
                    with open(meta_file, "r", encoding="utf-8") as f:
                        meta = json.load(f)
                except Exception:
                    pass
            for tf_str in meta.get("dgl_temp_files") or []:
                try:
                    Path(tf_str).unlink(missing_ok=True)
                except Exception:
                    pass

            req_info = meta.get("request", {})
            post_upscale = meta.get("post_upscale")
            adetailer_cfg = meta.get("adetailer_cfg")
            adetailer_refs = meta.get("adetailer_refs") or []
            seed = req_info.get("seed", -1)
            now_str = datetime.now().strftime("%Y%m%d_%H%M%S")
            final_w = meta.get("effective_width", req_info.get("width", 1024))
            final_h = meta.get("effective_height", req_info.get("height", 1024))
            all_ad_detections: List[Dict[str, Any]] = []
            ad_elapsed_total = 0.0

            # Deterministic filename per job_id + idx so it can never be written twice
            safe_jid = "".join(c for c in job_id if c.isalnum() or c in ("_", "-"))[:16].strip("_")
            for idx, img_obj in enumerate(images):
                b64_str = img_obj.get("b64_json", "")
                if b64_str:
                    fname = f"{now_str}_{safe_jid}_{idx}.png"
                    fpath = OUTPUTS_DIR / fname
                    img_bytes = base64.b64decode(b64_str)

                    # Extract actual seed embedded by stable-diffusion.cpp if seed was < 0
                    if seed is None or seed < 0:
                        try:
                            with Image.open(io.BytesIO(img_bytes)) as pil_im:
                                params_str = (pil_im.info or {}).get("parameters", "")
                                m = re.search(r"Seed:\s*(\d+)", params_str)
                                if m:
                                    seed = int(m.group(1))
                        except Exception:
                            pass

                    if post_upscale and post_upscale.get("enabled"):
                        _job_post_progress[job_id] = {
                            "stage": "upscale",
                            "completed": 1,
                            "total": 1,
                            "message": f"UPSCALE // {post_upscale.get('scale', 1.5)}x REFINER...",
                        }
                        img_bytes, final_w, final_h = await perform_image_upscale(
                            img_bytes=img_bytes,
                            method=post_upscale.get("method", "RealESRGAN_x4plus.pth"),
                            scale=float(post_upscale.get("scale", 1.5)),
                            sharpen=float(post_upscale.get("sharpen", 0.35)),
                            tile_size=int(post_upscale.get("tile_size", 128)),
                        )

                    if adetailer_cfg and adetailer_cfg.get("enabled"):
                        ad_t0 = time.time()
                        def progress_callback(msg: str, comp: int = 0, tot: int = 8):
                            _job_post_progress[job_id] = {
                                "stage": "adetailer",
                                "completed": comp,
                                "total": tot,
                                "message": msg,
                            }
                        _job_post_progress[job_id] = {
                            "stage": "adetailer",
                            "completed": 0,
                            "total": 8,
                            "message": "ADETAILER // DETECTING TARGETS (YOLOv8n)...",
                        }
                        try:
                            img_bytes, ad_dets = await run_adetailer_pipeline(
                                img_bytes=img_bytes,
                                ad_config=adetailer_cfg,
                                base_prompt=req_info.get("prompt", ""),
                                base_negative_prompt=req_info.get("negative_prompt", ""),
                                capped_ref_images=adetailer_refs,
                                loras=[
                                    {"path": l.get("path"), "multiplier": l.get("multiplier", 1.0), "is_high_noise": l.get("is_high_noise", False)}
                                    for l in (req_info.get("loras") or [])
                                    if l.get("path")
                                ],
                                seed=seed if (seed and seed > 0) else 42,
                                sample_params=req_info.get("sample_params"),
                                progress_cb=progress_callback,
                            )
                            all_ad_detections.extend(ad_dets)
                        except Exception as ad_err:
                            print(f"[ADetailer] Warning during job {job_id}: {ad_err}")
                        ad_elapsed_total += (time.time() - ad_t0)

                    with open(fpath, "wb") as f:
                        f.write(img_bytes)
                    generate_image_derivatives(fname)
                    saved_filenames.append(fname)
                    saved_urls.append(f"/outputs/{fname}")

            _job_post_progress.pop(job_id, None)

            # Elapsed time calculation
            started = job.get("started")
            completed = job.get("completed")
            base_elapsed = (completed - started) / 1000.0 if (started and completed) else 0.0
            elapsed = round(base_elapsed + ad_elapsed_total, 2)

            # Save to database even if client disconnected/slept before polling!
            if saved_filenames:
                gen_record = {
                    "id": job_id,
                    "created_at": int(time.time()),
                    "mode": req_info.get("mode", "t2i"),
                    "prompt": req_info.get("prompt", ""),
                    "negative_prompt": req_info.get("negative_prompt", ""),
                    "width": final_w,
                    "height": final_h,
                    "steps": req_info.get("sample_params", {}).get("sample_steps") or (6 if engine.active_family == "minimax_h3" else 8),
                    "cfg_scale": req_info.get("sample_params", {}).get("guidance", {}).get("txt_cfg", 1.0),
                    "seed": seed,
                    "sampler": req_info.get("sample_params", {}).get("sample_method", "euler"),
                    "scheduler": req_info.get("sample_params", {}).get("scheduler", "discrete"),
                    "loras": req_info.get("loras", []),
                    "params": req_info,
                    "image_filenames": saved_filenames,
                    "elapsed_seconds": elapsed,
                    "favorite": 0,
                }
                add_generation(gen_record)
                schedule_output_sync(saved_filenames, {
                    "id": job_id,
                    "prompt": req_info.get("prompt", ""),
                    "width": final_w,
                    "height": final_h,
                    "seed": seed,
                    "batch_count": len(saved_filenames),
                    "model": engine.active_model_label,
                    "elapsed_seconds": elapsed,
                })
            if meta_file.exists():
                meta_file.unlink(missing_ok=True)

            # Strip huge raw base64 payloads from the JSON response so LAN / Mobile receives < 1 KB!
            submitted_ts = meta.get("submitted_at") or (_tracked_jobs.get(job_id) or {}).get("submitted_at")
            base_seed = seed if (seed and seed >= 0) else 42
            lightweight_job = {
                "id": job_id,
                "status": "completed",
                "image_urls": saved_urls,
                "preview_urls": [f"/api/images/preview/{fn}" for fn in saved_filenames],
                "thumb_urls": [f"/api/images/thumbnail/{fn}" for fn in saved_filenames],
                "elapsed_seconds": elapsed,
                "final_width": final_w,
                "final_height": final_h,
                "seed": seed,
                "seeds": [base_seed + i for i in range(len(saved_filenames))],
                "adetailer_detections": all_ad_detections,
                "submitted_at": submitted_ts,
            }
            _completed_jobs_cache[job_id] = lightweight_job
            if job_id in _tracked_jobs:
                _tracked_jobs[job_id].update({
                    "status": "completed",
                    "updated_at": time.time(),
                    "progress": {"stage": "completed", "completed": 1, "total": 1},
                })
            return lightweight_job
        except Exception as fin_err:
            print(f"[Finalize] Error finalizing job {job_id}: {fin_err}")
            err_res = {
                "id": job_id,
                "status": "failed",
                "error": f"Finalization error: {fin_err}",
            }
            if job_id in _tracked_jobs:
                _tracked_jobs[job_id].update({
                    "status": "failed",
                    "updated_at": time.time(),
                    "error": err_res["error"],
                })
            return err_res
        finally:
            _job_post_progress.pop(job_id, None)
            _active_finalizing_tasks.pop(job_id, None)


async def _watch_job_until_done(job_id: str):
    """
    Autonomous server-side watcher started immediately on job submission.
    Ensures generation finishes, runs post-upscale / ADetailer, saves PNGs, and records
    into SQLite Archive even when a mobile client sleeps, loses focus, or closes the tab.
    """
    max_watch_sec = 1800.0
    t_start = time.time()
    consecutive_errors = 0
    try:
        async with httpx.AsyncClient(timeout=8.0) as client:
            while (time.time() - t_start) < max_watch_sec:
                await asyncio.sleep(0.5)
                if job_id in _completed_jobs_cache:
                    return

                try:
                    res = await client.get(f"{SD_SERVER_URL}/sdcpp/v1/jobs/{job_id}")
                except Exception:
                    consecutive_errors += 1
                    if not engine.is_running() and consecutive_errors >= 10:
                        if job_id in _tracked_jobs:
                            _tracked_jobs[job_id].update({
                                "status": "failed",
                                "updated_at": time.time(),
                                "error": "CUDA engine stopped during generation",
                            })
                        _cleanup_job_meta_and_temps(job_id)
                        return
                    continue

                if res.status_code == 404:
                    consecutive_errors += 1
                    if consecutive_errors >= 12:
                        _cleanup_job_meta_and_temps(job_id)
                        if job_id in _tracked_jobs:
                            _tracked_jobs[job_id].update({
                                "status": "failed",
                                "updated_at": time.time(),
                                "error": "Job expired or lost on CUDA engine",
                            })
                        return
                    continue

                if res.status_code != 200:
                    consecutive_errors += 1
                    continue

                consecutive_errors = 0
                job = res.json()
                status = job.get("status", "generating")

                if status == "completed" and job.get("result"):
                    _seed_post_progress_from_meta(job_id)
                    await _finalize_job(job_id, job)
                    return

                if status in ("failed", "cancelled"):
                    _cleanup_job_meta_and_temps(job_id)
                    if job_id in _tracked_jobs:
                        _tracked_jobs[job_id].update({
                            "status": status,
                            "updated_at": time.time(),
                            "error": job.get("error"),
                        })
                    return

                if job_id in _tracked_jobs:
                    _tracked_jobs[job_id].update({
                        "status": status,
                        "updated_at": time.time(),
                        "progress": job.get("progress") or _tracked_jobs[job_id].get("progress"),
                    })
    except asyncio.CancelledError:
        return
    except Exception as e:
        print(f"[Watcher] Unexpected error watching job {job_id}: {e}")
    finally:
        _active_watcher_tasks.pop(job_id, None)


@app.get("/api/jobs/active")
async def get_active_jobs():
    """Returns active/finalizing jobs and recent completed job for mobile sleep/reload recovery."""
    now = time.time()
    active_list = []
    latest_completed = None

    for jid, info in sorted(_tracked_jobs.items(), key=lambda kv: kv[1].get("submitted_at", 0.0), reverse=True):
        st = info.get("status")
        if jid in _completed_jobs_cache:
            if latest_completed is None and (now - info.get("updated_at", 0.0)) <= _RECENT_JOB_TTL_SEC:
                latest_completed = {
                    **_completed_jobs_cache[jid],
                    "submitted_at": info.get("submitted_at"),
                    "completed_at": info.get("updated_at"),
                }
            continue
        if jid in _job_post_progress or jid in _active_finalizing_tasks or jid in _active_watcher_tasks or st in ("queued", "generating"):
            prog = _job_post_progress.get(jid) or info.get("progress") or {}
            active_list.append({
                "id": jid,
                "status": "generating",
                "progress": prog,
                "submitted_at": info.get("submitted_at"),
                "updated_at": info.get("updated_at"),
            })

    return {
        "active_jobs": active_list,
        "latest_completed": latest_completed,
        "server_time": now,
    }


@app.get("/api/jobs/{job_id}")
async def get_job_status(job_id: str):
    # 1. Fast path: if this job was already finalized, return the cached summary immediately!
    if job_id in _completed_jobs_cache:
        return _completed_jobs_cache[job_id]

    tracked = _tracked_jobs.get(job_id)

    if job_id in _job_post_progress:
        return {
            "id": job_id,
            "status": "generating",
            "progress": _job_post_progress[job_id],
            "submitted_at": tracked.get("submitted_at") if tracked else None,
            "server_time": time.time(),
        }

    if tracked and tracked.get("status") in ("failed", "cancelled"):
        return {
            "id": job_id,
            "status": tracked["status"],
            "error": tracked.get("error"),
            "submitted_at": tracked.get("submitted_at"),
        }

    async with httpx.AsyncClient(timeout=8.0) as client:
        try:
            res = await client.get(f"{SD_SERVER_URL}/sdcpp/v1/jobs/{job_id}")
            if res.status_code == 404:
                if job_id in _completed_jobs_cache:
                    return _completed_jobs_cache[job_id]
                raise HTTPException(status_code=404, detail=res.text)
            if res.status_code != 200:
                raise HTTPException(status_code=res.status_code, detail=res.text)
            job = res.json()
        except HTTPException:
            raise
        except Exception as e:
            if job_id in _completed_jobs_cache:
                return _completed_jobs_cache[job_id]
            if tracked:
                return {
                    "id": job_id,
                    "status": "generating",
                    "progress": _job_post_progress.get(job_id) or tracked.get("progress") or {},
                    "submitted_at": tracked.get("submitted_at"),
                    "server_time": time.time(),
                }
            raise HTTPException(status_code=500, detail=str(e))

    # 2. If main generation completed on sd-server, ensure finalizer runs ONCE
    if job.get("status") == "completed" and job.get("result"):
        if job_id in _completed_jobs_cache:
            return _completed_jobs_cache[job_id]

        if job_id not in _active_finalizing_tasks and job_id not in _active_watcher_tasks:
            _seed_post_progress_from_meta(job_id)
            _active_finalizing_tasks[job_id] = asyncio.create_task(_finalize_job(job_id, job))

        if job_id in _job_post_progress:
            return {
                "id": job_id,
                "status": "generating",
                "progress": _job_post_progress[job_id],
                "submitted_at": tracked.get("submitted_at") if tracked else None,
                "server_time": time.time(),
            }

        if job_id in _completed_jobs_cache:
            return _completed_jobs_cache[job_id]

        return {
            "id": job_id,
            "status": "generating",
            "progress": {"stage": "post_process", "completed": 1, "total": 1, "message": "FINALIZING MASTER DERIVATIVES..."},
            "submitted_at": tracked.get("submitted_at") if tracked else None,
            "server_time": time.time(),
        }

    if tracked:
        job["submitted_at"] = tracked.get("submitted_at")
    job["server_time"] = time.time()
    return job


@app.post("/api/jobs/{job_id}/cancel")
async def cancel_job(job_id: str):
    async with httpx.AsyncClient(timeout=10.0) as client:
        try:
            res = await client.post(f"{SD_SERVER_URL}/sdcpp/v1/jobs/{job_id}/cancel")
            return res.json()
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/upscale")
async def standalone_upscale(req: StandaloneUpscaleRequest):
    """Standalone on-demand upscaler supporting RealESRGAN 4x+, Lanczos Crisp, Bicubic, Bilinear, Nearest & arbitrary scales."""
    try:
        img_str = req.image
        if img_str.startswith("/outputs/") or img_str.startswith("http"):
            # Resolve local file path if an output URL was passed
            fname = img_str.split("/outputs/")[-1].split("?")[0]
            local_file = OUTPUTS_DIR / fname
            if local_file.exists():
                img_bytes = local_file.read_bytes()
            else:
                async with httpx.AsyncClient(timeout=15.0) as client:
                    r = await client.get(img_str)
                    img_bytes = r.content
        else:
            raw_b64 = strip_data_url_prefix(img_str)
            img_bytes = base64.b64decode(raw_b64)

        out_bytes, out_w, out_h = await perform_image_upscale(
            img_bytes=img_bytes,
            method=req.method or req.upscaler or "RealESRGAN_x4plus.pth",
            scale=req.scale or 2.0,
            sharpen=req.sharpen,
            tile_size=req.tile_size or 128,
        )

        now_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        fname = f"upscale_{now_str}_{out_w}x{out_h}.png"
        fpath = OUTPUTS_DIR / fname
        fpath.write_bytes(out_bytes)
        generate_image_derivatives(fname)

        return {
            "status": "completed",
            "width": out_w,
            "height": out_h,
            "method": req.method,
            "scale": req.scale,
            "image_urls": [f"/outputs/{fname}"],
            "preview_urls": [f"/api/images/preview/{fname}"],
            "thumb_urls": [f"/api/images/thumbnail/{fname}"],
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Upscale failed: {e}")


@app.post("/api/adetailer")
async def standalone_adetailer(req: StandaloneAdetailerRequest):
    """Standalone on-demand YOLOv8n ADetailer face/hand/person detection & reference-aware crop inpainting."""
    try:
        img_str = req.image
        if img_str.startswith("/outputs/") or img_str.startswith("http"):
            fname = img_str.split("/outputs/")[-1].split("?")[0]
            local_file = OUTPUTS_DIR / fname
            if local_file.exists():
                img_bytes = local_file.read_bytes()
            else:
                async with httpx.AsyncClient(timeout=15.0) as client:
                    r = await client.get(img_str)
                    img_bytes = r.content
        else:
            raw_b64 = strip_data_url_prefix(img_str)
            img_bytes = base64.b64decode(raw_b64)

        capped_refs: List[str] = []
        if req.use_ref_images and req.ref_images:
            eff_cap = req.ref_max_dim if req.ref_max_dim is not None else 1280
            capped_refs = [resize_reference_image_b64(r, eff_cap) for r in req.ref_images]

        eff_ad_prompt = normalize_picture_refs(req.prompt or "", family=engine.active_family)
        ad_cfg = {
            "enabled": True,
            "detector": req.detector or "face_yolov8n",
            "prompt": eff_ad_prompt,
            "negative_prompt": req.negative_prompt or "",
            "confidence": req.confidence,
            "mask_k_largest": req.mask_k_largest,
            "dilate_erode": req.dilate_erode,
            "mask_blur": req.mask_blur,
            "inpaint_padding": req.inpaint_padding,
            "inpaint_size": req.inpaint_size,
            "denoising_strength": req.denoising_strength,
            "steps": req.steps,
            "use_ref_images": req.use_ref_images,
            "ref_slot": req.ref_slot,
        }

        t0 = time.time()
        effective_seed = req.seed if (req.seed is not None and req.seed >= 0) else random.randint(1, 2147483647)
        out_bytes, detections = await run_adetailer_pipeline(
            img_bytes=img_bytes,
            ad_config=ad_cfg,
            base_prompt=req.prompt or "",
            base_negative_prompt=req.negative_prompt or "",
            capped_ref_images=capped_refs,
            loras=None,
            seed=effective_seed,
            sample_params=None,
        )
        elapsed = round(time.time() - t0, 2)

        with Image.open(io.BytesIO(out_bytes)) as pil_im:
            out_w, out_h = pil_im.size

        now_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        fname = f"adetailer_{now_str}_{out_w}x{out_h}.png"
        fpath = OUTPUTS_DIR / fname
        fpath.write_bytes(out_bytes)
        generate_image_derivatives(fname)

        return {
            "status": "completed",
            "width": out_w,
            "height": out_h,
            "detector": req.detector,
            "detections": detections,
            "elapsed_seconds": elapsed,
            "seed": effective_seed,
            "image_urls": [f"/outputs/{fname}"],
            "preview_urls": [f"/api/images/preview/{fname}"],
            "thumb_urls": [f"/api/images/thumbnail/{fname}"],
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"ADetailer failed: {e}")


# =========================================================================
# Image Delivery, Previews & High-Speed Thumbnails
# =========================================================================

@app.get("/api/images/thumbnail/{filename}")
async def get_image_thumbnail(filename: str):
    """Returns a ~15-25 KB WebP thumbnail for sub-millisecond gallery loading."""
    ensure_cache_dirs()
    safe_name = Path(filename).name
    stem = Path(safe_name).stem
    thumb_path = THUMBS_DIR / f"{stem}.webp"

    if not thumb_path.is_file():
        src_path = OUTPUTS_DIR / safe_name
        if not src_path.is_file():
            raise HTTPException(status_code=404, detail="Image not found")
        generate_image_derivatives(safe_name)

    if thumb_path.is_file():
        return FileResponse(
            thumb_path,
            media_type="image/webp",
            headers={"Cache-Control": "public, max-age=604800, immutable"},
        )
    return FileResponse(OUTPUTS_DIR / safe_name)


@app.get("/api/images/preview/{filename}")
async def get_image_preview(filename: str):
    """Returns a fast ~100 KB WebP preview for instant viewport rendering without mobile/LAN latency."""
    ensure_cache_dirs()
    safe_name = Path(filename).name
    stem = Path(safe_name).stem
    preview_path = PREVIEWS_DIR / f"{stem}.webp"

    if not preview_path.is_file():
        src_path = OUTPUTS_DIR / safe_name
        if not src_path.is_file():
            raise HTTPException(status_code=404, detail="Image not found")
        generate_image_derivatives(safe_name)

    if preview_path.is_file():
        return FileResponse(
            preview_path,
            media_type="image/webp",
            headers={"Cache-Control": "public, max-age=604800, immutable"},
        )
    return FileResponse(OUTPUTS_DIR / safe_name)


@app.get("/api/images/download/{filename}")
async def download_image(filename: str):
    """Downloads the 100% full-size, uncompressed original PNG with explicit attachment headers."""
    safe_name = Path(filename).name
    src_path = OUTPUTS_DIR / safe_name
    if not src_path.is_file():
        raise HTTPException(status_code=404, detail="Image not found")
    return FileResponse(
        src_path,
        media_type="image/png",
        filename=safe_name,
        headers={
            "Content-Disposition": f'attachment; filename="{safe_name}"',
            "Cache-Control": "public, max-age=86400",
        },
    )


# =========================================================================
# Utility & Image Inspector
# =========================================================================

@app.post("/api/utils/inspect-image")
async def inspect_image(file: UploadFile = File(...)):
    contents = await file.read()
    try:
        img = Image.open(io.BytesIO(contents))
        w, h = img.size
        has_alpha = img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info)

        # Compute nearest 32px aspect-ratio presets
        aspect = w / h
        presets = []
        for target_mp in [1.0, 1.5, 2.0]:
            target_pixels = target_mp * 1_000_000
            calc_w = int((target_pixels * aspect) ** 0.5)
            calc_h = int(calc_w / aspect)
            snap_w = snap_to_32(calc_w)
            snap_h = snap_to_32(calc_h)
            presets.append({
                "label": f"{target_mp} MP Target",
                "width": snap_w,
                "height": snap_h,
                "mp": round((snap_w * snap_h) / 1_000_000, 2),
            })

        return {
            "width": w,
            "height": h,
            "format": img.format,
            "mode": img.mode,
            "has_alpha": has_alpha,
            "recommended_sizes": presets,
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {e}")


# =========================================================================
# History & Presets Endpoints
# =========================================================================

@app.get("/api/history")
async def list_history(
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    favorites_only: bool = Query(False),
    mode: Optional[str] = Query(None),
):
    items = get_generations(limit=limit, offset=offset, favorites_only=favorites_only, mode=mode)
    for it in items:
        fns = it.get("image_filenames", [])
        it["image_urls"] = [f"/outputs/{fn}" for fn in fns]
        it["preview_urls"] = [f"/api/images/preview/{fn}" for fn in fns]
        it["thumb_urls"] = [f"/api/images/thumbnail/{fn}" for fn in fns]
    return {"history": items}


@app.post("/api/history/{gen_id}/favorite")
async def favorite_history_item(gen_id: str):
    new_fav = toggle_favorite(gen_id)
    return {"id": gen_id, "favorite": new_fav}


@app.delete("/api/history/{gen_id}")
async def delete_history_item(gen_id: str):
    delete_generation(gen_id)
    return {"id": gen_id, "deleted": True}


@app.get("/api/presets")
async def list_presets():
    return {"presets": get_presets()}


@app.post("/api/presets")
async def create_preset(req: PresetSaveRequest):
    save_preset(req.name, req.category, req.config)
    return {"success": True, "name": req.name}


@app.delete("/api/presets/{preset_id}")
async def remove_preset(preset_id: int):
    delete_preset(preset_id)
    return {"success": True, "id": preset_id}


@app.get("/api/outputs/zip")
async def download_batch_zip(files: str = Query(..., description="Comma-separated output filenames")):
    requested = [Path(f.strip()).name for f in files.split(",") if f.strip()]
    if not requested:
        raise HTTPException(status_code=400, detail="No valid filenames supplied")

    zip_buf = io.BytesIO()
    added = 0
    out_root = OUTPUTS_DIR.resolve()
    with zipfile.ZipFile(zip_buf, "w", compression=zipfile.ZIP_STORED) as zf:
        for fn in requested[:32]:
            src = (OUTPUTS_DIR / fn).resolve()
            if src.parent == out_root and src.is_file():
                zf.write(src, arcname=fn)
                added += 1
    if added == 0:
        raise HTTPException(status_code=404, detail="Requested batch files not found")
    zip_buf.seek(0)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    return StreamingResponse(
        zip_buf,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="h3_batch_{ts}.zip"'},
    )


@app.websocket("/ws")
async def websocket_telemetry(ws: WebSocket):
    """Real-time WebSocket stream for telemetry & active job status updates."""
    await ws.accept()
    try:
        while True:
            hw = engine.get_hardware_stats()
            active = [
                {
                    "id": jid,
                    "status": info.get("status"),
                    "progress": _job_post_progress.get(jid) or info.get("progress") or {},
                }
                for jid, info in _tracked_jobs.items()
                if info.get("status") in ("queued", "generating") or jid in _job_post_progress
            ]
            await ws.send_json({
                "type": "telemetry",
                "hardware": hw,
                "active_jobs": active,
                "server_time": time.time(),
            })
            await asyncio.sleep(1.5)
    except WebSocketDisconnect:
        pass
    except Exception:
        pass


# =========================================================================
# Static Mounts
# =========================================================================

app.mount("/outputs", StaticFiles(directory=str(OUTPUTS_DIR)), name="outputs")

if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
