"""
MiniMax-H3-Image & Qwen-Image 2.1 Colab Studio Launcher
=======================================================
Single-cell Google Colab (A100 40GB / L4 / T4) launcher for our custom
Carbon/Zinc/Amber/Emerald Studio UI + patched stable-diffusion.cpp `sd-server`.

Usage in a Colab cell:
    !git clone https://github.com/NikoDhrmwn/minimax-h3-colab-studio.git /content/studio
    %cd /content/studio
    !python colab_launcher.py
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

# ==============================================================================
# USER CONFIGURATION (Edit or override via environment variables)
# ==============================================================================
USE_DRIVE: bool = os.getenv("USE_DRIVE", "0").strip().lower() in ("1", "true", "yes")
DRIVE_ROOT: str = os.getenv("DRIVE_ROOT", "/content/drive/MyDrive/MiniMax_H3_Studio")

# Active Model Family: "P_H3_IMAGE" (MiniMax H3 Video Distilled) or "QWEN_21"
MODEL_FAMILY: str = os.getenv("MODEL_FAMILY", "P_H3_IMAGE").strip().upper()

# Qwen-Image 2.1 Options:
#   QWEN_VARIANT: "BASE_Q8_0" (Non-Turbo 20-step), "TURBO_Q8_0", "TURBO_Q6_K", "TURBO_Q5_K_M"
#   QWEN_TE_VARIANT: "Q8_0" (8.11 GiB), "Q6_K" (6.26 GiB), "Q4_K_M" (5.03 GiB)
QWEN_VARIANT: str = os.getenv("QWEN_VARIANT", "BASE_Q8_0").strip().upper()
QWEN_TE_VARIANT: str = os.getenv("QWEN_TE_VARIANT", "Q8_0").strip().upper()

# PrunaAI P-H3-Image Options (PrunaAI/P-Image-OSS-Comfy):
#   PH3_VARIANT: "W4A8" (12.44 GiB, Default), "INT8_CONVROT" (19.76 GiB), "BF16" (37.69 GiB)
#   PH3_TE_VARIANT: "INT8_CONVROT" (4.77 GiB, Default), "W4A8" (3.33 GiB), "BF16" (8.51 GiB)
#   PH3_VAE_VARIANT: "INT8_CONVROT" (2.93 GiB, Default), "BF16" (5.18 GiB)
PH3_VARIANT: str = os.getenv("PH3_VARIANT", "W4A8").strip().upper()
PH3_TE_VARIANT: str = os.getenv("PH3_TE_VARIANT", "INT8_CONVROT").strip().upper()
PH3_VAE_VARIANT: str = os.getenv("PH3_VAE_VARIANT", "INT8_CONVROT").strip().upper()

INCLUDE_QWEN_21: bool = os.getenv("INCLUDE_QWEN_21", "0").strip().lower() in ("1", "true", "yes")
DOWNLOAD_ADETAILER_UPSCALER: bool = os.getenv("DOWNLOAD_EXTRAS", "1").strip().lower() in ("1", "true", "yes")

# Tunnel Provider: "cloudflared" (zero-config) or "ngrok"
TUNNEL_PROVIDER: str = os.getenv("TUNNEL_PROVIDER", "cloudflared").strip().lower()
NGROK_AUTHTOKEN: str = os.getenv("NGROK_AUTHTOKEN", "").strip()
PORT: int = int(os.getenv("PORT", "8000"))

SDCPP_REPO: str = "https://github.com/leejet/stable-diffusion.cpp.git"
SDCPP_COMMIT: str = "3d0df00"

REPO_ROOT = Path(__file__).resolve().parent
MODELS_DIR = REPO_ROOT / "models"
BIN_DIR = REPO_ROOT / "bin"
PATCH_PATH = REPO_ROOT / "engine" / "sdcpp_3d0df00_studio.patch"
# ==============================================================================

PH3_VARIANT_MAP = {
    "W4A8": (
        "p-h3-image-w4a8",
        "PrunaAI/P-Image-OSS-Comfy",
        "diffusion_models/p-h3-image_w4a8.safetensors",
        "diffusion_models/p-h3-image_w4a8.safetensors",
    ),
    "INT8_CONVROT": (
        "p-h3-image-int8",
        "PrunaAI/P-Image-OSS-Comfy",
        "diffusion_models/p-h3-image_int8_convrot.safetensors",
        "diffusion_models/p-h3-image_int8_convrot.safetensors",
    ),
    "BF16": (
        "p-h3-image-bf16",
        "PrunaAI/P-Image-OSS-Comfy",
        "diffusion_models/p-h3-image_bf16.safetensors",
        "diffusion_models/p-h3-image_bf16.safetensors",
    ),
}

PH3_TE_MAP = {
    "INT8_CONVROT": (
        "PrunaAI/P-Image-OSS-Comfy",
        "text_encoders/p-h3-image_text_encoder_int8_convrot.safetensors",
        "text_encoders/p-h3-image_text_encoder_int8_convrot.safetensors",
    ),
    "W4A8": (
        "PrunaAI/P-Image-OSS-Comfy",
        "text_encoders/p-h3-image_text_encoder_w4a8.safetensors",
        "text_encoders/p-h3-image_text_encoder_w4a8.safetensors",
    ),
    "BF16": (
        "PrunaAI/P-Image-OSS-Comfy",
        "text_encoders/p-h3-image_text_encoder_bf16.safetensors",
        "text_encoders/p-h3-image_text_encoder_bf16.safetensors",
    ),
}

PH3_VAE_MAP = {
    "INT8_CONVROT": (
        "PrunaAI/P-Image-OSS-Comfy",
        "vae/p-h3-image_vae_int8_convrot.safetensors",
        "vae/p-h3-image_vae_int8_convrot.safetensors",
    ),
    "BF16": (
        "PrunaAI/P-Image-OSS-Comfy",
        "vae/p-h3-image_vae_bf16.safetensors",
        "vae/p-h3-image_vae_bf16.safetensors",
    ),
}

QWEN_VARIANT_MAP = {
    "BASE_Q8_0": (
        "qwen-image-21-base-q8",
        "unsloth/Qwen-Image-2.1-GGUF",
        "qwen-image-2.1-Q8_0.gguf",
        "diffusion_models/qwen-image-2.1-Q8_0.gguf",
    ),
    "TURBO_Q8_0": (
        "qwen-image-21-turbo-q8",
        "unsloth/Qwen-Image-2.1-Turbo-GGUF",
        "qwen-image-2.1-turbo-Q8_0.gguf",
        "diffusion_models/qwen-image-2.1-turbo-Q8_0.gguf",
    ),
    "TURBO_Q6_K": (
        "qwen-image-21-turbo",
        "unsloth/Qwen-Image-2.1-Turbo-GGUF",
        "qwen-image-2.1-turbo-Q6_K.gguf",
        "diffusion_models/qwen-image-2.1-turbo-Q6_K.gguf",
    ),
    "TURBO_Q5_K_M": (
        "qwen-image-21-turbo",
        "unsloth/Qwen-Image-2.1-Turbo-GGUF",
        "qwen-image-2.1-turbo-Q5_K_M.gguf",
        "diffusion_models/qwen-image-2.1-turbo-Q5_K_M.gguf",
    ),
}

QWEN_TE_MAP = {
    "Q8_0": (
        "unsloth/Qwen3-VL-8B-Instruct-GGUF",
        "Qwen3-VL-8B-Instruct-Q8_0.gguf",
        "text_encoders/Qwen3-VL-8B-Instruct-Q8_0.gguf",
    ),
    "Q6_K": (
        "unsloth/Qwen3-VL-8B-Instruct-GGUF",
        "Qwen3-VL-8B-Instruct-Q6_K.gguf",
        "text_encoders/Qwen3-VL-8B-Instruct-Q6_K.gguf",
    ),
    "Q4_K_M": (
        "Qwen/Qwen3-VL-8B-Instruct-GGUF",
        "Qwen3VL-8B-Instruct-Q4_K_M.gguf",
        "text_encoders/Qwen3VL-8B-Instruct-Q4_K_M.gguf",
    ),
}


def run(cmd: list[str] | str, check: bool = True, cwd: Path | None = None, env: dict | None = None) -> int:
    shell = isinstance(cmd, str)
    print(f"[run] {cmd if shell else ' '.join(cmd)}")
    proc = subprocess.run(cmd, shell=shell, cwd=str(cwd or REPO_ROOT), env=env)
    if check and proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {cmd}")
    return proc.returncode


def detect_cuda_arch() -> str:
    """Detect NVIDIA GPU compute capability for targeted nvcc compilation."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,compute_cap,memory.total", "--format=csv,noheader"],
            text=True,
        ).strip()
        print(f"[gpu] Detected: {out}")
        first_line = out.splitlines()[0]
        parts = [p.strip() for p in first_line.split(",")]
        if len(parts) >= 2:
            cap = parts[1].replace(".", "")
            if cap.isdigit():
                return cap
    except Exception as exc:
        print(f"[gpu] nvidia-smi detection fallback ({exc}); defaulting CUDA arch to 80 (A100)")
    return "80"


def setup_drive_if_enabled() -> None:
    if not USE_DRIVE:
        return
    drive_mount = Path("/content/drive")
    if not (drive_mount / "MyDrive").exists():
        try:
            from google.colab import drive  # type: ignore

            print("[drive] Mounting Google Drive...")
            drive.mount(str(drive_mount))
        except Exception as exc:
            print(f"[drive] Could not mount Google Drive ({exc}). Continuing without Drive sync.")
            return

    os.environ["USE_DRIVE"] = "1"
    os.environ["DRIVE_ROOT"] = DRIVE_ROOT
    drive_path = Path(DRIVE_ROOT)
    (drive_path / "models").mkdir(parents=True, exist_ok=True)
    (drive_path / "outputs").mkdir(parents=True, exist_ok=True)
    (drive_path / "bin").mkdir(parents=True, exist_ok=True)
    print(f"[drive] Enabled at {DRIVE_ROOT}")


def install_python_deps() -> None:
    print("[deps] Installing Python dependencies...")
    uv_bin = shutil.which("uv")
    if uv_bin:
        run([uv_bin, "pip", "install", "--system", "-q", "-r", str(REPO_ROOT / "requirements.txt")])
    else:
        run([sys.executable, "-m", "pip", "install", "-q", "-r", str(REPO_ROOT / "requirements.txt")])


def build_or_restore_sd_server() -> Path:
    BIN_DIR.mkdir(parents=True, exist_ok=True)
    target_bin = BIN_DIR / ("sd-server.exe" if os.name == "nt" else "sd-server")
    cuda_arch = detect_cuda_arch()
    drive_bin = Path(DRIVE_ROOT) / "bin" / f"sd-server-sm{cuda_arch}"

    if target_bin.exists():
        print(f"[engine] Found existing binary: {target_bin}")
        return target_bin

    if USE_DRIVE and drive_bin.exists():
        print(f"[engine] Restoring cached sd-server (sm_{cuda_arch}) from Drive: {drive_bin}")
        shutil.copy2(drive_bin, target_bin)
        os.chmod(target_bin, 0o755)
        return target_bin

    src_dir = Path("/tmp/sdcpp_src")
    build_dir = Path("/tmp/sdcpp_build")

    if src_dir.exists():
        shutil.rmtree(src_dir, ignore_errors=True)
    if build_dir.exists():
        shutil.rmtree(build_dir, ignore_errors=True)

    print(f"[engine] Cloning stable-diffusion.cpp @ {SDCPP_COMMIT}...")
    run(["git", "clone", "--recursive", SDCPP_REPO, str(src_dir)])
    run(["git", "checkout", SDCPP_COMMIT], cwd=src_dir)
    run(["git", "submodule", "update", "--init", "--recursive"], cwd=src_dir)

    if PATCH_PATH.exists():
        print(f"[engine] Applying studio patch {PATCH_PATH.name}...")
        run(["git", "apply", "--whitespace=nowarn", str(PATCH_PATH)], cwd=src_dir)
    else:
        print(f"[engine] Warning: patch not found at {PATCH_PATH}, building unpatched.")

    print(f"[engine] Compiling sd-server with CUDA arch {cuda_arch} (takes ~3-5 min)...")
    run(
        [
            "cmake",
            "-B",
            str(build_dir),
            "-S",
            str(src_dir),
            "-G",
            "Ninja" if shutil.which("ninja") else "Unix Makefiles",
            "-DCMAKE_BUILD_TYPE=Release",
            "-DSD_CUDA=ON",
            f"-DCMAKE_CUDA_ARCHITECTURES={cuda_arch}",
            "-DSD_BUILD_SERVER=ON",
            "-DSD_BUILD_EXAMPLES=ON",
        ]
    )
    jobs = str(max(2, (os.cpu_count() or 4)))
    run(["cmake", "--build", str(build_dir), "--target", "sd-server", "-j", jobs])

    built_candidates = [
        build_dir / "bin" / "sd-server",
        build_dir / "sd-server",
    ]
    built_bin = next((p for p in built_candidates if p.exists()), None)
    if not built_bin:
        raise FileNotFoundError(f"sd-server binary not found after CMake build in {build_dir}")

    shutil.copy2(built_bin, target_bin)
    os.chmod(target_bin, 0o755)

    if USE_DRIVE and Path(DRIVE_ROOT).exists():
        drive_bin.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(target_bin, drive_bin)
        print(f"[engine] Cached sd-server to Drive: {drive_bin}")

    return target_bin


def hf_download(repo_id: str, repo_path: str, local_rel: str) -> Path:
    dest = MODELS_DIR / local_rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1024:
        print(f"[models] Cached: {local_rel}")
        return dest

    if USE_DRIVE:
        drive_file = Path(DRIVE_ROOT) / "models" / local_rel
        if drive_file.exists() and drive_file.stat().st_size > 1024:
            print(f"[models] Linking from Drive: {local_rel}")
            if not dest.exists():
                dest.symlink_to(drive_file)
            return dest

    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    from huggingface_hub import hf_hub_download

    print(f"[models] Downloading {repo_id}/{repo_path} -> {local_rel} ...")
    downloaded = Path(
        hf_hub_download(
            repo_id=repo_id,
            filename=repo_path,
            local_dir=str(MODELS_DIR / "_hf_cache"),
        )
    )
    if downloaded.resolve() != dest.resolve():
        shutil.move(str(downloaded), str(dest))
    return dest


def download_qwen21_models() -> str:
    q_bundle_id, q_repo, q_path, q_local = QWEN_VARIANT_MAP.get(QWEN_VARIANT, QWEN_VARIANT_MAP["BASE_Q8_0"])
    te_repo, te_path, te_local = QWEN_TE_MAP.get(QWEN_TE_VARIANT, QWEN_TE_MAP["Q8_0"])

    hf_download(q_repo, q_path, q_local)
    hf_download(te_repo, te_path, te_local)
    hf_download(
        "Qwen/Qwen3-VL-8B-Instruct-GGUF",
        "mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf",
        "text_encoders/mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf",
    )
    hf_download(
        "abenzerps/Qwen-Image-2.1-Turbo-Quantized",
        "vae/qwen_image_2.1_vae_bf16.safetensors",
        "vae/qwen_image_2.1_vae_bf16.safetensors",
    )
    return q_bundle_id


def download_selected_models() -> str:
    if MODEL_FAMILY == "QWEN_21":
        bundle_id = download_qwen21_models()
    else:
        variant = PH3_VARIANT_MAP.get(PH3_VARIANT, PH3_VARIANT_MAP["W4A8"])
        bundle_id, dit_repo, dit_path, dit_local = variant
        te_repo, te_path, te_local = PH3_TE_MAP.get(PH3_TE_VARIANT, PH3_TE_MAP["INT8_CONVROT"])
        vae_repo, vae_path, vae_local = PH3_VAE_MAP.get(PH3_VAE_VARIANT, PH3_VAE_MAP["INT8_CONVROT"])

        hf_download(dit_repo, dit_path, dit_local)
        hf_download(te_repo, te_path, te_local)
        hf_download(vae_repo, vae_path, vae_local)

        if INCLUDE_QWEN_21:
            download_qwen21_models()

    if DOWNLOAD_ADETAILER_UPSCALER:
        hf_download(
            "uwg/upscaler",
            "ESRGAN/RealESRGAN_x4plus.pth",
            "upscale_models/RealESRGAN_x4plus.pth",
        )
        hf_download(
            "Bingsu/adetailer",
            "face_yolov8n.pt",
            "adetailer/face_yolov8n.pt",
        )
        hf_download(
            "Bingsu/adetailer",
            "hand_yolov8n.pt",
            "adetailer/hand_yolov8n.pt",
        )

    return bundle_id


def ensure_cloudflared() -> Path:
    cf = Path("/usr/local/bin/cloudflared")
    if cf.exists():
        return cf
    cf_local = BIN_DIR / "cloudflared"
    if cf_local.exists():
        return cf_local
    url = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
    print(f"[tunnel] Downloading cloudflared from {url}...")
    urllib.request.urlretrieve(url, str(cf_local))
    os.chmod(cf_local, 0o755)
    return cf_local


def display_public_url(public_url: str) -> None:
    print("\n" + "=" * 72)
    print(f"  MINIMAX H3 STUDIO READY: {public_url}")
    print("=" * 72 + "\n")
    try:
        import qrcode

        qr = qrcode.QRCode(border=1)
        qr.add_data(public_url)
        qr.make(fit=True)
        qr.print_ascii(invert=True)
    except Exception:
        pass

    try:
        from IPython.display import HTML, display  # type: ignore

        display(
            HTML(
                f'<div style="padding:14px;border-radius:10px;background:#0f1014;border:1px solid #f59e0b;color:#e4e4e7;font-family:monospace;">'
                f'<div style="color:#f59e0b;font-weight:bold;margin-bottom:6px;">MiniMax-H3-Image Studio Live</div>'
                f'<a href="{public_url}" target="_blank" style="color:#10b981;font-size:15px;font-weight:bold;">{public_url}</a>'
                f"</div>"
            )
        )
    except Exception:
        pass


def start_tunnel_and_wait(server_proc: subprocess.Popen) -> None:
    if TUNNEL_PROVIDER == "ngrok" and NGROK_AUTHTOKEN:
        from pyngrok import ngrok  # type: ignore

        ngrok.set_auth_token(NGROK_AUTHTOKEN)
        tunnel = ngrok.connect(PORT, "http")
        display_public_url(tunnel.public_url)
        server_proc.wait()
        return

    cf_bin = ensure_cloudflared()
    cf_proc = subprocess.Popen(
        [str(cf_bin), "tunnel", "--url", f"http://127.0.0.1:{PORT}", "--no-autoupdate"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    url_shown = False
    assert cf_proc.stdout is not None
    try:
        for line in cf_proc.stdout:
            m = re.search(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com", line)
            if m and not url_shown:
                url_shown = True
                display_public_url(m.group(0))
            if server_proc.poll() is not None:
                break
    except KeyboardInterrupt:
        print("\n[launcher] Shutting down studio...")
    finally:
        cf_proc.terminate()
        server_proc.terminate()


def main() -> None:
    print("[launcher] Initializing MiniMax-H3-Image Studio...")
    setup_drive_if_enabled()
    install_python_deps()
    build_or_restore_sd_server()
    default_bundle = download_selected_models()

    env = os.environ.copy()
    env["DEFAULT_BUNDLE_ID"] = os.getenv("DEFAULT_BUNDLE_ID", default_bundle)
    env["HF_HUB_ENABLE_HF_TRANSFER"] = "1"

    print(f"[server] Starting FastAPI Studio on 0.0.0.0:{PORT} (default bundle: {env['DEFAULT_BUNDLE_ID']})...")
    server_proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", str(PORT)],
        cwd=str(REPO_ROOT),
        env=env,
    )

    # Wait briefly for FastAPI bind before opening tunnel
    time.sleep(3)
    start_tunnel_and_wait(server_proc)


if __name__ == "__main__":
    main()
