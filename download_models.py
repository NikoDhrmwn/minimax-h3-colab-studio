"""
Resilient, Resume-Capable Downloader for Qwen-Image-2.1-Turbo Quantized Bundle
Downloads all required model weights directly into ./models/
"""
import subprocess
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"

# 4 files required for full RTX 3070 8GB GPU acceleration
DOWNLOAD_QUEUE = [
    {
        "url": "https://huggingface.co/abenzerps/Qwen-Image-2.1-Turbo-Quantized/resolve/main/vae/qwen_image_2.1_vae_bf16.safetensors",
        "dest": MODELS_DIR / "vae" / "qwen_image_2.1_vae_bf16.safetensors",
        "desc": "Qwen 2.1 64-Channel RGBA VAE (BF16, 0.68 GB)",
        "expected_bytes": 675000000,
    },
    {
        "url": "https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct-GGUF/resolve/main/mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf",
        "dest": MODELS_DIR / "text_encoders" / "mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf",
        "desc": "Qwen3-VL-8B Vision Projector (Q8_0 GGUF, 0.75 GB)",
        "expected_bytes": 750000000,
    },
    {
        "url": "https://huggingface.co/abenzerps/Qwen-Image-2.1-Turbo-Quantized/resolve/main/qwen-image-2.1-turbo-Q5_K_M.gguf",
        "dest": MODELS_DIR / "diffusion_models" / "qwen-image-2.1-turbo-Q5_K_M.gguf",
        "desc": "Qwen-Image-2.1-Turbo Diffusion Model (Q5_K_M GGUF, 4.94 GB)",
        "expected_bytes": 4930000000,
    },
    {
        "url": "https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct-GGUF/resolve/main/Qwen3VL-8B-Instruct-Q4_K_M.gguf",
        "dest": MODELS_DIR / "text_encoders" / "Qwen3VL-8B-Instruct-Q4_K_M.gguf",
        "desc": "Qwen3-VL-8B Text Encoder (Q4_K_M GGUF, 5.03 GB)",
        "expected_bytes": 5030000000,
    },
]


def download_file(item: dict) -> bool:
    dest: Path = item["dest"]
    dest.parent.mkdir(parents=True, exist_ok=True)

    if dest.exists() and dest.stat().st_size >= item.get("expected_bytes", 1000000):
        print(f"[EXISTS] {item['desc']} already downloaded ({dest.stat().st_size / 1e9:.2f} GB). Skipping.")
        return True

    print(f"\n========================================================")
    print(f"[START] Downloading {item['desc']}...")
    print(f"Target: {dest}")
    print(f"========================================================")

    # curl with resume support (-C -), follow redirect (-L), and retry
    cmd = [
        "curl.exe",
        "-L",
        "-C", "-",
        "--retry", "5",
        "--retry-delay", "3",
        "-o", str(dest),
        item["url"]
    ]

    ret = subprocess.run(cmd)
    if ret.returncode == 0:
        print(f"[SUCCESS] {item['desc']} downloaded successfully!")
        return True
    else:
        print(f"[ERROR] Failed downloading {item['desc']} (code {ret.returncode})")
        return False


def main():
    print("=== Qwen-Image-2.1-Turbo Model Suite Downloader ===")
    all_success = True
    for item in DOWNLOAD_QUEUE:
        success = download_file(item)
        if not success:
            all_success = False

    if all_success:
        print("\nAll models have been downloaded successfully and are ready for inference!")
    else:
        print("\nSome models failed to download. Please run this script again to resume.")


if __name__ == "__main__":
    main()
