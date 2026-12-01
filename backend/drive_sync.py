import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional

from .config import DRIVE_ROOT, MODELS_DIR, OUTPUTS_DIR, USE_DRIVE

_SYNC_POOL = ThreadPoolExecutor(max_workers=2, thread_name_prefix="drive_sync")


def is_drive_ready() -> bool:
    return bool(USE_DRIVE and DRIVE_ROOT.parent.exists())


def setup_drive_links() -> Dict[str, Any]:
    """
    When USE_DRIVE=True and Google Drive is mounted, ensures Drive folders exist
    and links custom LoRAs / upscale models from Drive into local MODELS_DIR
    without touching local files if Drive is absent or disabled.
    """
    if not is_drive_ready():
        return {"enabled": False, "mounted": False, "drive_root": str(DRIVE_ROOT), "linked_loras": 0, "linked_upscalers": 0}

    linked_loras = 0
    linked_upscalers = 0
    try:
        for sub in ("outputs", "loras", "upscale_models", "cache"):
            (DRIVE_ROOT / sub).mkdir(parents=True, exist_ok=True)

        mappings = [
            (DRIVE_ROOT / "loras", MODELS_DIR / "loras", (".safetensors", ".gguf")),
            (DRIVE_ROOT / "upscale_models", MODELS_DIR / "upscalers", (".pth", ".safetensors")),
        ]
        for idx, (src_dir, dst_dir, exts) in enumerate(mappings):
            dst_dir.mkdir(parents=True, exist_ok=True)
            if not src_dir.exists():
                continue
            for item in src_dir.iterdir():
                if not item.is_file() or item.suffix.lower() not in exts:
                    continue
                target = dst_dir / item.name
                if target.exists() or target.is_symlink():
                    continue
                try:
                    os.symlink(item, target)
                except OSError:
                    shutil.copy2(item, target)
                if idx == 0:
                    linked_loras += 1
                else:
                    linked_upscalers += 1
    except Exception as e:
        print(f"[DriveSync] Setup warning: {e}")

    return {
        "enabled": True,
        "mounted": True,
        "drive_root": str(DRIVE_ROOT),
        "linked_loras": linked_loras,
        "linked_upscalers": linked_upscalers,
    }


def _copy_output_worker(filenames: List[str], metadata: Dict[str, Any]) -> None:
    if not is_drive_ready():
        return
    try:
        out_dir = DRIVE_ROOT / "outputs"
        out_dir.mkdir(parents=True, exist_ok=True)
        for fn in filenames:
            src = OUTPUTS_DIR / fn
            if src.is_file():
                shutil.copy2(src, out_dir / fn)
        if filenames:
            stem = Path(filenames[0]).stem
            sidecar = out_dir / f"{stem}.json"
            clean_meta = dict(metadata or {})
            sidecar.write_text(json.dumps(clean_meta, indent=2, ensure_ascii=False), encoding="utf-8")
    except Exception as e:
        print(f"[DriveSync] Async copy failed: {e}")


def schedule_output_sync(filenames: List[str], metadata: Optional[Dict[str, Any]] = None) -> None:
    """Non-blocking background sync of generated PNGs + metadata JSON to Google Drive."""
    if not filenames or not is_drive_ready():
        return
    _SYNC_POOL.submit(_copy_output_worker, list(filenames), dict(metadata or {}))
