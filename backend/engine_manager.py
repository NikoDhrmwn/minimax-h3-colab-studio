import asyncio
import collections
import json
import os
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Dict, Any, List, Optional
import httpx
import psutil

from .config import (
    SD_SERVER_EXE,
    SD_SERVER_HOST,
    SD_SERVER_PORT,
    SD_SERVER_URL,
    MODELS_DIR,
    BASE_DIR,
    MODEL_BUNDLES,
    USE_DRIVE,
    DRIVE_ROOT,
)

ACTIVE_ENGINE_STATE_FILE = MODELS_DIR / "recipes" / "active_engine_state.json"


class EngineManager:
    def __init__(self):
        self.process: Optional[subprocess.Popen] = None
        self.log_buffer: collections.deque = collections.deque(maxlen=600)
        self.lock = threading.Lock()
        self._log_thread: Optional[threading.Thread] = None
        self.started_at: Optional[float] = None
        self._cached_gpu_stats: Dict[str, Any] = {}
        self._last_gpu_query: float = 0.0
        self._cached_capabilities: Optional[Dict[str, Any]] = None
        self._last_known_state: str = "offline"
        # Default to MiniMax H3 INT8 when present (A100 / Colab H3 Studio), fallback to Qwen 2.1 if only Qwen exists locally
        default_id = self._pick_initial_bundle()
        default_bundle = MODEL_BUNDLES[default_id]
        self.active_bundle_id: str = default_bundle["id"]
        self.active_family: str = default_bundle["family"]
        self.active_model_label: str = default_bundle["short_label"]
        self.active_overrides: Dict[str, Any] = {}
        self._load_persisted_state()

    @staticmethod
    def _bundle_ready(bundle: Dict[str, Any]) -> bool:
        slots = [
            ("diffusion_model", "diffusion_models"),
            ("llm", "text_encoders"),
            ("llm_vision", "text_encoders"),
            ("embeddings_connectors", "text_encoders"),
            ("vae", "vae"),
        ]
        for key, folder in slots:
            fn = bundle.get(key)
            if not fn:
                continue
            p = MODELS_DIR / folder / fn
            if not (p.exists() and p.stat().st_size > 1024 * 1024):
                return False
        return True

    def _pick_initial_bundle(self) -> str:
        env_bundle = os.environ.get("DEFAULT_BUNDLE_ID", "").strip()
        if env_bundle in MODEL_BUNDLES and self._bundle_ready(MODEL_BUNDLES[env_bundle]):
            return env_bundle
        for bid, b in MODEL_BUNDLES.items():
            if self._bundle_ready(b):
                return bid
        return "p-h3-image-w4a8"

    def _load_persisted_state(self) -> None:
        try:
            if ACTIVE_ENGINE_STATE_FILE.exists():
                data = json.loads(ACTIVE_ENGINE_STATE_FILE.read_text(encoding="utf-8"))
                bid = data.get("active_bundle_id")
                if bid in MODEL_BUNDLES:
                    self.active_bundle_id = bid
                    self.active_family = MODEL_BUNDLES[bid]["family"]
                    self.active_model_label = data.get("active_model_label") or MODEL_BUNDLES[bid]["short_label"]
                    self.active_overrides = data.get("active_overrides") or {}
        except Exception:
            pass

    def _save_persisted_state(self) -> None:
        try:
            ACTIVE_ENGINE_STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
            ACTIVE_ENGINE_STATE_FILE.write_text(
                json.dumps({
                    "active_bundle_id": self.active_bundle_id,
                    "active_family": self.active_family,
                    "active_model_label": self.active_model_label,
                    "active_overrides": self.active_overrides,
                }, indent=2),
                encoding="utf-8",
            )
        except Exception:
            pass

    def set_active_bundle(
        self,
        bundle_id: str,
        family: Optional[str] = None,
        label: Optional[str] = None,
        overrides: Optional[Dict[str, Any]] = None,
    ) -> None:
        bundle = MODEL_BUNDLES.get(bundle_id, MODEL_BUNDLES["p-h3-image-w4a8"])
        self.active_bundle_id = bundle["id"]
        self.active_family = family or bundle["family"]
        self.active_model_label = label or bundle["short_label"]
        self.active_overrides = overrides or {}
        self._cached_capabilities = None
        self._save_persisted_state()

    def get_active_model_paths(self) -> Dict[str, Optional[Path]]:
        bundle = dict(MODEL_BUNDLES.get(self.active_bundle_id, MODEL_BUNDLES["p-h3-image-w4a8"]))
        if self.active_overrides:
            for k, v in self.active_overrides.items():
                if v is not None:
                    bundle[k] = v
        return {
            "diffusion_model": MODELS_DIR / "diffusion_models" / bundle["diffusion_model"],
            "llm": MODELS_DIR / "text_encoders" / bundle["llm"],
            "llm_vision": (MODELS_DIR / "text_encoders" / bundle["llm_vision"]) if bundle.get("llm_vision") else None,
            "embeddings_connectors": (MODELS_DIR / "text_encoders" / bundle["embeddings_connectors"]) if bundle.get("embeddings_connectors") else None,
            "vae": MODELS_DIR / "vae" / bundle["vae"],
            "lora_dir": MODELS_DIR / "loras",
        }

    @staticmethod
    def _extract_quant_tag(filename: str, fallback: str) -> str:
        m = re.search(
            r"(UD-[A-Z0-9_]+|Q\d+_[A-Z0-9_]+|W4A8|FP16|BF16|INT8)",
            filename,
            re.IGNORECASE,
        )
        return m.group(1).upper() if m else fallback

    def _sync_from_cmdline(self, cmdline: List[str]) -> None:
        if not cmdline:
            return
        joined = " ".join(cmdline).lower()
        diff_arg = ""
        for idx, tok in enumerate(cmdline):
            if tok == "--diffusion-model" and idx + 1 < len(cmdline):
                diff_arg = Path(cmdline[idx + 1]).name
                break
        if "p-h3-image" in joined or "p_h3_image" in joined or "p-image-oss" in joined:
            low = diff_arg.lower()
            if "bf16" in low:
                self.active_bundle_id = "p-h3-image-bf16"
            elif "int8" in low:
                self.active_bundle_id = "p-h3-image-int8"
            else:
                self.active_bundle_id = "p-h3-image-w4a8"
            self.active_family = "p_h3_image"
            qtag = self._extract_quant_tag(diff_arg, "W4A8")
            self.active_model_label = f"P-H3 · {qtag}"
        elif "qwen-image" in joined or "qwen_image" in joined:
            low = diff_arg.lower()
            if "int8" in low:
                self.active_bundle_id = "qwen-image-21-int8"
            elif "turbo" not in low and "q8_0" in low:
                self.active_bundle_id = "qwen-image-21-base-q8"
            elif "q8_0" in low:
                self.active_bundle_id = "qwen-image-21-turbo-q8"
            else:
                self.active_bundle_id = "qwen-image-21-turbo"
            self.active_family = "qwen"
            qtag = self._extract_quant_tag(diff_arg, "Q6_K")
            self.active_model_label = f"Qwen 2.1 · {qtag}"

    def _find_external_proc(self) -> Optional[psutil.Process]:
        try:
            for p in psutil.process_iter(["pid", "name", "create_time", "cmdline"]):
                pname = (p.info.get("name") or "").lower()
                if pname in ("sd-server.exe", "sd-server"):
                    self._sync_from_cmdline(p.info.get("cmdline") or [])
                    return p
        except Exception:
            pass
        return None

    def is_running(self) -> bool:
        if self.process is not None and self.process.poll() is None:
            return True
        ext = self._find_external_proc()
        if ext is not None and ext.is_running():
            if self.started_at is None:
                self.started_at = ext.info.get("create_time") or time.time()
            return True
        return False

    def _compute_memory_flags(self) -> List[str]:
        """Auto-tunes VRAM/RAM budgets & weight retention for Colab A100 (40GB+) vs 8GB local GPUs."""
        hw = self.get_hardware_stats()
        gpu = hw.get("gpu") or {}
        vram_gb = float(gpu.get("vram_total_mb", 8192)) / 1024.0
        ram_gb = float((hw.get("ram") or {}).get("total_gb", 28.0))

        # High VRAM (A100 40GB / A100 80GB / H100): keep active DiT & TE warm for rapid batches
        if vram_gb >= 32.0:
            max_ram_gib = max(24, int(ram_gb * 0.78))
            return [
                "--offload-to-cpu",
                "--auto-fit", "on",
                "--max-vram", "-2.0",
                "--max-ram", str(max_ram_gib),
                "--weight-residency-ttl", "-1",
                "--weight-staging-ttl", "-1",
                "--conditioning-cache-size", "12",
            ]
        # Mid VRAM (L4 24GB / 3090 / 4090)
        if vram_gb >= 16.0:
            max_ram_gib = max(14, int(ram_gb * 0.70))
            return [
                "--offload-to-cpu",
                "--auto-fit", "on",
                "--max-vram", "-1.2",
                "--max-ram", str(max_ram_gib),
                "--weight-residency-ttl", "180",
                "--weight-staging-ttl", "60",
                "--conditioning-cache-size", "8",
            ]
        # Low VRAM (RTX 3070 8GB / Colab T4 15GB)
        max_ram_gib = min(16, max(8, int(ram_gb * 0.58)))
        return [
            "--offload-to-cpu",
            "--auto-fit", "on",
            "--max-vram", "-0.5",
            "--max-ram", str(max_ram_gib),
            "--weight-residency-ttl", "8",
            "--weight-staging-ttl", "3",
            "--conditioning-cache-size", "3",
        ]

    def start_server(self, extra_args: Optional[List[str]] = None, bundle_id: Optional[str] = None) -> bool:
        with self.lock:
            if self.is_running():
                return True

            if not SD_SERVER_EXE.exists():
                self.log_buffer.append(f"[ERROR] Binary not found at {SD_SERVER_EXE}")
                return False

            target_bundle_id = bundle_id or self.active_bundle_id
            if target_bundle_id not in MODEL_BUNDLES:
                target_bundle_id = self._pick_initial_bundle()
            bundle = dict(MODEL_BUNDLES[target_bundle_id])
            if not bundle_id and self.active_overrides:
                for k, v in self.active_overrides.items():
                    if v is not None:
                        bundle[k] = v

            self.active_bundle_id = bundle["id"]
            self.active_family = bundle["family"]

            cmd = [
                str(SD_SERVER_EXE),
                "--listen-ip", SD_SERVER_HOST,
                "--listen-port", str(SD_SERVER_PORT),
                "--model-dir", str(MODELS_DIR),
                "--lora-model-dir", str(MODELS_DIR / "loras"),
                "--hires-upscalers-dir", str(MODELS_DIR / "upscalers"),
                *self._compute_memory_flags(),
                "--flash-attn", "auto",
                "--lora-apply-mode", "auto",
                "-v",
            ]
            if bundle.get("model_args"):
                cmd.extend(["--model-args", bundle["model_args"]])

            esrgan_model = MODELS_DIR / "upscalers" / "RealESRGAN_x4plus.pth"
            if esrgan_model.exists() and esrgan_model.stat().st_size > 1024 * 1024:
                cmd.extend(["--upscale-model", str(esrgan_model)])

            if extra_args:
                cmd.extend(extra_args)
            else:
                diff_model = MODELS_DIR / "diffusion_models" / bundle["diffusion_model"]
                llm_model = MODELS_DIR / "text_encoders" / bundle["llm"]
                llm_vision = (MODELS_DIR / "text_encoders" / bundle["llm_vision"]) if bundle.get("llm_vision") else None
                conn_model = (MODELS_DIR / "text_encoders" / bundle["embeddings_connectors"]) if bundle.get("embeddings_connectors") else None
                vae_model = MODELS_DIR / "vae" / bundle["vae"]

                auto_model_args = []
                if diff_model.exists() and diff_model.stat().st_size > 1024 * 1024:
                    auto_model_args.extend(["--diffusion-model", str(diff_model)])
                if llm_model.exists() and llm_model.stat().st_size > 1024 * 1024:
                    auto_model_args.extend(["--llm", str(llm_model)])
                if llm_vision and llm_vision.exists() and llm_vision.stat().st_size > 1024 * 1024:
                    auto_model_args.extend(["--llm_vision", str(llm_vision)])
                if conn_model and conn_model.exists() and conn_model.stat().st_size > 1024 * 1024:
                    auto_model_args.extend(["--embeddings-connectors", str(conn_model)])
                if vae_model.exists() and vae_model.stat().st_size > 1024 * 1024:
                    auto_model_args.extend(["--vae", str(vae_model)])
                if (
                    diff_model.exists()
                    and diff_model.stat().st_size > 1024 * 1024
                    and bundle.get("sigmas_preset")
                ):
                    auto_model_args.extend(["--sigmas", bundle["sigmas_preset"]])
                cmd.extend(auto_model_args)

            self.log_buffer.append(f"[LAUNCH] Starting sd-server: {' '.join(cmd)}")

            try:
                popen_kwargs: Dict[str, Any] = {
                    "stdout": subprocess.PIPE,
                    "stderr": subprocess.STDOUT,
                    "text": True,
                    "bufsize": 1,
                }
                if os.name == "nt":
                    popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
                self.process = subprocess.Popen(cmd, **popen_kwargs)
                self.started_at = time.time()

                def _reader():
                    for line in iter(self.process.stdout.readline, ""):
                        stripped = line.rstrip()
                        if stripped:
                            self.log_buffer.append(stripped)
                    if self.process and self.process.stdout:
                        self.process.stdout.close()

                self._log_thread = threading.Thread(target=_reader, daemon=True)
                self._log_thread.start()
                return True
            except Exception as e:
                self.log_buffer.append(f"[ERROR] Failed to start sd-server: {e}")
                return False

    def stop_server(self) -> bool:
        with self.lock:
            if self.process is not None and self.process.poll() is None:
                try:
                    self.log_buffer.append("[STOP] Terminating sd-server process...")
                    self.process.terminate()
                    try:
                        self.process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        self.process.kill()
                    self.process = None
                    self.started_at = None
                    self.log_buffer.append("[STOP] sd-server stopped.")
                    return True
                except Exception as e:
                    self.log_buffer.append(f"[ERROR] Failed stopping sd-server: {e}")
                    return False
            ext = self._find_external_proc()
            if ext is not None:
                try:
                    ext.terminate()
                    ext.wait(timeout=5)
                except Exception:
                    try:
                        ext.kill()
                    except Exception:
                        pass
                self.started_at = None
                self._last_known_state = "offline"
                self._cached_capabilities = None
            return True

    def restart_server(self, extra_args: Optional[List[str]] = None, bundle_id: Optional[str] = None) -> bool:
        self.stop_server()
        self._last_known_state = "offline"
        self._cached_capabilities = None
        time.sleep(1.0)
        return self.start_server(extra_args=extra_args, bundle_id=bundle_id)

    def get_logs(self) -> List[str]:
        return list(self.log_buffer)

    def get_hardware_stats(self) -> Dict[str, Any]:
        now = time.time()
        if now - self._last_gpu_query > 1.5 or not self._cached_gpu_stats:
            self._last_gpu_query = now
            gpu_info = {
                "name": "NVIDIA GPU",
                "vram_used_mb": 0,
                "vram_total_mb": 8192,
                "vram_percent": 0.0,
                "gpu_util_percent": 0,
                "temperature_c": 0,
                "power_w": 0.0,
            }
            try:
                out = subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw",
                        "--format=csv,noheader,nounits",
                    ],
                    text=True,
                    timeout=2,
                ).strip()
                if out:
                    first_line = out.splitlines()[0]
                    parts = [p.strip() for p in first_line.split(",")]
                    if len(parts) >= 6:
                        gpu_info["name"] = parts[0]
                        used = float(parts[1])
                        total = float(parts[2])
                        gpu_info["vram_used_mb"] = int(used)
                        gpu_info["vram_total_mb"] = int(total)
                        gpu_info["vram_percent"] = round((used / total) * 100, 1) if total > 0 else 0
                        gpu_info["gpu_util_percent"] = int(float(parts[3])) if parts[3] not in ("N/A", "[N/A]") else 0
                        gpu_info["temperature_c"] = int(float(parts[4])) if parts[4] not in ("N/A", "[N/A]") else 0
                        gpu_info["power_w"] = float(parts[5]) if parts[5] not in ("N/A", "[N/A]") else 0.0
            except Exception:
                pass
            self._cached_gpu_stats = gpu_info

        vm = psutil.virtual_memory()
        disk = psutil.disk_usage(str(BASE_DIR))
        vram_gb = float(self._cached_gpu_stats.get("vram_total_mb", 8192)) / 1024.0
        tier = "high_vram" if vram_gb >= 32.0 else ("mid_vram" if vram_gb >= 16.0 else "low_vram")

        return {
            "gpu": self._cached_gpu_stats,
            "tier": tier,
            "max_dim": 4096 if vram_gb >= 20.0 else 2752,
            "ram": {
                "used_gb": round((vm.total - vm.available) / (1024**3), 2),
                "total_gb": round(vm.total / (1024**3), 2),
                "percent": vm.percent,
            },
            "disk": {
                "free_gb": round(disk.free / (1024**3), 2),
                "total_gb": round(disk.total / (1024**3), 2),
                "percent": disk.percent,
            },
            "drive": {
                "enabled": USE_DRIVE,
                "mounted": bool(USE_DRIVE and DRIVE_ROOT.parent.exists()),
                "path": str(DRIVE_ROOT),
            },
            "engine_running": self.is_running(),
            "uptime_seconds": round(now - self.started_at, 1) if self.started_at else 0,
        }

    async def get_engine_status(self) -> Dict[str, Any]:
        """Polls the sd-server's native /sdcpp/v1/models/status with fast caching."""
        default_steps = MODEL_BUNDLES.get(self.active_bundle_id, {}).get(
            "default_steps", 8
        )
        if not self.is_running():
            self._last_known_state = "offline"
            self._cached_capabilities = None
            return {
                "state": "offline",
                "active_model": self.active_model_label,
                "active_bundle_id": self.active_bundle_id,
                "active_family": self.active_family,
                "default_steps": default_steps,
                "recipe": None,
                "models": {},
                "error": "Engine process is not running",
                "capabilities": None,
            }

        async with httpx.AsyncClient(timeout=1.2) as client:
            try:
                status_res = await client.get(f"{SD_SERVER_URL}/sdcpp/v1/models/status")
                status_data = status_res.json() if status_res.status_code == 200 else {}
            except Exception as e:
                fallback_state = "ready" if self._last_known_state == "ready" else "starting"
                return {
                    "state": fallback_state,
                    "active_model": self.active_model_label,
                    "active_bundle_id": self.active_bundle_id,
                    "active_family": self.active_family,
                    "default_steps": default_steps,
                    "recipe": self.active_bundle_id,
                    "models": {},
                    "error": None if fallback_state == "ready" else str(e),
                    "capabilities": self._cached_capabilities,
                }

            if self._cached_capabilities is None:
                try:
                    caps_res = await client.get(f"{SD_SERVER_URL}/sdcpp/v1/capabilities")
                    if caps_res.status_code == 200:
                        self._cached_capabilities = caps_res.json()
                except Exception:
                    pass

            raw_state = status_data.get("state") or ("ready" if self.is_running() else "offline")
            if raw_state in ("ready", "loaded", "generating", "configured"):
                self._last_known_state = "ready"
            else:
                self._last_known_state = raw_state

            return {
                "state": self._last_known_state,
                "active_model": self.active_model_label,
                "active_bundle_id": self.active_bundle_id,
                "active_family": self.active_family,
                "default_steps": default_steps,
                "recipe": status_data.get("recipe", self.active_bundle_id),
                "models": status_data.get("models", {}),
                "error": status_data.get("error"),
                "load_elapsed_seconds": status_data.get("load_elapsed_seconds"),
                "capabilities": self._cached_capabilities,
            }


engine = EngineManager()
