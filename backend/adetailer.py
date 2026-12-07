import asyncio
import base64
import io
import json
import math
import pickle
import re
import struct
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .config import MODELS_DIR, OFFICIAL_TURBO_SIGMAS, OFFICIAL_MINIMAX_H3_SIGMAS, SD_SERVER_URL
from .engine_manager import engine

ADETAILER_DIR = MODELS_DIR / "adetailer"

# Detector definitions mapped to Bingsu/adetailer models
ADETAILER_MODELS: Dict[str, Dict[str, str]] = {
    "face_yolov8n": {
        "label": "Face (YOLOv8n)",
        "pt_file": "face_yolov8n.pt",
        "st_file": "face_yolov8n.safetensors",
        "gguf_file": "face_yolov8n.gguf",
        "repo_id": "Bingsu/adetailer",
        "default_prompt_suffix": "highly detailed face, symmetric sharp eyes, focused natural gaze, realistic pupils and iris reflections, crisp catchlights, smooth skin texture, high resolution facial features",
        "default_negative_suffix": "cross-eyed, asymmetrical gaze, unfocused pupils, deformed iris, blurry eyes, double pupils, distorted face, bad anatomy",
    },
    "hand_yolov8n": {
        "label": "Hands (YOLOv8n)",
        "pt_file": "hand_yolov8n.pt",
        "st_file": "hand_yolov8n.safetensors",
        "gguf_file": "hand_yolov8n.gguf",
        "repo_id": "Bingsu/adetailer",
        "default_prompt_suffix": "anatomically correct hands, 5 fingers, detailed fingers and nails, natural hand pose",
        "default_negative_suffix": "extra fingers, missing fingers, deformed fingers, fused fingers, mutated hands",
    },
    "person_yolov8n": {
        "label": "Person (YOLOv8n)",
        "pt_file": "person_yolov8n-seg.pt",
        "st_file": "person_yolov8n-seg.safetensors",
        "gguf_file": "person_yolov8n-seg.gguf",
        "repo_id": "Bingsu/adetailer",
        "default_prompt_suffix": "high detail subject, sharp focus, refined proportions, crisp anatomy",
        "default_negative_suffix": "deformed body, bad anatomy, blurry features",
    },
}

# In-memory cache of loaded Safetensors YOLOv8 weights
_LOADED_DETECTORS: Dict[str, Dict[str, np.ndarray]] = {}


def _snap_32(val: int) -> int:
    return max(256, int(round(val / 32.0) * 32))


# =========================================================================
# Zero-PyTorch PT -> Fused Safetensors Loader & Converter
# =========================================================================

class _DummyTorchObj:
    def __init__(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs

    def __setstate__(self, state):
        if isinstance(state, dict):
            self.__dict__.update(state)
        else:
            self._state = state


class _TorchZipUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        if module == "collections" and name == "OrderedDict":
            from collections import OrderedDict
            return OrderedDict
        if module == "torch._utils" and name == "_rebuild_tensor_v2":
            return lambda storage, offset, size, stride, req_grad, hooks: (
                "TENSOR",
                storage[1].__name__,
                storage[2],
                offset,
                size,
                stride,
            )
        if module == "torch._utils" and name == "_rebuild_parameter":
            return lambda data, req_grad, hooks: data
        return type(name, (_DummyTorchObj,), {"_mod": module})

    def persistent_load(self, pid):
        return pid


def convert_pt_to_fused_safetensors(pt_path: Path, st_path: Path) -> bool:
    """Converts an Ultralytics YOLOv8 .pt zip archive into a BatchNorm-fused .safetensors file."""
    if not pt_path.is_file():
        return False
    try:
        with zipfile.ZipFile(pt_path, "r") as z:
            pkl_candidates = [n for n in z.namelist() if n.endswith("data.pkl")]
            if not pkl_candidates:
                return False
            pkl_name = pkl_candidates[0]
            prefix_dir = pkl_name[: -len("data.pkl")]
            obj = _TorchZipUnpickler(io.BytesIO(z.read(pkl_name))).load()

            def _walk(mod, pfx=""):
                out = {}
                for k, v in getattr(mod, "_parameters", {}).items():
                    if v is not None:
                        out[pfx + k] = v
                for k, v in getattr(mod, "_buffers", {}).items():
                    if v is not None and k != "num_batches_tracked":
                        out[pfx + k] = v
                for k, sub in getattr(mod, "_modules", {}).items():
                    if sub is not None:
                        out.update(_walk(sub, pfx + k + "."))
                return out

            raw = _walk(obj["model"])
            t: Dict[str, np.ndarray] = {}
            for k, spec in raw.items():
                _, stype, key, offset, shape, _ = spec
                raw_bytes = z.read(f"{prefix_dir}data/{key}")
                dtype = (
                    np.float16
                    if "Half" in stype
                    else (np.float32 if "Float" in stype else np.int64)
                )
                arr = np.frombuffer(raw_bytes, dtype=dtype)
                numel = int(np.prod(shape))
                arr = arr[offset : offset + numel].reshape(shape).astype(np.float32)
                t[k] = arr
            names = getattr(obj["model"], "names", {0: "object"})

        fused: Dict[str, np.ndarray] = {}
        processed = set()
        for k in list(t.keys()):
            if k.endswith(".conv.weight"):
                base = k[: -len(".conv.weight")]
                bn_w = base + ".bn.weight"
                if bn_w in t:
                    w = t[k]
                    gamma = t[base + ".bn.weight"]
                    beta = t[base + ".bn.bias"]
                    mean = t[base + ".bn.running_mean"]
                    var = t[base + ".bn.running_var"]
                    scale = gamma / np.sqrt(var + 1e-3)
                    fused[base + ".conv.weight"] = (w * scale.reshape(-1, 1, 1, 1)).astype(np.float32)
                    fused[base + ".conv.bias"] = (beta - mean * scale).astype(np.float32)
                    processed.update([
                        k,
                        bn_w,
                        base + ".bn.bias",
                        base + ".bn.running_mean",
                        base + ".bn.running_var",
                    ])
        for k, v in t.items():
            if k not in processed:
                fused[k] = v.astype(np.float32)

        header: Dict[str, Any] = {
            "__metadata__": {
                "yolov8.names": json.dumps([names[i] for i in sorted(names.keys())])
            }
        }
        offset = 0
        blobs = []
        for k, arr in fused.items():
            b = arr.tobytes()
            header[k] = {
                "dtype": "F32",
                "shape": list(arr.shape),
                "data_offsets": [offset, offset + len(b)],
            }
            offset += len(b)
            blobs.append(b)

        h_bytes = json.dumps(header).encode("utf-8")
        pad = (8 - (len(h_bytes) % 8)) % 8
        h_bytes += b" " * pad
        st_path.parent.mkdir(parents=True, exist_ok=True)
        with open(st_path, "wb") as f:
            f.write(struct.pack("<Q", len(h_bytes)))
            f.write(h_bytes)
            for b in blobs:
                f.write(b)
        return True
    except Exception:
        return False


def ensure_detector_loaded(model_key: str) -> Optional[Dict[str, np.ndarray]]:
    """Loads the requested YOLOv8 detector weights into memory, downloading/converting if needed."""
    if model_key in _LOADED_DETECTORS:
        return _LOADED_DETECTORS[model_key]

    spec = ADETAILER_MODELS.get(model_key)
    if not spec:
        return None

    ADETAILER_DIR.mkdir(parents=True, exist_ok=True)
    st_path = ADETAILER_DIR / spec["st_file"]
    pt_path = ADETAILER_DIR / spec["pt_file"]

    if not st_path.is_file():
        if not pt_path.is_file():
            try:
                from huggingface_hub import hf_hub_download
                hf_hub_download(
                    repo_id=spec["repo_id"],
                    filename=spec["pt_file"],
                    local_dir=str(ADETAILER_DIR),
                )
            except Exception:
                return None
        if pt_path.is_file():
            convert_pt_to_fused_safetensors(pt_path, st_path)

    if not st_path.is_file():
        return None

    try:
        with open(st_path, "rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(hlen).decode("utf-8"))
            data = f.read()
        tensors = {
            k: np.frombuffer(
                data,
                dtype=np.float32,
                count=(v["data_offsets"][1] - v["data_offsets"][0]) // 4,
                offset=v["data_offsets"][0],
            ).reshape(v["shape"])
            for k, v in header.items()
            if k != "__metadata__"
        }
        _LOADED_DETECTORS[model_key] = tensors
        return tensors
    except Exception:
        return None


# =========================================================================
# Pure NumPy YOLOv8n Forward Engine + NMS
# =========================================================================

def _im2col(x: np.ndarray, kh: int, kw: int, s: int, p: int) -> Tuple[np.ndarray, int, int]:
    if p > 0:
        x = np.pad(x, ((0, 0), (p, p), (p, p)), mode="constant")
    C, H, W = x.shape
    oh = (H - kh) // s + 1
    ow = (W - kw) // s + 1
    cols = np.lib.stride_tricks.as_strided(
        x,
        shape=(C, kh, kw, oh, ow),
        strides=(x.strides[0], x.strides[1], x.strides[2], x.strides[1] * s, x.strides[2] * s),
    )
    return cols.reshape(C * kh * kw, oh * ow), oh, ow


def _conv_silu(
    x: np.ndarray,
    w: np.ndarray,
    b: np.ndarray,
    s: int = 1,
    p: Optional[int] = None,
    act: bool = True,
) -> np.ndarray:
    oc, ic, kh, kw = w.shape
    if p is None:
        p = kh // 2
    if kh == 1 and kw == 1 and s == 1 and p == 0:
        C, H, W = x.shape
        out = (w.reshape(oc, ic) @ x.reshape(ic, H * W) + b[:, None]).reshape(oc, H, W)
    else:
        cols, oh, ow = _im2col(x, kh, kw, s, p)
        out = (w.reshape(oc, -1) @ cols + b[:, None]).reshape(oc, oh, ow)
    if act:
        return out / (1.0 + np.exp(-np.clip(out, -40.0, 40.0)))
    return out


def _maxpool5x5(x: np.ndarray) -> np.ndarray:
    p = np.pad(x, ((0, 0), (2, 2), (2, 2)), mode="edge")
    C, H, W = x.shape
    win = np.lib.stride_tricks.as_strided(
        p,
        shape=(C, H, W, 5, 5),
        strides=(p.strides[0], p.strides[1], p.strides[2], p.strides[1], p.strides[2]),
    )
    return win.max(axis=(3, 4))


def _box_iou(box_a: Tuple[float, float, float, float], box_b: Tuple[float, float, float, float]) -> float:
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    return inter / max(1e-6, area_a + area_b - inter)


def detect_yolov8_boxes(
    img_pil: Image.Image,
    model_key: str,
    confidence: float = 0.30,
    iou_thresh: float = 0.45,
    mask_k_largest: int = 2,
    mask_min_ratio: float = 0.001,
    mask_max_ratio: float = 0.90,
    sort_by: str = "area",
) -> List[Dict[str, Any]]:
    """
    Runs YOLOv8n detection on img_pil and returns filtered, NMS-deduplicated bounding boxes.
    Each returned item has: {"label": model_key, "confidence": float, "bbox": [x1, y1, x2, y2]}.
    """
    tensors = ensure_detector_loaded(model_key)
    if tensors is None:
        return []

    orig_w, orig_h = img_pil.size
    img_area = float(orig_w * orig_h)
    inp_size = 640
    scale = min(inp_size / orig_w, inp_size / orig_h)
    nw, nh = int(round(orig_w * scale)), int(round(orig_h * scale))
    pad_w, pad_h = (inp_size - nw) // 2, (inp_size - nh) // 2

    canvas = Image.new("RGB", (inp_size, inp_size), (114, 114, 114))
    canvas.paste(img_pil.convert("RGB").resize((nw, nh), Image.Resampling.BILINEAR), (pad_w, pad_h))
    x = np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1) / 255.0

    def c_layer(inp: np.ndarray, pfx: str, s: int = 1, p: Optional[int] = None, act: bool = True) -> np.ndarray:
        return _conv_silu(inp, tensors[pfx + ".conv.weight"], tensors[pfx + ".conv.bias"], s=s, p=p, act=act)

    def c2f(inp: np.ndarray, pfx: str, n: int = 1, shortcut: bool = True) -> np.ndarray:
        y = c_layer(inp, pfx + ".cv1", s=1, p=0)
        half = y.shape[0] // 2
        ch = [y[:half], y[half:]]
        for i in range(n):
            bo = c_layer(c_layer(ch[-1], f"{pfx}.m.{i}.cv1", s=1), f"{pfx}.m.{i}.cv2", s=1)
            ch.append(ch[-1] + bo if shortcut else bo)
        return c_layer(np.concatenate(ch, axis=0), pfx + ".cv2", s=1, p=0)

    x2 = c2f(c_layer(c_layer(x, "model.0", s=2), "model.1", s=2), "model.2", n=1, shortcut=True)
    x4 = c2f(c_layer(x2, "model.3", s=2), "model.4", n=2, shortcut=True)
    x6 = c2f(c_layer(x4, "model.5", s=2), "model.6", n=2, shortcut=True)
    x8 = c2f(c_layer(x6, "model.7", s=2), "model.8", n=1, shortcut=True)

    s1 = c_layer(x8, "model.9.cv1", s=1, p=0)
    m1 = _maxpool5x5(s1)
    m2 = _maxpool5x5(m1)
    m3 = _maxpool5x5(m2)
    x9 = c_layer(np.concatenate([s1, m1, m2, m3], axis=0), "model.9.cv2", s=1, p=0)

    x12 = c2f(np.concatenate([x9.repeat(2, axis=1).repeat(2, axis=2), x6], axis=0), "model.12", n=1, shortcut=False)
    p3 = c2f(np.concatenate([x12.repeat(2, axis=1).repeat(2, axis=2), x4], axis=0), "model.15", n=1, shortcut=False)
    p4 = c2f(np.concatenate([c_layer(p3, "model.16", s=2), x12], axis=0), "model.18", n=1, shortcut=False)
    p5 = c2f(np.concatenate([c_layer(p4, "model.19", s=2), x9], axis=0), "model.21", n=1, shortcut=False)

    candidates: List[Tuple[float, Tuple[float, float, float, float]]] = []
    ar = np.arange(16, dtype=np.float32)

    for idx, (feat, stride) in enumerate([(p3, 8), (p4, 16), (p5, 32)]):
        b = _conv_silu(
            c_layer(c_layer(feat, f"model.22.cv2.{idx}.0"), f"model.22.cv2.{idx}.1"),
            tensors[f"model.22.cv2.{idx}.2.weight"],
            tensors[f"model.22.cv2.{idx}.2.bias"],
            p=0,
            act=False,
        )
        c = _conv_silu(
            c_layer(c_layer(feat, f"model.22.cv3.{idx}.0"), f"model.22.cv3.{idx}.1"),
            tensors[f"model.22.cv3.{idx}.2.weight"],
            tensors[f"model.22.cv3.{idx}.2.bias"],
            p=0,
            act=False,
        )
        cls_prob = 1.0 / (1.0 + np.exp(-np.clip(c, -40.0, 40.0)))
        _, H, W = b.shape
        b_dfl = b.reshape(4, 16, H, W)
        b_exp = np.exp(b_dfl - b_dfl.max(axis=1, keepdims=True))
        dist = ((b_exp / b_exp.sum(axis=1, keepdims=True)) * ar.reshape(1, 16, 1, 1)).sum(axis=1)
        scores = cls_prob.max(axis=0)

        for y, xc in zip(*np.where(scores >= confidence)):
            sc = float(scores[y, xc])
            l, td, r, bd = dist[:, y, xc]
            cx, cy = xc + 0.5, y + 0.5
            x1 = max(0.0, min(float(orig_w), ((cx - l) * stride - pad_w) / scale))
            y1 = max(0.0, min(float(orig_h), ((cy - td) * stride - pad_h) / scale))
            x2_b = max(0.0, min(float(orig_w), ((cx + r) * stride - pad_w) / scale))
            y2_b = max(0.0, min(float(orig_h), ((cy + bd) * stride - pad_h) / scale))
            bw, bh = x2_b - x1, y2_b - y1
            if bw < 12 or bh < 12:
                continue
            ratio = (bw * bh) / max(1.0, img_area)
            if ratio < mask_min_ratio or ratio > mask_max_ratio:
                continue
            candidates.append((sc, (x1, y1, x2_b, y2_b)))

    # Non-Maximum Suppression (NMS)
    candidates.sort(key=lambda item: item[0], reverse=True)
    kept: List[Dict[str, Any]] = []
    for sc, box in candidates:
        if any(_box_iou(box, prev["bbox"]) > iou_thresh for prev in kept):
            continue
        x1, y1, x2_b, y2_b = [int(round(v)) for v in box]
        area = (x2_b - x1) * (y2_b - y1)
        kept.append({
            "label": model_key,
            "confidence": round(sc, 3),
            "bbox": [x1, y1, x2_b, y2_b],
            "area": area,
        })

    # Sort & Top-K filtering
    if sort_by == "confidence":
        kept.sort(key=lambda d: d["confidence"], reverse=True)
    elif sort_by == "left_to_right":
        kept.sort(key=lambda d: d["bbox"][0])
    elif sort_by == "center_to_edge":
        cx_img, cy_img = orig_w / 2.0, orig_h / 2.0
        kept.sort(
            key=lambda d: ((d["bbox"][0] + d["bbox"][2]) / 2.0 - cx_img) ** 2
            + ((d["bbox"][1] + d["bbox"][3]) / 2.0 - cy_img) ** 2
        )
    else:  # default: area (largest first)
        kept.sort(key=lambda d: d["area"], reverse=True)

    if mask_k_largest > 0:
        kept = kept[:mask_k_largest]

    return kept


# =========================================================================
# ADetailer Crop -> Qwen-2.1-Turbo Inpaint (with Ref Images) -> Composite
# =========================================================================

def _compute_padded_crop_box(
    bbox: List[int],
    img_w: int,
    img_h: int,
    padding: int = 48,
) -> Tuple[int, int, int, int]:
    """
    Computes a square (or near-square) padded crop window around bbox, clamped to image bounds.
    """
    x1, y1, x2, y2 = bbox
    bw, bh = x2 - x1, y2 - y1
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0

    # Make the crop region square around the target with generous context padding
    side = max(bw, bh) + 2 * max(16, padding)
    side = max(160, min(side, max(img_w, img_h)))

    half = side / 2.0
    cx1 = int(round(cx - half))
    cy1 = int(round(cy - half))
    cx2 = cx1 + int(round(side))
    cy2 = cy1 + int(round(side))

    # Shift inside image boundaries while keeping size if possible
    if cx1 < 0:
        cx2 = min(img_w, cx2 - cx1)
        cx1 = 0
    if cy1 < 0:
        cy2 = min(img_h, cy2 - cy1)
        cy1 = 0
    if cx2 > img_w:
        cx1 = max(0, cx1 - (cx2 - img_w))
        cx2 = img_w
    if cy2 > img_h:
        cy1 = max(0, cy1 - (cy2 - img_h))
        cy2 = img_h

    return cx1, cy1, max(cx1 + 32, cx2), max(cy1 + 32, cy2)


def _build_feathered_mask(
    crop_w: int,
    crop_h: int,
    rel_bbox: Tuple[int, int, int, int],
    dilate_erode: int = 8,
    mask_blur: int = 12,
    rounded_ellipse: bool = True,
) -> Image.Image:
    """
    Creates a smooth grayscale ('L') mask inside the crop box (0 = keep original, 255 = inpaint).
    """
    mask = Image.new("L", (crop_w, crop_h), 0)
    draw = ImageDraw.Draw(mask)

    rx1, ry1, rx2, ry2 = rel_bbox
    rx1 = max(2, rx1 - dilate_erode)
    ry1 = max(2, ry1 - dilate_erode)
    rx2 = min(crop_w - 2, rx2 + dilate_erode)
    ry2 = min(crop_h - 2, ry2 + dilate_erode)

    if rounded_ellipse:
        # Rounded rectangle / ellipse hybrid gives natural facial & hand blending without sharp corners
        radius = int(min(rx2 - rx1, ry2 - ry1) * 0.28)
        draw.rounded_rectangle([rx1, ry1, rx2, ry2], radius=max(8, radius), fill=255)
    else:
        draw.rectangle([rx1, ry1, rx2, ry2], fill=255)

    if mask_blur > 0:
        mask = mask.filter(ImageFilter.GaussianBlur(radius=float(mask_blur)))

    return mask


def _sanitize_inpaint_prompt(base_prompt: str, suffix: str) -> str:
    p = (base_prompt or "").strip()
    if p.lower().startswith("head_swap:"):
        # Strip destructive full-canvas replacement directives for local crop inpainting
        p = re.sub(r"head_swap:\s*", "", p, flags=re.IGNORECASE)
        p = re.sub(r"start with Picture 1 as the base image[^.]*\.\s*", "", p, flags=re.IGNORECASE)
        p = re.sub(r"remove the head from Picture 1 completely and replace it with the head from Picture 2[^,.]*[,.]\s*", "", p, flags=re.IGNORECASE)
    p = p.strip().strip(",")
    if p:
        return f"{p}, {suffix}"
    return suffix


def _combine_negative_prompt(base_neg: str, default_neg_suffix: str, custom_ad_neg: str = "") -> str:
    parts = []
    if custom_ad_neg:
        parts.append(custom_ad_neg)
    elif base_neg:
        parts.append(base_neg)
    if default_neg_suffix:
        parts.append(default_neg_suffix)
    combined = ", ".join(parts)
    seen = set()
    cleaned = []
    for tok in [t.strip() for t in combined.split(",") if t.strip()]:
        if tok.lower() not in seen:
            seen.add(tok.lower())
            cleaned.append(tok)
    return ", ".join(cleaned)


async def _run_sub_inpaint_job(
    payload: Dict[str, Any],
    timeout_sec: float = 180.0,
    progress_cb: Optional[Any] = None,
    det_label: str = "face",
) -> Optional[bytes]:
    """Submits an inpaint job to sd-server and awaits its completed PNG bytes."""
    async with httpx.AsyncClient(timeout=30.0) as client:
        res = await client.post(f"{SD_SERVER_URL}/sdcpp/v1/img_gen", json=payload)
        if res.status_code not in (200, 202):
            print(f"[ADetailer] Inpaint submit failed: status={res.status_code}, text={res.text}")
            return None
        job_id = res.json().get("id")
        if not job_id:
            print(f"[ADetailer] Inpaint submit did not return job_id: {res.text}")
            return None

    print(f"[ADetailer] Inpaint sub-job {job_id} dispatched ({payload.get('width')}x{payload.get('height')}, strength={payload.get('strength')})")
    t0 = time.time()
    async with httpx.AsyncClient(timeout=15.0) as client:
        while (time.time() - t0) < timeout_sec:
            await asyncio.sleep(0.40)
            try:
                r = await client.get(f"{SD_SERVER_URL}/sdcpp/v1/jobs/{job_id}")
            except Exception:
                continue
            if r.status_code != 200:
                continue
            j = r.json()
            st = j.get("status")
            prog = j.get("progress") or {}
            sub_stage = prog.get("stage") or st
            if progress_cb and sub_stage == "sampling":
                c = prog.get("completed", 0)
                tot = prog.get("total", 8)
                progress_cb(f"ADETAILER // REFINING {det_label.upper()} // STEP {c} OF {tot}", c, tot)

            if st == "completed":
                imgs = (j.get("result") or {}).get("images") or []
                if imgs and imgs[0].get("b64_json"):
                    elapsed = round(time.time() - t0, 2)
                    print(f"[ADetailer] Sub-job {job_id} completed in {elapsed}s")
                    return base64.b64decode(imgs[0]["b64_json"])
                return None
            if st in ("failed", "cancelled"):
                print(f"[ADetailer] Sub-job {job_id} {st}: {j.get('error')}")
                return None
    print(f"[ADetailer] Sub-job {job_id} timed out after {timeout_sec}s")
    return None


async def run_adetailer_pipeline(
    img_bytes: bytes,
    ad_config: Dict[str, Any],
    base_prompt: str = "",
    base_negative_prompt: str = "",
    capped_ref_images: Optional[List[str]] = None,
    loras: Optional[List[Dict[str, Any]]] = None,
    seed: int = 42,
    sample_params: Optional[Dict[str, Any]] = None,
    progress_cb: Optional[Any] = None,
) -> Tuple[bytes, List[Dict[str, Any]]]:
    """
    Executes multi-pass ADetailer (Face, Hands, Person, or Face + Hands) on img_bytes.
    Preserves reference images (Picture 1 / Picture 2) when inpainting each detected crop!
    Returns (refined_png_bytes, detections_list).
    """
    target_choice = (ad_config.get("detector") or "face_yolov8n").strip()
    if target_choice == "face_and_hands":
        detector_Order = ["face_yolov8n", "hand_yolov8n"]
    elif target_choice in ADETAILER_MODELS:
        detector_Order = [target_choice]
    else:
        detector_Order = ["face_yolov8n"]

    confidence = float(ad_config.get("confidence", 0.30))
    mask_k_largest = int(ad_config.get("mask_k_largest", 2))
    mask_min_ratio = float(ad_config.get("mask_min_ratio", 0.001))
    mask_max_ratio = float(ad_config.get("mask_max_ratio", 0.90))
    dilate_erode = int(ad_config.get("dilate_erode", 8))
    mask_blur = int(ad_config.get("mask_blur", 12))
    inpaint_padding = int(ad_config.get("inpaint_padding", 48))
    inpaint_size = _snap_32(int(ad_config.get("inpaint_size", 768)))
    denoising_strength = max(0.10, min(0.90, float(ad_config.get("denoising_strength", 0.35))))
    steps = max(4, min(20, int(ad_config.get("steps", 8))))
    sort_by = ad_config.get("sort_by", "area")
    use_ref_images = bool(ad_config.get("use_ref_images", True))
    ref_slot = int(ad_config.get("ref_slot", 0) or 0)

    custom_ad_prompt = (ad_config.get("prompt") or "").strip()
    custom_ad_neg = (ad_config.get("negative_prompt") or "").strip()

    base_img = Image.open(io.BytesIO(img_bytes))
    has_alpha = base_img.mode == "RGBA"
    alpha_ch = base_img.getchannel("A") if has_alpha else None
    working_rgb = base_img.convert("RGB")
    orig_w, orig_h = working_rgb.size

    all_detections: List[Dict[str, Any]] = []
    is_minimax = (engine.active_family in ("p_h3_image", "minimax_h3"))

    for det_key in detector_Order:
        # Run YOLOv8 detection in executor thread to keep asyncio loop responsive
        loop = asyncio.get_event_loop()
        dets = await loop.run_in_executor(
            None,
            lambda dk=det_key: detect_yolov8_boxes(
                working_rgb,
                dk,
                confidence=confidence,
                mask_k_largest=mask_k_largest,
                mask_min_ratio=mask_min_ratio,
                mask_max_ratio=mask_max_ratio,
                sort_by=sort_by,
            ),
        )
        if not dets:
            print(f"[ADetailer] No targets found by {det_key} (conf >= {confidence})")
            continue

        print(f"[ADetailer] Detected {len(dets)} {det_key} targets: {[d['bbox'] for d in dets]}")
        spec = ADETAILER_MODELS.get(det_key, ADETAILER_MODELS["face_yolov8n"])
        default_suffix = spec.get("default_prompt_suffix", "")
        default_neg_suffix = spec.get("default_negative_suffix", "")

        if custom_ad_prompt:
            eff_prompt = custom_ad_prompt.replace("[PROMPT]", base_prompt)
        elif base_prompt:
            eff_prompt = _sanitize_inpaint_prompt(base_prompt, default_suffix)
        else:
            eff_prompt = default_suffix

        if is_minimax and len(eff_prompt.split()) < 35:
            eff_prompt = eff_prompt + ", natural skin texture, sharp focus, studio portrait lighting, lifelike facial proportions, clear detailed eyes and eyelashes, high resolution photography"

        eff_neg = _combine_negative_prompt(base_negative_prompt, default_neg_suffix, custom_ad_neg)

        for det_idx, det in enumerate(dets):
            if progress_cb:
                progress_cb(f"ADETAILER // REFINING {spec.get('label', det_key).upper()} ({det_idx+1}/{len(dets)})...", 0, steps)
            bbox = det["bbox"]
            cx1, cy1, cx2, cy2 = _compute_padded_crop_box(bbox, orig_w, orig_h, padding=inpaint_padding)
            crop_w, crop_h = cx2 - cx1, cy2 - cy1

            # Relative bbox inside the crop window
            rel_bbox = (
                bbox[0] - cx1,
                bbox[1] - cy1,
                bbox[2] - cx1,
                bbox[3] - cy1,
            )

            # Extract crop & build feathered mask
            crop_rgb = working_rgb.crop((cx1, cy1, cx2, cy2))
            feather_mask_orig = _build_feathered_mask(
                crop_w,
                crop_h,
                rel_bbox,
                dilate_erode=dilate_erode,
                mask_blur=mask_blur,
                rounded_ellipse=True,
            )

            # Compute 32px-aligned inpaint resolution preserving crop aspect ratio
            aspect = crop_w / max(1.0, float(crop_h))
            if aspect >= 1.0:
                target_w = inpaint_size
                target_h = _snap_32(int(round(inpaint_size / aspect)))
            else:
                target_h = inpaint_size
                target_w = _snap_32(int(round(inpaint_size * aspect)))

            crop_upscaled = crop_rgb.resize((target_w, target_h), Image.Resampling.LANCZOS)
            mask_upscaled = feather_mask_orig.resize((target_w, target_h), Image.Resampling.BILINEAR)

            crop_buf = io.BytesIO()
            crop_upscaled.save(crop_buf, format="PNG")
            init_b64 = f"data:image/png;base64,{base64.b64encode(crop_buf.getvalue()).decode('ascii')}"

            mask_buf = io.BytesIO()
            mask_upscaled.save(mask_buf, format="PNG")
            mask_b64 = f"data:image/png;base64,{base64.b64encode(mask_buf.getvalue()).decode('ascii')}"

            eff_steps = 8 if is_minimax else steps
            eff_method = "euler" if is_minimax else (sample_params or {}).get("sample_method", "euler")
            eff_scheduler = "discrete" if is_minimax else (sample_params or {}).get("scheduler", "discrete")
            eff_sigmas = (
                list(OFFICIAL_MINIMAX_H3_SIGMAS)
                if is_minimax
                else (list(OFFICIAL_TURBO_SIGMAS) if eff_steps == 8 else [])
            )

            ad_sample_params: Dict[str, Any] = {
                "scheduler": eff_scheduler,
                "sample_method": eff_method,
                "sample_steps": eff_steps,
                "custom_sigmas": eff_sigmas,
                "guidance": {
                    "txt_cfg": 1.0,
                    "distilled_guidance": 3.5,
                },
            }

            sub_payload: Dict[str, Any] = {
                "prompt": eff_prompt,
                "negative_prompt": eff_neg,
                "width": target_w,
                "height": target_h,
                "init_image": init_b64,
                "mask_image": mask_b64,
                "strength": denoising_strength,
                "seed": (seed + det_idx + 1) if seed >= 0 else 42 + det_idx,
                "batch_count": 1,
                "output_format": "png",
                "output_compression": 100,
                "preview": "none",
                "sample_params": ad_sample_params,
                "vae_tiling_params": {
                    "enabled": True,
                    "temporal_tiling": False,
                    "tile_size_w": 256 if is_minimax else 512,
                    "tile_size_h": 256 if is_minimax else 512,
                    "target_overlap": 0.25 if is_minimax else 0.125,
                },
            }

            # Attach Reference Images (either a single isolated ref_slot or all refs)
            if use_ref_images and capped_ref_images:
                if 1 <= ref_slot <= len(capped_ref_images):
                    sub_payload["ref_images"] = [capped_ref_images[ref_slot - 1]]
                elif ref_slot == 0 and not is_minimax:
                    sub_payload["ref_images"] = capped_ref_images

            if loras:
                sub_payload["lora"] = loras

            refined_bytes = await _run_sub_inpaint_job(
                sub_payload,
                progress_cb=progress_cb,
                det_label=spec.get("label", det_key),
            )
            if refined_bytes:
                refined_crop = Image.open(io.BytesIO(refined_bytes)).convert("RGB")
                if refined_crop.size != (crop_w, crop_h):
                    refined_crop = refined_crop.resize((crop_w, crop_h), Image.Resampling.LANCZOS)

                # Composite smoothly back onto working_rgb using the feathered mask
                composited_patch = Image.composite(refined_crop, crop_rgb, feather_mask_orig)
                working_rgb.paste(composited_patch, (cx1, cy1))
                det["refined"] = True
                det["crop_box"] = [cx1, cy1, cx2, cy2]
                det["inpaint_res"] = f"{target_w}x{target_h}"
                all_detections.append(det)

    if not all_detections:
        return img_bytes, []

    final_img = working_rgb
    if has_alpha and alpha_ch is not None:
        r, g, b = working_rgb.split()
        final_img = Image.merge("RGBA", (r, g, b, alpha_ch))

    out_buf = io.BytesIO()
    final_img.save(out_buf, format="PNG")
    return out_buf.getvalue(), all_detections
