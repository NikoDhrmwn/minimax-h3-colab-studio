import base64
import io
import json
import math
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image


def _dgl_str(val: str) -> str:
    """Serialize a Python string as a DGL double-quoted string literal."""
    return json.dumps(str(val), ensure_ascii=False)


def _dgl_path(path: Path) -> str:
    """Serialize a filesystem path with forward slashes for DGL."""
    return _dgl_str(str(path.resolve()).replace("\\", "/"))


def _compute_ref_size(orig_w: int, orig_h: int, max_area: int, factor: int = 32) -> Tuple[int, int]:
    """Compute aspect-preserving (w, h) snapped to `factor` with area <= max_area."""
    if orig_w <= 0 or orig_h <= 0:
        return (1024, 1024)
    cur_area = orig_w * orig_h
    target_area = min(cur_area, max_area)
    w = math.sqrt(float(target_area) * float(orig_w) / float(orig_h))
    h = w * float(orig_h) / float(orig_w)
    rw = max(factor, int(round(w / factor)) * factor)
    rh = max(factor, int(round(h / factor)) * factor)
    return (rw, rh)


def _parse_cache_dgl(cache_mode: str, cache_option: str) -> str:
    mode = (cache_mode or "disabled").strip().lower().replace("-", "_")
    if not mode or mode == "disabled":
        return ""
    if mode not in ("easycache", "ucache", "dbcache", "taylorseer", "cache_dit", "spectrum"):
        return ""

    kv: Dict[str, str] = {}
    for part in (cache_option or "").split(","):
        part = part.strip()
        if "=" in part:
            k, v = part.split("=", 1)
            kv[k.strip().lower()] = v.strip()

    args: List[str] = [f"mode = {_dgl_str(mode)}"]
    if mode == "easycache":
        thr = float(kv.get("threshold", kv.get("reuse_threshold", 0.20)))
        start = float(kv.get("start", kv.get("start_percent", 0.15)))
        end = float(kv.get("end", kv.get("end_percent", 0.90)))
        args.append(f"reuse_threshold = {thr}")
        args.append(f"start_percent = {start}")
        args.append(f"end_percent = {end}")
    elif mode in ("dbcache", "taylorseer", "cache_dit"):
        thr = float(kv.get("threshold", kv.get("residual_diff_threshold", 0.12)))
        warmup = int(float(kv.get("warmup", kv.get("max_warmup_steps", 2))))
        args.append(f"residual_diff_threshold = {thr}")
        args.append(f"max_warmup_steps = {warmup}")
    return f", cache = cache({', '.join(args)})"


def save_dgl_ref_images(
    ref_images_b64: List[str],
    tmp_dir: Path,
    max_area: int,
) -> Tuple[List[Path], List[Tuple[int, int]]]:
    """Decode base64 reference images to temp PNGs and compute their capped (w, h)."""
    tmp_dir.mkdir(parents=True, exist_ok=True)
    run_tag = uuid.uuid4().hex[:12]
    saved_paths: List[Path] = []
    target_sizes: List[Tuple[int, int]] = []

    for idx, b64_str in enumerate(ref_images_b64):
        raw_b64 = b64_str.split(",", 1)[1] if "," in b64_str else b64_str
        img_bytes = base64.b64decode(raw_b64)
        with Image.open(io.BytesIO(img_bytes)) as im:
            im = im.convert("RGB")
            rw, rh = _compute_ref_size(im.width, im.height, max_area=max_area, factor=32)
            out_path = tmp_dir / f"dgl_{run_tag}_ref_{idx}.png"
            im.save(out_path, format="PNG")
            saved_paths.append(out_path)
            target_sizes.append((rw, rh))

    return saved_paths, target_sizes


def build_upscale_dgl(
    *,
    upscaler_path: Path,
    input_path: Path,
    tile_size: int = 128,
) -> str:
    """Build a DGL script for RealESRGAN GPU upscaling via /sdcpp/v1/dgl/jobs."""
    return (
        "# version: 0.0.0\n\n"
        "var {\n"
        f"    model_path = {_dgl_path(upscaler_path)}\n"
        f"    input_path = {_dgl_path(input_path)}\n"
        f"    tile_size = {max(64, int(tile_size))}\n"
        "}\n\n"
        "fn main() {\n"
        "    model = load_upscaler(model_path, tile_size = tile_size)\n"
        "    raw = image::load(input_path)\n"
        "    out = upscale(model, raw)\n"
        "    encoded = image::encode(out)\n"
        "    return {image = encoded}\n"
        "}\n"
    )


def build_qwen21_edit_dgl(
    *,
    model_path: Path,
    text_path: Path,
    vision_path: Optional[Path],
    vae_path: Path,
    lora_dir: Path,
    ref_paths: List[Path],
    ref_sizes: List[Tuple[int, int]],
    prompt: str,
    negative_prompt: str,
    width: int,
    height: int,
    seed: int,
    batch_count: int,
    steps: int,
    scheduler: str,
    method: str,
    custom_sigmas: Optional[List[float]],
    txt_cfg: float,
    distilled_guidance: float,
    loras: List[Dict[str, Any]],
    cache_mode: str,
    cache_option: str,
    enable_preview: bool,
    vae_tiling: Dict[str, Any],
) -> str:
    """
    Build a DGL script for Qwen-Image 2.1 multi-reference editing that keeps
    reference images capped (restoring `resize_before_vae=false`) and encodes
    text/references once across all `batch_count` images.
    """
    eff_batch = max(1, min(16, int(batch_count or 1)))
    var_lines: List[str] = [
        f"    model_path = {_dgl_path(model_path)}",
        f"    text_path = {_dgl_path(text_path)}",
    ]
    if vision_path:
        var_lines.append(f"    vision_path = {_dgl_path(vision_path)}")
    var_lines.extend([
        f"    vae_path = {_dgl_path(vae_path)}",
        f"    prompt = {_dgl_str(prompt)}",
        f"    negative_prompt = {_dgl_str(negative_prompt or '')}",
        f"    width = {int(width)}",
        f"    height = {int(height)}",
        f"    seed = {int(seed)}",
        '    rng_type = "cuda"',
        f"    steps = {int(steps)}",
        f"    cfg_scale = {float(txt_cfg)}",
        f"    method = {_dgl_str(method or 'euler')}",
        f"    scheduler = {_dgl_str(scheduler or 'discrete')}",
    ])
    for i, rpath in enumerate(ref_paths):
        var_lines.append(f"    reference_{i}_path = {_dgl_path(rpath)}")
    if custom_sigmas:
        sig_str = ", ".join(f"{float(s):.6f}" for s in custom_sigmas)
        var_lines.append(f"    custom_sigmas = [{sig_str}]")

    tiling_opt = ""
    if vae_tiling.get("enabled", True):
        tw = int(vae_tiling.get("tile_size_w", 512) or 512)
        th = int(vae_tiling.get("tile_size_h", 512) or 512)
        ov = float(vae_tiling.get("target_overlap", 0.125) or 0.125)
        tiling_opt = (
            f", tiling = tiling(enabled = true, temporal_tiling = false, "
            f"tile_size_w = {tw}, tile_size_h = {th}, target_overlap = {ov}, "
            f"rel_size_w = 0.0, rel_size_h = 0.0)"
        )

    vision_arg = ", vision_path = vision_path" if vision_path else ""
    body_lines: List[str] = [
        '    base_model = load_dit(model_path, family = "qwen_image_2_1", params_backend = "cpu", flash_attn_mode = "auto")',
        f'    base_text = load_text_encoder(text_path, family = "qwen_image_2_1", params_backend = "cpu", flash_attn_mode = "auto"{vision_arg})',
        '    vae = load_vae(vae_path, family = "qwen_image_2_1", params_backend = "cpu", flash_attn_mode = "auto")',
    ]

    cur_model = "base_model"
    for i, l in enumerate(loras or []):
        lpath_raw = l.get("path", "")
        if not lpath_raw:
            continue
        lpath = Path(lpath_raw)
        if not lpath.is_absolute():
            lpath = lora_dir / lpath_raw
        weight = float(l.get("multiplier", 1.0))
        next_model = f"model_lora_{i}"
        body_lines.append(f"    lora_{i} = load_lora({_dgl_path(lpath)})")
        body_lines.append(f'    {next_model} = apply_lora({cur_model}, lora_{i}, weight = {weight}, mode = "auto")')
        cur_model = next_model

    body_lines.append(f"    model = {cur_model}")
    body_lines.append("    text = base_text")
    body_lines.append("    encode_rng = make_rng(rng_type, seed = seed)")
    body_lines.append("    base = tensor::zeros(latent_shape(vae, width = width, height = height))")

    ref_pixel_vars: List[str] = []
    ref_latent_vars: List[str] = []
    for i, (rw, rh) in enumerate(ref_sizes):
        body_lines.append(f"    reference_{i} = image::load(reference_{i}_path)")
        body_lines.append(f"    reference_{i}_original = image::to_f32(reference_{i}, channels = 4)")
        body_lines.append(f'    reference_{i}_pixels = tensor::interpolate(reference_{i}_original, size = [{int(rw)}, {int(rh)}], mode = "bilinear")')
        body_lines.append(f"    reference_latent_{i} = vae_to_dit_latents(vae, vae_encode(vae, reference_{i}_pixels, rng = encode_rng{tiling_opt}))")
        ref_pixel_vars.append(f"reference_{i}_pixels")
        ref_latent_vars.append(f"reference_latent_{i}")

    media_list = "[" + ", ".join(ref_pixel_vars) + "]"
    ref_latents_list = "[" + ", ".join(ref_latent_vars) + "]"

    body_lines.append(f"    positive = encode_prompt(text, prompt, width = width, height = height, media = {media_list})")
    body_lines.append(
        f'    pos = predictor(model, positive, ref_latents = {ref_latents_list}, '
        f'ref_index_mode = "increase", guidance = {float(distilled_guidance)})'
    )

    use_cfg = abs(float(txt_cfg) - 1.0) > 1e-4
    if use_cfg:
        body_lines.append(f"    negative = encode_prompt(text, negative_prompt, width = width, height = height, media = {media_list})")
        body_lines.append(
            f'    neg = predictor(model, negative, ref_latents = {ref_latents_list}, '
            f'ref_index_mode = "increase", guidance = {float(distilled_guidance)})'
        )
        body_lines.append("    guided = cfg(pos, neg, scale = cfg_scale)")
    else:
        body_lines.append("    guided = pos")

    if custom_sigmas:
        body_lines.append('    sigmas = tensor::vector(custom_sigmas, dtype = "f32")')
    else:
        body_lines.append("    sigmas = make_sigmas(guided, latent = base, steps = steps, scheduler = scheduler)")

    sample_opts = _parse_cache_dgl(cache_mode, cache_option)
    if enable_preview:
        sample_opts += ", observer = preview(decoder = vae)"

    return_fields: List[str] = []
    for b in range(eff_batch):
        bseed = int(seed) + b
        sfx = "" if eff_batch == 1 else f"_{b}"
        body_lines.append(f"    rng{sfx} = make_rng(rng_type, seed = {bseed})")
        body_lines.append(f"    start{sfx} = add_noise(guided, base, tensor::randn_like(base, rng = rng{sfx}), sigma = sigmas[0])")
        body_lines.append(f"    latent{sfx} = sample(start{sfx}, sigmas, predict = guided, method = method, rng = rng{sfx}{sample_opts})")
        body_lines.append(f"    image{sfx} = vae_decode(vae, dit_to_vae_latents(vae, latent{sfx}){tiling_opt})")
        body_lines.append(f"    encoded{sfx} = image::encode(image{sfx})")
        return_fields.append(f"image{sfx} = encoded{sfx}")

    body_lines.append("    return {" + ", ".join(return_fields) + "}")

    script = (
        "# version: 0.0.0\n\n"
        "var {\n"
        + "\n".join(var_lines)
        + "\n}\n\n"
        "fn main() {\n"
        + "\n".join(body_lines)
        + "\n}\n"
    )
    return script
