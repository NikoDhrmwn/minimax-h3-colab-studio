from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field

class LoraItem(BaseModel):
    path: str
    multiplier: float = 1.0
    is_high_noise: bool = False

class HiresConfig(BaseModel):
    enabled: bool = False
    upscaler: str = "RealESRGAN_x4plus.pth"
    scale: float = 1.5
    target_width: int = 0
    target_height: int = 0
    steps: int = 4
    denoising_strength: float = 0.35
    sharpen: float = 0.35
    custom_sigmas: List[float] = []
    upscale_tile_size: int = 128


class AdetailerConfig(BaseModel):
    enabled: bool = False
    detector: str = "face_yolov8n"  # face_yolov8n, hand_yolov8n, face_and_hands, person_yolov8n
    prompt: str = ""
    negative_prompt: str = ""
    confidence: float = 0.30
    mask_k_largest: int = 2
    mask_min_ratio: float = 0.001
    mask_max_ratio: float = 0.90
    dilate_erode: int = 8
    mask_blur: int = 12
    inpaint_padding: int = 48
    inpaint_size: int = 768
    denoising_strength: float = 0.35
    steps: int = 8
    sort_by: str = "area"
    use_ref_images: bool = True
    ref_slot: int = 0  # 0 = all refs, 1..N = 1-based single ref index

class VaeTilingConfig(BaseModel):
    enabled: bool = True
    temporal_tiling: bool = False
    tile_size_w: int = 256
    tile_size_h: int = 256
    target_overlap: float = 0.5
    extra_tiling_args: str = ""

class GuidanceConfig(BaseModel):
    txt_cfg: float = 1.0
    img_cfg: Optional[float] = None
    distilled_guidance: float = 3.5

class SampleParamsConfig(BaseModel):
    scheduler: str = "discrete"
    sample_method: str = "euler"
    sample_steps: int = 8
    eta: Optional[float] = 1.0
    shifted_timestep: int = 0
    custom_sigmas: List[float] = []
    flow_shift: float = 0.0
    guidance: GuidanceConfig = GuidanceConfig()

class GenerateRequest(BaseModel):
    prompt: str
    negative_prompt: str = ""
    mode: str = "t2i"  # t2i, ref_edit, inpaint
    width: int = 1024
    height: int = 1024
    strength: float = 0.75
    seed: int = -1
    batch_count: int = 1
    use_turbo_sigmas: bool = True

    # Image inputs (base64 or data URL)
    init_image: Optional[str] = None
    mask_image: Optional[str] = None
    ref_images: List[str] = []

    # Reference image parameters
    ref_max_dim: int = 1280  # Caps ref image pixel budget (0 = original/native snapped to 32px)
    ref_image_args: str = ""
    increase_ref_index: bool = False
    image_preprocess: Optional[str] = None

    # LoRAs
    loras: List[LoraItem] = []

    # Sampling
    sample_params: SampleParamsConfig = SampleParamsConfig()

    # Hires, ADetailer & VAE Tiling
    hires: HiresConfig = HiresConfig()
    adetailer: AdetailerConfig = AdetailerConfig()
    vae_tiling_params: VaeTilingConfig = VaeTilingConfig()

    # Caching
    cache_mode: str = "disabled"
    cache_option: str = ""

    # Live Preview
    preview: str = "proj"  # proj, vae, none
    preview_interval: int = 1

    # Output
    output_format: str = "png"
    output_compression: int = 100

class ModelLoadRequest(BaseModel):
    bundle_id: Optional[str] = None
    diffusion_model: Optional[str] = None
    llm: Optional[str] = None
    llm_vision: Optional[str] = None
    embeddings_connectors: Optional[str] = None
    vae: Optional[str] = None
    sigmas_preset: Optional[str] = None


class ModelDownloadRequest(BaseModel):
    catalog_id: str

class PresetSaveRequest(BaseModel):
    name: str
    category: str = "Custom"
    config: Dict[str, Any]

class StandaloneUpscaleRequest(BaseModel):
    image: str
    method: str = "RealESRGAN_x4plus.pth"  # RealESRGAN_x4plus.pth, lanczos_crisp, lanczos, bicubic, bilinear, nearest
    scale: float = 2.0
    sharpen: float = 0.35
    upscaler: Optional[str] = None
    repeats: int = 1
    tile_size: int = 128
    output_format: str = "png"


class StandaloneAdetailerRequest(BaseModel):
    image: str
    detector: str = "face_yolov8n"
    prompt: str = ""
    negative_prompt: str = ""
    confidence: float = 0.30
    mask_k_largest: int = 2
    dilate_erode: int = 8
    mask_blur: int = 12
    inpaint_padding: int = 48
    inpaint_size: int = 768
    denoising_strength: float = 0.35
    steps: int = 8
    seed: int = -1
    ref_images: List[str] = []
    ref_max_dim: int = 1280
    use_ref_images: bool = True
    ref_slot: int = 0  # 0 = all refs, 1..N = 1-based single ref index
