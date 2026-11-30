"""Pinned assets and local environment for the optional Pixal3D runtime."""

import os
from pathlib import Path

PIXAL_HOME = (
    Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local")) / "Local3DStudio" / "Pixal3D"
    if os.name == "nt" else Path.home() / ".local" / "share" / "local-3d-studio" / "pixal3d"
)
PIXAL_INSTALLER = "install_pixal3d_windows.bat" if os.name == "nt" else "install_pixal3d.bat"
PIXAL_LAUNCHER = "start_pixal3d_windows.bat" if os.name == "nt" else "start_pixal3d.bat"
PIXAL_REPO = "TencentARC/Pixal3D"
PIXAL_REVISION = "b0cb2e1b794cab9aa0ac38a95d794a4d9337437f"
PIXAL_CODE_REVISION = "f7cf38429b0bd264f1995f0f8743a88b1c728b94"
PIXAL_CODE = PIXAL_HOME / "source" / PIXAL_CODE_REVISION
PIXAL_CODE_HASH = "0eeeb947f0657d56a6b96fe873049b226a6e46e6e2060d904c57ae4ea6f2a2ec"
PIXAL_MODELS = PIXAL_HOME / "weights" / PIXAL_REVISION

DINO_REPO = "facebook/dinov3-vitl16-pretrain-lvd1689m"
DINO_REVISION = "ea8dc2863c51be0a264bab82070e3e8836b02d51"
DINO_MODEL = PIXAL_HOME / "weights" / DINO_REVISION

NAF_REVISION = "37f2dfc180f2de53d98bd601109c0da0dd6b0f43"
NAF_CODE_HASH = "2afa7c146823a4518b7885418f1aabf537b0d8492d07dd60a98bf34333b21e47"
NAF_CODE = PIXAL_HOME / "source" / NAF_REVISION
NAF_WEIGHTS = PIXAL_HOME / "weights" / "naf_release.pth"
NAF_HASH = "c096c1ab2217a5c3ac136365f721685e2201379cb69d509cfb0261183847c98f"
NATTEN_WHEEL = "natten-0.21.0+torch270cu128-cp310-cp310-linux_x86_64.whl"
NATTEN_HASH = "da3a27f942d70bb628f8623c10cd2409de657149faf3f64b383cc270fb5edf68"
LOCALMESH_WHEELS = "https://github.com/Quentincls/localmesh-engine/releases/download/wheels-cp312-cu128"
ADA_NATTEN_WHEELS = "https://raw.githubusercontent.com/dreamrec/ComfyUI-Pixal3D/be0ab403558523575c6beadd1f3e62c68f17ca7a/wheels"
WINDOWS_WHEELS = (
    (LOCALMESH_WHEELS, "cumesh-1.0-cp312-cp312-win_amd64.whl",
     "125077f7cdbb3f274ed599abc17634af1aa2bdaac4f0354f91671acdf28c91b3"),
    (LOCALMESH_WHEELS, "flex_gemm-0.0.1-cp312-cp312-win_amd64.whl",
     "410efe0dddc64ce7379fdb157f1336b338e7bf9821c097de3d9b32839158869b"),
    (LOCALMESH_WHEELS, "o_voxel-0.0.1-cp312-cp312-win_amd64.whl",
     "4126de7c3578d966a0d079d7a0eefcfbaf80dc1f28482649ba390cfed121bda3"),
    (ADA_NATTEN_WHEELS, "natten-0.21.0+winsm89ptx-cp312-cp312-win_amd64.whl",
     "c6ad614e9f71830d15a8fed34f6c134c660f639996bdf14099c9460bfa2f5a7d"),
)

# (filename, byte count, content identity). Small files use their Git blob SHA-1.
PIXAL_FILES = (
    ("LICENSE", 1064, "bf34fea1ee662b1ecb649f91b3d44bd91472f61d"),
    ("NOTICE", 12527, "1661a15f81d5defa6367b4b66abdb5fa241ca232"),
    ("pipeline_mv.json", 6036, "da999abd22cf3e8708ab31c283f00b332100b913"),
    ("ckpts/ss_dec_conv3d_16l8_fp16.json", 245, "9f3affaf13ab29fe48105229da9fab72ea8de716"),
    ("ckpts/ss_dec_conv3d_16l8_fp16.safetensors", 147591972,
     "1c76d4a40519aa2d711cc263a8404105231ac26db31d946bed48b84fee79009a"),
    ("ckpts/ss_flow_img_dit_1_3B_64_bf16_mv.json", 503, "90b55ed8a6febe9b67a0b7f98bfe76f54ae44f46"),
    ("ckpts/ss_flow_img_dit_1_3B_64_bf16_mv.safetensors", 5359822584,
     "e7ce63050e317cff70ed2c6dfcc549e668cd948c47347f31985fd4996b4ce5a6"),
    ("ckpts/slat_flow_img2shape_dit_1_3B_512_bf16_mv.json", 535, "464b1fce1a9b03b3621d31660d93ece908b55a8f"),
    ("ckpts/slat_flow_img2shape_dit_1_3B_512_bf16_mv.safetensors", 5546764048,
     "043a0d7fc7ee81792fcb22f836c91f5aaf69f4fda15e25c38488db13dd7b77ec"),
    ("ckpts/slat_flow_img2shape_dit_1_3B_1024_bf16_mv.json", 535, "3628c8f5d6014a2f06d2b66162040fe84a94cbd9"),
    ("ckpts/slat_flow_img2shape_dit_1_3B_1024_bf16_mv.safetensors", 5546764048,
     "37b75c8f0f089a7e3e825dec035ac83b9c989efd14d0c8ada6a620d2be561c71"),
    ("ckpts/shape_dec_next_dc_f16c32_fp16.json", 678, "e46164e905de0e68328f5f4b1f128b8dac608d97"),
    ("ckpts/shape_dec_next_dc_f16c32_fp16.safetensors", 948490494,
     "e3b718d3e43e4f8780e9a24ac6fff231811a67e3b058e336e10fe654c911d581"),
)
DINO_FILES = (
    ("LICENSE.md", 7503, "f531b1e6b5ab2318957bbf8ad1bda9f800a23e17"),
    ("config.json", 745, "ab2a8b183fd4fd5213e9898a7f499c7c857b1a86"),
    ("model.safetensors", 1212559808, "dcb2e45127cccbf1601e5f42fef165eea275c8e5213197e8dcf3f48822718179"),
)
MODEL_ROLES = {
    "sparse_structure_decoder": "ckpts/ss_dec_conv3d_16l8_fp16",
    "sparse_structure_flow_model": "ckpts/ss_flow_img_dit_1_3B_64_bf16_mv",
    "shape_slat_flow_model_512": "ckpts/slat_flow_img2shape_dit_1_3B_512_bf16_mv",
    "shape_slat_flow_model_1024": "ckpts/slat_flow_img2shape_dit_1_3B_1024_bf16_mv",
    "shape_slat_decoder": "ckpts/shape_dec_next_dc_f16c32_fp16",
}


def configure_pixal_environment() -> None:
    PIXAL_HOME.mkdir(parents=True, exist_ok=True)
    os.environ.update(
        ATTN_BACKEND="sdpa",
        SPARSE_ATTN_BACKEND="sdpa",
        SPARSE_CONV_BACKEND="flex_gemm",
        FLEX_GEMM_AUTOTUNE_CACHE_PATH=str(PIXAL_HOME / "flex-gemm-autotune.json"),
        HF_HOME=str(PIXAL_HOME / "huggingface"),
        HF_HUB_CACHE=str(PIXAL_HOME / "huggingface" / "hub"),
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
    )


def check_pixal_assets() -> None:
    paths = [
        (PIXAL_CODE / "pixal3d" / "pipelines" / "pixal3d_mv_image_to_3d.py", None),
        (NAF_CODE / "src" / "model" / "naf.py", None),
        (PIXAL_CODE / "LICENSE", None),
        (NAF_CODE / "LICENSE", None),
        (NAF_WEIGHTS, 2664431),
    ]
    for root, manifest in ((PIXAL_MODELS, PIXAL_FILES), (DINO_MODEL, DINO_FILES)):
        paths.extend((root / name, size) for name, size, _ in manifest)
    for path, size in paths:
        if not path.is_file() or (size is not None and path.stat().st_size != size):
            raise RuntimeError(f"Отсутствует или повреждён файл Pixal3D {path.name}. Запустите {PIXAL_INSTALLER}.")
