"""Paths, upstream identities and local-only runtime settings."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
OUTPUTS = ROOT / "outputs"
LOGS = ROOT / "logs"
CACHE = ROOT / ".cache"
UPSTREAM_REVISION = "f8db63096c8282cb27354314d896feba5ba6ff8a"
UPSTREAM = ROOT / "vendor" / UPSTREAM_REVISION
MODEL_ID = "tencent/Hunyuan3D-2mv"
MODEL_REVISION = "3a761b539b29fe4ff64714813aa9560fd66f5de0"
TENCENT_REVISIONS = {"upstream_revision": UPSTREAM_REVISION, "model_revision": MODEL_REVISION}
MODEL_SUBFOLDER = "hunyuan3d-dit-v2-mv"
MODEL_ROOT = MODELS / MODEL_REVISION
MODEL_FILES = {
    f"{MODEL_SUBFOLDER}/config.yaml": (
        1608, "315fd5bf601d1d103130b9fda202f1bd28eda495e68ed1621bc823d5519c5e5b",
    ),
    f"{MODEL_SUBFOLDER}/model.fp16.safetensors": (
        4928151562, "d36f5881bcdc56726b73e517cd444c13c60732431622da7268145355c8d38e9c",
    ),
}
BACKGROUND_MODEL = MODELS / "rembg" / "u2netp.onnx"
BACKGROUND_HASH = "309c8469258dda742793dce0ebea8e6dd393174f89934733ecc8b14c76f4ddd8"
LICENSE_RECORD = MODELS / "license-acceptance.json"
INSTALL_MARKER = ROOT / ".venv" / "studio-installed"
HOST = "127.0.0.1"
PORT = 7860
VIEWS = ("front", "back", "left", "right")
MAX_FILE_MB = 24
MAX_PIXELS = 25_000_000
MAX_IMAGE_SIDE = 1536


def configure_environment(*, offline: bool) -> None:
    for directory in (MODELS, OUTPUTS, LOGS, CACHE):
        directory.mkdir(exist_ok=True)
    os.environ.update(
        GRADIO_ANALYTICS_ENABLED="False",
        GRADIO_TEMP_DIR=str(CACHE / "gradio"),
        HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        HF_HUB_DISABLE_XET="1",
        HF_HOME=str(CACHE / "huggingface"),
        HF_HUB_CACHE=str(CACHE / "huggingface" / "hub"),
        HF_HUB_OFFLINE="1" if offline else "0",
        TRANSFORMERS_OFFLINE="1" if offline else "0",
        U2NET_HOME=str(BACKGROUND_MODEL.parent),
    )
