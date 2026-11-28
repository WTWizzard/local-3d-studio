"""Preflight checks shared by the launcher, installer and GPU test."""

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

from .config import (
    BACKGROUND_MODEL,
    INSTALL_MARKER,
    LICENSE_RECORD,
    MODEL_FILES,
    MODEL_ROOT,
    TENCENT_REVISIONS,
    UPSTREAM,
)


@dataclass(frozen=True)
class CudaDevice:
    name: str
    vram_gib: float
    capability: tuple[int, int]
    torch_version: str
    cuda_version: str


def check_cuda(*, exercise: bool = False) -> CudaDevice:
    try:
        import torch
    except (ImportError, OSError) as exc:
        raise RuntimeError("PyTorch недоступен. Запустите install.bat и проверьте Visual C++ Runtime.") from exc
    if torch.version.cuda is None:
        raise RuntimeError("Установлена версия PyTorch без CUDA. Запустите install.bat.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA недоступна. Обновите драйвер NVIDIA и запустите check_gpu.bat.")
    name = torch.cuda.get_device_properties(0)
    if exercise:
        try:
            torch.ones(1, device="cuda:0").add_(1)
            torch.cuda.synchronize(0)
        except RuntimeError as exc:
            raise RuntimeError("Проверка CUDA не прошла. Обновите драйвер NVIDIA и проверьте check_gpu.bat.") from exc
    return CudaDevice(
        name.name, name.total_memory / 1024**3, (name.major, name.minor),
        torch.__version__, torch.version.cuda,
    )


def check_assets(*, require_install: bool = True) -> None:
    required = list(
        (MODEL_ROOT / name, size) for name, (size, _) in MODEL_FILES.items()
    )
    required.extend([
        (UPSTREAM / "hy3dgen" / "shapegen" / "pipelines.py", None),
        (UPSTREAM / "LICENSE", None),
        (UPSTREAM / "NOTICE", None),
        (MODEL_ROOT / "LICENSE", None),
        (MODEL_ROOT / "NOTICE", None),
        (BACKGROUND_MODEL, 4574861),
        (LICENSE_RECORD, None),
    ])
    if require_install:
        required.append((INSTALL_MARKER, None))
    for path, size in required:
        if not path.is_file() or (size is not None and path.stat().st_size != size):
            raise RuntimeError(f"Установка не завершена. Отсутствует или повреждён файл {path.name}. Запустите install.bat.")
    if not license_accepted():
        raise RuntimeError("Нужно подтвердить условия Tencent для текущей версии. Запустите install.bat.")


def license_accepted() -> bool:
    try:
        record = json.loads(LICENSE_RECORD.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(record, dict) and all(record.get(key) == value for key, value in TENCENT_REVISIONS.items())


def add_upstream_to_path() -> None:
    # Use the downloaded pinned checkout without installing texture/training dependencies.
    path = os.fspath(UPSTREAM)
    if path not in sys.path:
        sys.path.insert(0, path)


def verify_imports() -> None:
    add_upstream_to_path()
    import gradio
    import hy3dgen.shapegen
    import onnxruntime
    import pymeshlab
    import rembg

    from .config import BACKGROUND_MODEL

    if not Path(hy3dgen.shapegen.__file__).is_relative_to(UPSTREAM):
        raise RuntimeError("Unexpected Hunyuan source location.")
    if not callable(hy3dgen.shapegen.Hunyuan3DDiTFlowMatchingPipeline.from_pretrained):
        raise RuntimeError("Hunyuan geometry pipeline is unavailable.")
    if not BACKGROUND_MODEL.is_file() or "CPUExecutionProvider" not in onnxruntime.get_available_providers():
        raise RuntimeError("CPU background removal is unavailable.")
    print(f"Gradio {gradio.__version__}, ONNX Runtime {onnxruntime.__version__}")
    print(f"Geometry imports OK, including {pymeshlab.__name__} and {rembg.__name__}.")
