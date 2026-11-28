"""Geometry-only adapter for the pinned Tencent Hunyuan3D 2mv pipeline."""

import gc
import logging
from dataclasses import dataclass
from typing import Protocol

import trimesh
from PIL import Image

from .config import MODEL_ROOT, MODEL_SUBFOLDER
from .diagnostics import add_upstream_to_path, check_assets, check_cuda
from .presets import Settings

log = logging.getLogger(__name__)


class GenerationError(RuntimeError):
    """Inference failed with a message suitable for the user."""


class OutOfMemory(GenerationError):
    """CUDA capacity was exceeded."""


OOM_MESSAGE = (
    "Видеопамять CUDA закончилась. Выберите «Быстро», включите экономию видеопамяти "
    "или попробуйте меньше ракурсов. Закройте другие программы, использующие GPU."
)


@dataclass(frozen=True)
class InferenceResult:
    mesh: trimesh.Trimesh
    peak_allocated_mib: float | None = None
    peak_reserved_mib: float | None = None


class GeometryBackend(Protocol):
    def load(self) -> None: ...

    def infer(self, views: dict[str, Image.Image], settings: Settings) -> InferenceResult: ...


class HunyuanBackend:
    def __init__(self) -> None:
        self.pipeline = None

    def load(self) -> None:
        import torch

        if self.pipeline is not None:
            torch.cuda.reset_peak_memory_stats(0)
            return
        device = check_cuda()
        # Include initial model loading in the cold-run peak.
        torch.cuda.reset_peak_memory_stats(0)
        check_assets()
        add_upstream_to_path()
        from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline

        log.info("Loading Hunyuan3D on %s (%.2f GiB)", device.name, device.vram_gib)
        try:
            pipeline = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
                str(MODEL_ROOT), device="cuda:0", dtype=torch.float16,
                use_safetensors=True, variant="fp16", subfolder=MODEL_SUBFOLDER,
            )
            pipeline.conditioner.eval()
            pipeline.model.eval()
            pipeline.vae.eval()
            self.pipeline = pipeline
            return
        except torch.cuda.OutOfMemoryError:
            log.warning("CUDA exhausted memory during model loading")
        self._recover_memory()
        raise OutOfMemory(OOM_MESSAGE)

    def infer(self, views: dict[str, Image.Image], settings: Settings) -> InferenceResult:
        import torch

        if self.pipeline is None:
            raise GenerationError("Сначала загрузите модель.")
        try:
            with torch.inference_mode():
                outputs = self.pipeline(
                    image=views,
                    num_inference_steps=settings.steps,
                    guidance_scale=settings.guidance,
                    generator=torch.Generator(device="cpu").manual_seed(settings.seed),
                    octree_resolution=settings.resolution,
                    num_chunks=settings.num_chunks,
                    output_type="mesh",
                    enable_pbar=False,
                )
            if not outputs or outputs[0] is None:
                raise GenerationError("Не удалось извлечь поверхность. Попробуйте другой ракурс или профиль.")
            # The upstream trimesh exporter reverses face winding and pre-processes
            # vertices. Preserve the undecimated arrays here for our own cleanup.
            raw = outputs[0]
            mesh = trimesh.Trimesh(vertices=raw.mesh_v, faces=raw.mesh_f[:, ::-1], process=False)
            return InferenceResult(
                mesh=mesh,
                peak_allocated_mib=torch.cuda.max_memory_allocated(0) / 1024**2,
                peak_reserved_mib=torch.cuda.max_memory_reserved(0) / 1024**2,
            )
        except torch.cuda.OutOfMemoryError:
            log.warning("CUDA exhausted memory during geometry generation")
        # The exception frames release their temporary tensors before empty_cache.
        self._recover_memory()
        raise OutOfMemory(OOM_MESSAGE)

    @staticmethod
    def _recover_memory() -> None:
        import torch

        gc.collect()
        torch.cuda.empty_cache()
