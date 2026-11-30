"""Geometry-only adapter for the pinned Pixal3D multi-view weights."""

import logging
import sys
from contextlib import contextmanager
from importlib import import_module
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

from .diagnostics import check_cuda
from .generator import GenerationError, InferenceResult, OutOfMemory
from .pixal_assets import (
    DINO_MODEL,
    MODEL_ROLES,
    NAF_CODE,
    NAF_WEIGHTS,
    PIXAL_CODE,
    PIXAL_MODELS,
    check_pixal_assets,
)
from .pixal_views import CAMERA_FOV, camera_pose, foreground_fraction, frame_reference, named_views
from .presets import Settings

log = logging.getLogger(__name__)
MAX_DETAIL_TOKENS = 49_152
OOM = "Pixal3D не хватило видеопамяти. Выберите «Быстро · 512» или уменьшите число ракурсов."


def geometry_roles(config: dict) -> dict[str, str]:
    roles = {name: config["models"].get(name) for name in MODEL_ROLES}
    if roles != MODEL_ROLES:
        raise RuntimeError("Конфигурация Pixal3D не соответствует закреплённой версии. Повторите установку.")
    return MODEL_ROLES.copy()


def configure_sources() -> None:
    path = str(PIXAL_CODE)
    if path not in sys.path:
        sys.path.insert(0, path)
    # NAF uses absolute imports from its own src.layers. Make only its pinned
    # local package directory available alongside the application's src package.
    package = import_module("src")
    path = str(NAF_CODE / "src")
    if path not in package.__path__:
        package.__path__.append(path)


def load_naf():
    import torch

    from src.model.naf import NAF

    naf = NAF()
    naf.load_state_dict(torch.load(NAF_WEIGHTS, map_location="cpu", weights_only=True))
    return naf.eval().requires_grad_(False)


def _view_bundle(views: dict[str, Image.Image], resolution: int) -> dict:
    import torch

    names = named_views(views)
    poses = torch.from_numpy(np.stack([camera_pose(name) for name in names]))[None]
    sizes = (512,) if resolution == 512 else (512, 1024)
    reference_fraction = max(foreground_fraction(views[name]) for name in names)
    return {
        "images": {
            size: torch.from_numpy(np.stack([
                frame_reference(views[name], size, reference_fraction=reference_fraction) for name in names
            ]))[None]
            for size in sizes
        },
        "transform_matrix": poses,
        "camera_angle_x": torch.full((1, len(names)), CAMERA_FOV),
        "camera_distance": torch.linalg.vector_norm(poses[:, :, :3, 3], dim=-1),
        "mesh_scale": 1.0,
    }


class PixalBackend:
    def __init__(self) -> None:
        self.pipeline = None
        self.roots = MODEL_ROLES.copy()

    def load(self) -> None:
        import json

        import torch

        if self.pipeline is not None:
            torch.cuda.reset_peak_memory_stats()
            return
        check_pixal_assets()
        check_cuda()
        if not torch.cuda.is_bf16_supported():
            raise GenerationError("Для Pixal3D нужна видеокарта NVIDIA с поддержкой BF16.")
        torch.cuda.reset_peak_memory_stats()
        configure_sources()
        from pixal3d.pipelines import Pixal3DMVImageTo3DPipeline, samplers
        from pixal3d.trainers.flow_matching.mixins.image_conditioned_proj import (
            DinoV3ProjMultiViewFeatureExtractor,
        )

        class SequentialViewExtractor(DinoV3ProjMultiViewFeatureExtractor):
            def extract_features(self, images):
                # The upstream extractor fuses the same views. Run DINO one
                # frame at a time to bound attention activation memory.
                extract = super().extract_features
                return torch.cat([extract(image) for image in images.split(1)])

        config = json.loads((PIXAL_MODELS / "pipeline_mv.json").read_text(encoding="utf-8"))["args"]
        self.roots = geometry_roles(config)
        structure = config["sparse_structure_sampler"]
        shape = config["shape_slat_sampler"]
        if {structure["name"], shape["name"]} != {"FlowEulerGuidanceIntervalSampler"}:
            raise GenerationError("Конфигурация сэмплеров Pixal3D не соответствует закреплённой версии.")
        pipeline = Pixal3DMVImageTo3DPipeline(
            {},
            sparse_structure_sampler=samplers.FlowEulerGuidanceIntervalSampler(**structure["args"]),
            sparse_structure_sampler_params=structure["params"],
            shape_slat_sampler=samplers.FlowEulerGuidanceIntervalSampler(**shape["args"]),
            shape_slat_sampler_params=shape["params"],
            shape_slat_normalization=config["shape_slat_normalization"],
            low_vram=True,
        )
        pipeline.to(torch.device("cuda:0"))
        pipeline.image_cond_model_ss = SequentialViewExtractor(
            model_name=str(DINO_MODEL), image_size=512, grid_resolution=16,
        ).eval()
        self.pipeline = pipeline
        self._extractor = SequentialViewExtractor
        log.info("Pixal3D geometry initialized in staged offload mode")

    def _shape_extractor(self, size: int):
        import torch

        attribute = f"image_cond_model_shape_{size}"
        model = getattr(self.pipeline, attribute)
        if model is None:
            # Pretrained modules initialize temporary CPU parameters before
            # loading their weights. Keep the sampling seed stable on warm runs.
            with torch.random.fork_rng(devices=[]):
                model = self._extractor(
                    model_name=str(DINO_MODEL), image_size=size, grid_resolution=size // 16,
                    use_naf_upsample=True, naf_target_size=512,
                ).eval()
                model.model = self.pipeline.image_cond_model_ss.model
                model.naf_model = load_naf() if size == 512 else self._shape_extractor(512).naf_model
            setattr(self.pipeline, attribute, model)
        return model

    @contextmanager
    def _stage_models(self, *names):
        import torch

        from pixal3d import models

        # The weights on disk total over 17 GB. Keeping all flow models
        # resident on CPU would exceed a typical WSL2 memory allocation.
        try:
            for name in names:
                prefix = PIXAL_MODELS / self.roots[name]
                for extension in (".json", ".safetensors"):
                    if not Path(f"{prefix}{extension}").is_file():
                        raise GenerationError(f"Отсутствуют данные Pixal3D для {name}. Повторите установку.")
                with torch.random.fork_rng(devices=[]):
                    self.pipeline.models[name] = models.from_pretrained(str(prefix)).eval()
            yield
        finally:
            for name in names:
                self.pipeline.models.pop(name, None)
            torch.cuda.empty_cache()

    def _sample_shape(self, bundle, camera, coords, size: int, sampler):
        network = f"shape_slat_flow_model_{size}"
        condition = self.pipeline.get_proj_cond_shape(
            self._shape_extractor(size), bundle, coords, **camera,
        )
        with self._stage_models(network):
            return self.pipeline.sample_shape_slat(
                condition, self.pipeline.models[network], coords, sampler,
            )

    def _generate(self, views: dict[str, Image.Image], settings: Settings) -> trimesh.Trimesh:
        import torch

        resolution = settings.resolution
        torch.manual_seed(settings.seed)
        bundle = _view_bundle(views, resolution)
        camera = {
            "camera_angle_x": bundle["camera_angle_x"],
            "distance": bundle["camera_distance"],
            "mesh_scale": bundle["mesh_scale"],
        }
        sampler = {"steps": settings.steps, "guidance_strength": settings.guidance}
        pipeline = self.pipeline
        condition = pipeline.get_proj_cond_ss(bundle, **camera)
        with self._stage_models("sparse_structure_flow_model", "sparse_structure_decoder"):
            coords = pipeline.sample_sparse_structure(condition, 32, sampler_params=sampler)
        del condition
        if not coords.shape[0]:
            raise GenerationError("Pixal3D не нашёл объём объекта. Попробуйте другой снимок.")
        latent = self._sample_shape(bundle, camera, coords, 512, sampler)
        if resolution == 1024:
            with self._stage_models("shape_slat_decoder"):
                decoder = pipeline.models["shape_slat_decoder"].to(pipeline.device)
                decoder.low_vram = True
                coords = decoder.upsample(latent, upsample_times=4)
                del decoder
            grid = ((coords[:, 1:] + 0.5) / 512 * (resolution // 16 - 1)).round().int()
            coords = torch.cat([coords[:, :1], grid], dim=1).unique(dim=0)
            if not 0 < coords.shape[0] <= MAX_DETAIL_TOKENS:
                raise GenerationError("Сетка оказалась слишком сложной для режима 1024. Попробуйте «Быстро · 512».")
            del latent
            latent = self._sample_shape(bundle, camera, coords, resolution, sampler)
        with self._stage_models("shape_slat_decoder"):
            meshes, _ = pipeline.decode_shape_slat(latent, resolution)
        if not meshes or not meshes[0].faces.numel():
            raise GenerationError("Pixal3D не смог извлечь поверхность. Попробуйте другой снимок.")
        raw = meshes[0]
        return trimesh.Trimesh(
            vertices=raw.vertices.detach().cpu().numpy(), faces=raw.faces.detach().cpu().numpy(),
            process=False,
        )

    def infer(self, views: dict[str, Image.Image], settings: Settings) -> InferenceResult:
        import torch

        try:
            # The native extensions can read tensor version counters.
            with torch.inference_mode(False), torch.no_grad():
                mesh = self._generate(views, settings)
            return InferenceResult(
                mesh,
                torch.cuda.max_memory_allocated() / 1024**2,
                torch.cuda.max_memory_reserved() / 1024**2,
            )
        except torch.cuda.OutOfMemoryError:
            log.warning("Pixal3D exhausted GPU memory")
        with torch.inference_mode(False), torch.no_grad():
            for size in ("ss", "shape_512", "shape_1024"):
                extractor = getattr(self.pipeline, f"image_cond_model_{size}")
                if extractor is not None:
                    extractor.cpu()
        torch.cuda.empty_cache()
        raise OutOfMemory(OOM)
