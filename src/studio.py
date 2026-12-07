"""Reference-to-mesh workflow shared by Gradio and the GPU smoke test."""

import logging
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from PIL import Image

from .config import OUTPUTS
from .generator import GenerationError, GeometryBackend, HunyuanBackend
from .image_utils import BackgroundRemover, collect_views, prepare_views
from .mesh_utils import Assets, ProcessedMesh, export_assets, process, save_raw
from .mesh_worker import isolated
from .presets import Settings, validate_height, validate_wall

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Generation:
    mesh: ProcessedMesh
    assets: Assets
    raw: Path
    seed: int
    elapsed_seconds: float
    peak_allocated_mib: float | None
    peak_reserved_mib: float | None


class Studio:
    def __init__(
        self,
        backend: GeometryBackend | None = None,
        outputs: Path = OUTPUTS,
        segment: Callable[[Image.Image], Image.Image] | None = None,
    ) -> None:
        self.backend = backend if backend is not None else HunyuanBackend()
        self.outputs = outputs
        self.segment = segment if segment is not None else BackgroundRemover()

    def generate(
        self,
        files: Mapping[str, str | Path | None],
        settings: Settings,
        height_mm: float,
        *,
        remove_background: bool,
        remove_fragments: bool,
        wall_mm: float | None = None,
    ) -> Iterator[str | Generation]:
        selected = collect_views(files)
        height_mm = validate_height(height_mm)
        if wall_mm is not None:
            wall_mm = validate_wall(wall_mm, height_mm)
        started = perf_counter()
        yield "Загрузка модели…"
        self.backend.load()
        yield "Подготовка изображений…"
        views = prepare_views(selected, self.segment if remove_background else None)
        yield "Генерация геометрии…"
        result = self.backend.infer(views, settings)
        yield "Обработка и проверка сетки…"
        raw = save_raw(result.mesh, self.outputs / uuid4().hex)
        try:
            mesh = isolated(
                process, result.mesh, remove_fragments=remove_fragments, target_faces=settings.target_faces,
            )
            yield "Перестроение в замкнутое тело и подготовка STL…" if wall_mm else "Подготовка 3D-просмотра и STL…"
            assets = isolated(export_assets, mesh.mesh, height_mm, raw.parent, wall_mm)
        except (ValueError, RuntimeError, OSError) as exc:
            log.exception("Failed to process saved raw mesh at %s", raw)
            raise GenerationError(
                f"Не удалось подготовить STL. Исходная сетка сохранена в outputs/{raw.parent.name}/{raw.name}. {exc}"
            ) from exc
        elapsed = perf_counter() - started
        log.info(
            "Generated %d faces from %s in %.2f s (seed=%d, peak allocated=%s MiB, reserved=%s MiB)",
            assets.report.faces, ", ".join(views), elapsed, settings.seed,
            result.peak_allocated_mib, result.peak_reserved_mib,
        )
        yield Generation(
            mesh, assets, raw, settings.seed, elapsed, result.peak_allocated_mib, result.peak_reserved_mib,
        )
