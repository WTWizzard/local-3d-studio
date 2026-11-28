"""Validation shared by mesh cleanup, preview and STL export."""

from dataclasses import dataclass

import numpy as np
import trimesh


def check_arrays(vertices: np.ndarray, faces: np.ndarray) -> None:
    if vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) < 3:
        raise ValueError("Модель не содержит корректных вершин.")
    if faces.ndim != 2 or faces.shape[1] != 3 or not len(faces):
        raise ValueError("Модель не содержит треугольников.")
    if not np.isfinite(vertices).all():
        raise ValueError("Координаты модели содержат NaN или бесконечность.")
    if not np.issubdtype(faces.dtype, np.integer) or faces.min() < 0 or faces.max() >= len(vertices):
        raise ValueError("Индексы граней выходят за пределы списка вершин.")


def component_faces(mesh: trimesh.Trimesh) -> list[np.ndarray]:
    return trimesh.graph.connected_components(
        mesh.face_adjacency, nodes=np.arange(len(mesh.faces)), min_len=1,
    )


@dataclass(frozen=True)
class Report:
    vertices: int
    faces: int
    width: float
    height: float
    depth: float
    watertight: bool
    winding: bool
    components: int
    volume: float | None
    warnings: tuple[str, ...]


def validate(mesh: trimesh.Trimesh) -> Report:
    check_arrays(mesh.vertices, mesh.faces)
    if not mesh.nondegenerate_faces().all():
        raise ValueError("Модель содержит вырожденные треугольники.")
    extents = mesh.extents
    if not np.isfinite(extents).all() or np.any(extents <= 0):
        raise ValueError("Модель должна иметь конечные ненулевые размеры по трём осям.")
    watertight = bool(mesh.is_watertight)
    winding = bool(mesh.is_winding_consistent)
    components = len(component_faces(mesh))
    notes = []
    if not watertight:
        notes.append("Поверхность открыта или имеет неманифолдные рёбра.")
    if not winding:
        notes.append("Ориентация соседних граней не согласована.")
    if components > 1:
        notes.append(f"Отдельных оболочек: {components}. Проверьте их в слайсере.")
    volume = float(mesh.volume) if watertight and winding else None
    if volume is not None and (not np.isfinite(volume) or volume <= 0):
        notes.append("Замкнутая поверхность не имеет положительного конечного объёма.")
    if notes:
        notes.append("При необходимости исправьте сетку в Blender, MeshLab или слайсере.")
    return Report(
        len(mesh.vertices), len(mesh.faces), float(extents[0]), float(extents[2]), float(extents[1]),
        watertight, winding, components, volume, tuple(notes),
    )
