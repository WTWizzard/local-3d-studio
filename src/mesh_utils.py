"""Conservative geometry cleanup and export to slicer and browser coordinates."""

from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

import numpy as np
import trimesh

from .mesh_validation import Report, check_arrays, component_faces, validate
from .presets import validate_height

# Proper rotation: (X, Y, Z) in Hunyuan maps to (X, -Z, Y) on the print bed.
Y_TO_Z = np.array([
    [1, 0, 0, 0],
    [0, 0, -1, 0],
    [0, 1, 0, 0],
    [0, 0, 0, 1],
], dtype=float)
FRAGMENT_FRACTION = 0.005
HOLE_EDGE_FRACTION = 0.05


@dataclass(frozen=True)
class ProcessedMesh:
    mesh: trimesh.Trimesh
    notes: tuple[str, ...]


@dataclass(frozen=True)
class Assets:
    preview: Path
    stl: Path
    report: Report


def _discard_degenerate(mesh: trimesh.Trimesh) -> None:
    mesh.update_faces(mesh.nondegenerate_faces() & mesh.unique_faces())
    mesh.remove_unreferenced_vertices()
    check_arrays(mesh.vertices, mesh.faces)


def _remove_fragments(mesh: trimesh.Trimesh) -> int:
    components = sorted(component_faces(mesh), key=len)
    area_limit = mesh.area * FRAGMENT_FRACTION
    count_limit = len(mesh.faces) * FRAGMENT_FRACTION
    keep = np.ones(len(mesh.faces), dtype=bool)
    count = 0
    for faces in components[:-1]:
        area = mesh.area_faces[faces].sum()
        if area <= area_limit and len(faces) <= count_limit:
            keep[faces] = False
            area_limit -= area
            count_limit -= len(faces)
            count += 1
    if count:
        mesh.update_faces(keep)
        mesh.remove_unreferenced_vertices()
    return count


def _simplified(mesh: trimesh.Trimesh, target_faces: int) -> trimesh.Trimesh | None:
    original = validate(mesh)
    try:
        candidate = mesh.simplify_quadric_decimation(face_count=target_faces)
        result = validate(candidate)
    except (RuntimeError, ValueError):
        return None
    if (
        result.components != original.components
        or (original.watertight and not result.watertight)
        or (original.winding and not result.winding)
        or not np.allclose(candidate.bounds, mesh.bounds, atol=0.015 * max(mesh.extents), rtol=0)
        or (original.volume is not None and original.volume > 0 and (
            result.volume is None or not np.isclose(result.volume, original.volume, rtol=0.075, atol=0)
        ))
    ):
        return None
    return candidate


def _fill_small_holes(mesh: trimesh.Trimesh) -> int:
    before = len(mesh.faces)
    # With use_fan=False Trimesh fills triangular and quadrilateral boundaries.
    trimesh.repair.fill_holes(mesh, use_fan=False)
    if len(mesh.faces) == before:
        return 0
    triangles = mesh.triangles[before:]
    edges = triangles - np.roll(triangles, 1, axis=1)
    small = np.linalg.norm(edges, axis=2).max(axis=1) <= HOLE_EDGE_FRACTION * np.linalg.norm(mesh.extents)
    added_adjacency = mesh.face_adjacency
    groups = trimesh.graph.connected_components(
        added_adjacency[(added_adjacency >= before).all(axis=1)] - before,
        nodes=np.arange(len(small)),
    )
    for group in groups:
        small[group] = small[group].all()
    mesh.update_faces(np.concatenate([np.ones(before, dtype=bool), small]))
    _discard_degenerate(mesh)
    return len(mesh.faces) - before


def process(raw: trimesh.Trimesh, *, remove_fragments: bool, target_faces: int | None) -> ProcessedMesh:
    check_arrays(raw.vertices, raw.faces)
    mesh = trimesh.Trimesh(vertices=raw.vertices.copy(), faces=raw.faces.copy(), process=False)
    mesh.merge_vertices(digits_vertex=12)
    _discard_degenerate(mesh)
    notes = []
    if remove_fragments:
        removed = _remove_fragments(mesh)
        if removed:
            notes.append(f"Удалено мелких фрагментов: {removed} (не более 0,5% граней и площади суммарно).")
    if not mesh.is_watertight:
        filled = _fill_small_holes(mesh)
        if filled:
            notes.append(f"При закрытии малых отверстий добавлено граней: {filled}.")
    trimesh.repair.fix_winding(mesh)
    if mesh.is_watertight and len(component_faces(mesh)) == 1:
        trimesh.repair.fix_inversion(mesh, multibody=False)
    if target_faces is not None and target_faces < len(mesh.faces):
        candidate = _simplified(mesh, target_faces)
        if candidate is None:
            notes.append("Упрощение пропущено. Результат не прошёл проверку геометрии.")
        else:
            mesh = candidate
            notes.append(f"Сетка упрощена до {len(mesh.faces):,} граней.")
    mesh.apply_transform(Y_TO_Z)
    validate(mesh)
    return ProcessedMesh(mesh, tuple(notes))


def scale_to_height(mesh: trimesh.Trimesh, height_mm: float) -> trimesh.Trimesh:
    height_mm = validate_height(height_mm)
    report = validate(mesh)
    scaled = mesh.copy()
    scaled.apply_scale(height_mm / report.height)
    low, high = scaled.bounds
    scaled.apply_translation([-(low[0] + high[0]) / 2, -(low[1] + high[1]) / 2, -low[2]])
    return scaled


def save_raw(mesh: trimesh.Trimesh, directory: Path) -> Path:
    check_arrays(mesh.vertices, mesh.faces)
    directory.mkdir(parents=True, exist_ok=False)
    path = directory / "original.ply"
    path.write_bytes(trimesh.exchange.ply.export_ply(mesh, include_attributes=False))
    return path


def export_assets(mesh: trimesh.Trimesh, height_mm: float, directory: Path) -> Assets:
    scaled = scale_to_height(mesh, height_mm)
    # Both formats store float32 coordinates. Validate the geometry at that precision.
    stored = trimesh.Trimesh(vertices=scaled.vertices.astype(np.float32), faces=scaled.faces, process=False)
    report = validate(stored)
    tag = f"studio-{height_mm:g}mm-{uuid4().hex}"
    stl = directory / f"{tag}.stl"
    preview = directory / f"{tag}.glb"

    # glTF is Y-up. Exact inverse axis rotation keeps the preview upright.
    render_mesh = stored.copy()
    render_mesh.apply_transform(Y_TO_Z.T)
    render_mesh.visual = trimesh.visual.TextureVisuals(
        # Generated meshes often contain open sheets and inverted patches.
        # Backface culling would show them as holes that the STL does not have.
        material=trimesh.visual.material.PBRMaterial(
            baseColorFactor=[176, 176, 176, 255], metallicFactor=0.0, roughnessFactor=0.8,
            doubleSided=True,
        ),
    )
    preview_data = trimesh.exchange.gltf.export_glb(trimesh.Scene(render_mesh), include_normals=True)
    stl_data = trimesh.exchange.stl.export_stl(stored)
    created = []
    try:
        for path, data in ((preview, preview_data), (stl, stl_data)):
            with path.open("xb") as stream:
                created.append(path)
                stream.write(data)
    except OSError:
        for path in created:
            path.unlink(missing_ok=True)
        raise
    return Assets(preview, stl, report)
