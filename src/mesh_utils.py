"""Conservative geometry cleanup and export to slicer and browser coordinates."""

from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

import numpy as np
import trimesh
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from skimage.measure import marching_cubes

from .mesh_validation import Report, check_arrays, component_faces, validate
from .presets import validate_height, validate_wall

# Proper rotation: (X, Y, Z) in Hunyuan maps to (X, -Z, Y) on the print bed.
Y_TO_Z = np.array([
    [1, 0, 0, 0],
    [0, 0, -1, 0],
    [0, 1, 0, 0],
    [0, 0, 0, 1],
], dtype=float)
FRAGMENT_FRACTION = 0.005
HOLE_EDGE_FRACTION = 0.05
# A 384-voxel longest side keeps the solid rebuild under about 1 GiB of RAM.
SOLID_GRID = 384
SOLID_SLAB = 48
SOLID_POINTS = 2_000_000
# Quadric decimation pinches the thin walls of rebuilt solids together, so
# only their browser preview is decimated.
PREVIEW_FACES = 400_000


@dataclass(frozen=True)
class ProcessedMesh:
    mesh: trimesh.Trimesh
    notes: tuple[str, ...]


@dataclass(frozen=True)
class Assets:
    preview: Path
    stl: Path
    report: Report
    wall_mm: float | None = None
    notes: tuple[str, ...] = ()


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


def _fix_winding(mesh: trimesh.Trimesh) -> None:
    # Trimesh's breadth-first repair takes minutes on million-face meshes.
    # Each face instead gets two graph nodes, one per orientation, linked across
    # every manifold edge so that linked nodes agree. Faces whose flipped node
    # shares a component with the first face of their body are reversed.
    if mesh.is_winding_consistent:
        return
    count = len(mesh.faces)
    pairs = trimesh.grouping.group_rows(mesh.edges_sorted, require_count=2)
    if not len(pairs):
        return
    first, second = pairs[:, 0] // 3, pairs[:, 1] // 3
    same = (mesh.edges[pairs[:, 0], 0] == mesh.edges[pairs[:, 1], 0]).astype(int)
    rows = np.concatenate([first, first + count])
    columns = np.concatenate([second + count * same, second + count * (1 - same)])
    links = coo_matrix((np.ones(len(rows), dtype=np.int8), (rows, columns)), shape=(2 * count, 2 * count))
    _, labels = connected_components(links, directed=False)
    _, bodies = connected_components(
        coo_matrix((np.ones(len(first), dtype=np.int8), (first, second)), shape=(count, count)), directed=False,
    )
    roots = np.full(bodies.max() + 1, count)
    np.minimum.at(roots, bodies, np.arange(count))
    kept = labels[roots][bodies]
    # Both nodes share the root's component only on non-orientable patches.
    flip = (labels[count:] == kept) & (labels[:count] != kept)
    if flip.any():
        faces = mesh.faces.copy()
        faces[flip] = faces[flip, ::-1]
        mesh.faces = faces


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
    _fix_winding(mesh)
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


def _mark_surface(empty: np.ndarray, triangles: np.ndarray) -> None:
    # Barycentric lattices spaced at most one voxel apart leave no gaps
    # between the marked voxels of a triangle.
    lengths = np.linalg.norm(triangles - np.roll(triangles, 1, axis=1), axis=2).max(axis=1)
    divisions = np.maximum(np.ceil(lengths), 1).astype(int)
    for count in np.unique(divisions):
        i, j = np.triu_indices(count + 1)
        weights = np.stack([count - j, j - i, i], axis=1) / count
        selected = triangles[divisions == count]
        batch = max(1, SOLID_POINTS // len(weights))
        for start in range(0, len(selected), batch):
            points = np.einsum("kc,tcd->tkd", weights, selected[start:start + batch]).reshape(-1, 3)
            empty[tuple(np.rint(points).astype(np.intp).T)] = False


def _surface_distance(mesh: trimesh.Trimesh, pitch: float, reach: int) -> tuple[np.ndarray, np.ndarray]:
    origin = mesh.bounds[0] - (reach + 1) * pitch
    shape = np.ceil((mesh.bounds[1] - origin) / pitch).astype(int) + reach + 2
    empty = np.ones(shape, dtype=bool)
    _mark_surface(empty, (mesh.triangles - origin) / pitch)
    # Distances beyond the reach are clipped, so slabs that overlap by the reach
    # give exact results while bounding the transform's index arrays.
    distance = np.empty(shape, dtype=np.float32)
    for start in range(0, shape[2], SOLID_SLAB):
        low, high = max(start - reach, 0), min(start + SOLID_SLAB + reach, shape[2])
        slab = ndimage.distance_transform_edt(empty[:, :, low:high])
        distance[:, :, start:start + SOLID_SLAB] = slab[:, :, start - low:start - low + SOLID_SLAB]
    np.minimum(distance, reach, out=distance)
    return distance, origin


def solidify(mesh: trimesh.Trimesh, wall_mm: float) -> tuple[trimesh.Trimesh, tuple[str, ...]]:
    """Rebuild any surface as closed solids with at least the given wall thickness."""
    check_arrays(mesh.vertices, mesh.faces)
    pitch = float(mesh.extents.max()) / SOLID_GRID
    radius = max(wall_mm / 2, pitch)
    reach = int(np.ceil(radius / pitch)) + 2
    distance, origin = _surface_distance(mesh, pitch, reach)
    # The field is positive within the radius of the surface. Enclosed cavities
    # become solid, while openings wider than the wall stay open.
    field = radius - distance * pitch
    del distance
    shell = field >= 0
    field[ndimage.binary_fill_holes(shell) & ~shell] = radius
    del shell
    field = ndimage.gaussian_filter(field, 0.75, output=np.float32)
    vertices, faces, _, _ = marching_cubes(field, 0.0, spacing=(pitch,) * 3)
    del field
    solid = trimesh.Trimesh(vertices=vertices + origin, faces=faces[:, ::-1], process=False)
    # Marching cubes emits slivers where the field crosses zero at a grid point.
    solid.merge_vertices(digits_vertex=int(np.ceil(-np.log10(pitch * 1e-3))))
    _discard_degenerate(solid)
    notes = [f"Сетка перестроена в замкнутое тело. Шаг перестроения {pitch:.2f} мм, более мелкие детали сглажены."]
    if radius > wall_mm / 2:
        notes.append(f"Для такого размера минимальная стенка увеличена до {2 * radius:.2f} мм.")
    return solid, tuple(notes)


def save_raw(mesh: trimesh.Trimesh, directory: Path) -> Path:
    check_arrays(mesh.vertices, mesh.faces)
    directory.mkdir(parents=True, exist_ok=False)
    path = directory / "original.ply"
    path.write_bytes(trimesh.exchange.ply.export_ply(mesh, include_attributes=False))
    return path


def export_assets(
    mesh: trimesh.Trimesh, height_mm: float, directory: Path, wall_mm: float | None = None,
) -> Assets:
    height_mm = validate_height(height_mm)
    notes = ()
    if wall_mm is None:
        scaled = scale_to_height(mesh, height_mm)
    else:
        wall_mm = validate_wall(wall_mm, height_mm)
        # The wall adds about its thickness to the height. Scale the source down
        # first so the final rescale barely changes the wall.
        solid, notes = solidify(scale_to_height(mesh, height_mm - wall_mm), wall_mm)
        scaled = scale_to_height(solid, height_mm)
    # Both formats store float32 coordinates. Validate the geometry at that precision.
    stored = trimesh.Trimesh(vertices=scaled.vertices.astype(np.float32), faces=scaled.faces, process=False)
    report = validate(stored)
    tag = f"studio-{height_mm:g}mm-{uuid4().hex}"
    stl = directory / f"{tag}.stl"
    preview = directory / f"{tag}.glb"

    # glTF is Y-up. Exact inverse axis rotation keeps the preview upright.
    render_mesh = stored.copy()
    render_mesh.apply_transform(Y_TO_Z.T)
    if wall_mm is not None and len(render_mesh.faces) > PREVIEW_FACES:
        render_mesh = render_mesh.simplify_quadric_decimation(face_count=PREVIEW_FACES)
        notes += (f"Просмотр упрощён до {PREVIEW_FACES:,} граней. STL содержит все грани.".replace(",", " "),)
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
    return Assets(preview, stl, report, wall_mm, notes)
