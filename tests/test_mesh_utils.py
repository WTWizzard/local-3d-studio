import struct

import numpy as np
import pytest
import trimesh

from src import mesh_utils
from src.mesh_utils import export_assets, process, save_raw, scale_to_height, solidify
from src.mesh_validation import validate


@pytest.fixture
def coarse_grid(monkeypatch):
    monkeypatch.setattr(mesh_utils, "SOLID_GRID", 96)


def prepare(mesh, *, remove_fragments=False, target_faces=None):
    return process(mesh, remove_fragments=remove_fragments, target_faces=target_faces)


def test_cleanup_preserves_original_and_repairs_inverted_shell():
    box = trimesh.creation.box(extents=(2, 5, 3))
    box.invert()
    vertices = np.vstack([box.vertices, box.vertices[0], [42, 42, 42]])
    faces = np.vstack([box.faces, [8 if k == 0 else k for k in box.faces[0]], [8, 0, 1]])
    raw = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    cleaned = prepare(raw).mesh
    assert len(cleaned.vertices) == 8
    assert len(cleaned.faces) == 12
    assert cleaned.is_volume
    assert np.array_equal(raw.vertices, vertices)
    assert np.array_equal(raw.faces, faces)


def scrambled(mesh, seed=0):
    faces = mesh.faces.copy()
    flip = np.random.default_rng(seed).random(len(faces)) < 0.3
    faces[flip] = faces[flip, ::-1]
    return trimesh.Trimesh(vertices=mesh.vertices, faces=faces, process=False)


@pytest.mark.parametrize("closed", [True, False])
def test_winding_repair_matches_trimesh_on_every_body(closed):
    bodies = [trimesh.creation.icosphere(subdivisions=3), trimesh.creation.box().apply_translation([3, 0, 0])]
    raw = scrambled(trimesh.util.concatenate(bodies))
    if not closed:
        raw.update_faces(raw.triangles_center[:, 2] > -0.2)
    ours, reference = raw.copy(), raw.copy()
    mesh_utils._fix_winding(ours)
    trimesh.repair.fix_winding(reference)
    assert ours.is_winding_consistent
    same = (ours.faces == reference.faces).all(axis=1)
    labels = trimesh.graph.connected_component_labels(ours.face_adjacency, node_count=len(ours.faces))
    for body in np.unique(labels):
        assert same[labels == body].all() or not same[labels == body].any()


def test_winding_repair_leaves_non_orientable_strip_intact():
    angles = np.linspace(0, 2 * np.pi, 41)[:-1]
    ring = np.stack([np.cos(angles), np.sin(angles), np.zeros_like(angles)], axis=1)
    offset = 0.2 * np.stack([np.cos(angles / 2) * np.cos(angles), np.cos(angles / 2) * np.sin(angles),
                             np.sin(angles / 2)], axis=1)
    vertices = np.vstack([ring + offset, ring - offset])
    n = len(angles)
    faces = []
    for i in range(n - 1):
        faces += [[i, i + 1, n + i], [i + 1, n + i + 1, n + i]]
    faces += [[n - 1, n, 2 * n - 1], [n, 0, 2 * n - 1]]
    mobius = scrambled(trimesh.Trimesh(vertices=vertices, faces=faces, process=False))
    before = mobius.faces.copy()
    mesh_utils._fix_winding(mobius)
    assert mobius.faces.shape == before.shape


def test_process_repairs_scrambled_winding_and_orientation():
    cleaned = prepare(scrambled(trimesh.creation.icosphere(subdivisions=4))).mesh
    assert cleaned.is_volume and cleaned.volume > 0


def test_rejects_all_degenerate_mesh():
    raw = trimesh.Trimesh(vertices=np.eye(3), faces=[[0, 0, 0]], process=False)
    with pytest.raises(ValueError):
        prepare(raw)


def test_repairs_small_hole_and_preserves_large_opening():
    sphere = trimesh.creation.icosphere(subdivisions=4)
    sphere.update_faces(np.arange(len(sphere.faces)) != 0)
    fixed = prepare(sphere)
    assert fixed.mesh.is_watertight
    assert fixed.notes
    cube = trimesh.creation.box()
    cube.update_faces(np.arange(len(cube.faces)) != 0)
    assert not prepare(cube).mesh.is_watertight


def test_fragments_are_opt_in_and_significant_shells_are_retained():
    main = trimesh.creation.icosphere(subdivisions=3)
    substantial = main.copy()
    substantial.apply_translation([4, 0, 0])
    small = trimesh.creation.box(extents=[0.01] * 3)
    small.apply_translation([-3, 0, 0])
    raw = trimesh.util.concatenate([main, substantial, small])
    assert validate(prepare(raw).mesh).components == 3
    filtered = prepare(raw, remove_fragments=True)
    assert validate(filtered.mesh).components == 2
    assert filtered.notes


def test_optional_simplification_preserves_watertight_sphere():
    sphere = trimesh.creation.icosphere(subdivisions=3)
    reduced = prepare(sphere, target_faces=500)
    assert len(reduced.mesh.faces) <= 500
    assert reduced.mesh.is_volume


def test_y_up_rotation_aspect_ratio_center_and_build_plane():
    source = trimesh.creation.box(extents=(2, 5, 3))
    source.apply_translation([4, -3, 5])
    clean = prepare(source).mesh
    scaled = scale_to_height(clean, 100)
    assert scaled.extents == pytest.approx([40, 60, 100])
    assert scaled.bounds[0] == pytest.approx([-20, -30, 0])
    assert scaled.bounds[1] == pytest.approx([20, 30, 100])
    assert clean.extents == pytest.approx([2, 3, 5])


def test_binary_stl_preview_roundtrip_and_unique_filenames(tmp_path):
    box = trimesh.creation.box(extents=(2, 5, 3))
    original = save_raw(box, tmp_path / "generation")
    raw = trimesh.load_mesh(original)
    assert raw.extents == pytest.approx([2, 5, 3])

    clean = prepare(box).mesh
    first = export_assets(clean, 125, original.parent)
    second = export_assets(clean, 50, original.parent)
    repeat = export_assets(clean, 125, original.parent)
    assert len({first.stl, second.stl, repeat.stl}) == 3
    assert len({first.preview, second.preview, repeat.preview}) == 3
    binary = first.stl.read_bytes()
    count = struct.unpack_from("<I", binary, 80)[0]
    assert count == 12 and len(binary) == 84 + 50 * count
    stl = trimesh.load_mesh(first.stl)
    report = validate(stl)
    assert report.watertight and report.winding and report.components == 1
    assert (report.width, report.height, report.depth) == pytest.approx([50, 125, 75])
    assert validate(trimesh.load_mesh(second.stl)).height == pytest.approx(50)
    preview = trimesh.load_scene(first.preview).to_mesh()
    assert preview.extents == pytest.approx([50, 125, 75])
    assert preview.bounds[0, 1] == pytest.approx(0)
    material = trimesh.load_scene(first.preview).geometry.popitem()[1].visual.material
    assert material.doubleSided


def hemisphere(radius=50):
    sphere = trimesh.creation.icosphere(subdivisions=4, radius=radius)
    sphere.update_faces(sphere.triangles_center[:, 2] > 0)
    sphere.remove_unreferenced_vertices()
    return sphere


def test_solidify_gives_open_sheet_the_requested_wall(coarse_grid):
    solid, notes = solidify(hemisphere(), 4)
    report = validate(solid)
    assert report.watertight and report.winding and report.components == 1
    # Shell volume is area times thickness plus the rounded rim.
    assert report.volume == pytest.approx(2 * np.pi * 50**2 * 4, rel=0.15)
    assert notes


def test_solidify_fills_closed_surfaces_and_bridges_small_holes(coarse_grid):
    sphere = trimesh.creation.icosphere(subdivisions=4, radius=50)
    sphere.update_faces(np.arange(len(sphere.faces)) % 50 != 0)
    solid, _ = solidify(sphere, 4)
    report = validate(solid)
    assert report.watertight and report.components == 1
    assert report.volume == pytest.approx(4 / 3 * np.pi * 52**3, rel=0.05)


def test_solidify_reports_wall_raised_to_grid_pitch(coarse_grid):
    _, notes = solidify(hemisphere(), 0.4)
    assert any("увеличена" in note for note in notes)


def test_solidify_slabs_match_a_single_distance_transform(coarse_grid, monkeypatch):
    whole, _ = solidify(hemisphere(), 4)
    monkeypatch.setattr(mesh_utils, "SOLID_SLAB", 7)
    sliced, _ = solidify(hemisphere(), 4)
    assert np.array_equal(whole.faces, sliced.faces)
    assert np.allclose(whole.vertices, sliced.vertices)


def test_solid_export_keeps_height_and_decimates_only_the_preview(tmp_path, coarse_grid, monkeypatch):
    monkeypatch.setattr(mesh_utils, "PREVIEW_FACES", 5000)
    clean = prepare(hemisphere()).mesh
    assets = export_assets(clean, 80, tmp_path, 2)
    stl = validate(trimesh.load_mesh(assets.stl))
    assert stl.watertight and stl.winding and stl.faces > 5000
    preview = trimesh.load_scene(assets.preview).to_mesh()
    assert len(preview.faces) <= 5000
    assert preview.extents == pytest.approx([stl.width, stl.height, stl.depth], rel=0.01)
    assert stl.height == pytest.approx(80)
    assert assets.wall_mm == 2 and assets.notes
    assert export_assets(clean, 80, tmp_path).wall_mm is None
    with pytest.raises(ValueError):
        export_assets(clean, 6, tmp_path, 2)
