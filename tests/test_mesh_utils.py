import struct

import numpy as np
import pytest
import trimesh

from src.mesh_utils import export_assets, process, save_raw, scale_to_height
from src.mesh_validation import validate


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
