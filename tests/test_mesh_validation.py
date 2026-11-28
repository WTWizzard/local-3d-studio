import numpy as np
import pytest
import trimesh

from src.mesh_validation import check_arrays, validate


@pytest.mark.parametrize(
    ("vertices", "faces"),
    [
        (np.empty((0, 3)), np.empty((0, 3), dtype=int)),
        (np.eye(3), np.empty((0, 3), dtype=int)),
        (np.full((3, 3), np.inf), np.array([[0, 1, 2]])),
        (np.eye(3), np.array([[0, 1, 3]])),
        (np.eye(3), np.array([[-1, 1, 2]])),
        (np.eye(3), np.array([[0.0, 1.5, 2.0]])),
    ],
)
def test_rejects_invalid_arrays(vertices, faces):
    with pytest.raises(ValueError):
        check_arrays(vertices, faces)


def test_closed_and_open_surfaces():
    mesh = trimesh.creation.box()
    closed = validate(mesh)
    assert closed.watertight and closed.winding
    assert closed.components == 1
    assert closed.volume == pytest.approx(1)
    mesh.update_faces(np.arange(len(mesh.faces)) != 0)
    open_mesh = validate(mesh)
    assert not open_mesh.watertight
    assert open_mesh.volume is None
    assert open_mesh.warnings


def test_winding_warning_and_negative_volume():
    mesh = trimesh.creation.box()
    mesh.invert()
    negative = validate(mesh)
    assert negative.volume < 0 and negative.warnings
    faces = mesh.faces.copy()
    faces[0] = faces[0][::-1]
    mesh.faces = faces
    mismatched = validate(mesh)
    assert not mismatched.winding
    assert mismatched.volume is None


def test_disconnected_count_detects_single_triangle_component():
    box = trimesh.creation.box()
    triangle = trimesh.Trimesh(vertices=[[2, 0, 0], [3, 0, 0], [3, 1, 0]], faces=[[0, 1, 2]], process=False)
    report = validate(trimesh.util.concatenate([box, triangle]))
    assert report.components == 2
    assert report.warnings


def test_planar_dimensions_are_invalid():
    mesh = trimesh.Trimesh(vertices=[[0, 0, 0], [1, 0, 0], [1, 1, 0]], faces=[[0, 1, 2]])
    with pytest.raises(ValueError, match="ненулевые"):
        validate(mesh)
