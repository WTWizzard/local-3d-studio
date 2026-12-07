import os

import pytest
import trimesh

from src.mesh_utils import process
from src.mesh_worker import MeshWorkerError, isolated


def test_returns_results_and_exceptions_from_the_child():
    result = isolated(process, trimesh.creation.icosphere(), remove_fragments=False, target_faces=None)
    assert result.mesh.is_volume
    with pytest.raises(ValueError, match="Модель не содержит"):
        isolated(process, trimesh.Trimesh(), remove_fragments=False, target_faces=None)


def test_crashed_child_raises_a_recoverable_error():
    with pytest.raises(MeshWorkerError, match="оперативной памяти"):
        isolated(os._exit, 3)
    assert isolated(abs, -2) == 2
