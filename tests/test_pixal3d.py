import hashlib
import sys
from contextlib import nullcontext
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import trimesh
from PIL import Image

from scripts.bootstrap_pixal import asset_matches, prepare_o_voxel_geometry
from src import pixal3d
from src.pixal_assets import DINO_FILES, MODEL_ROLES, PIXAL_FILES
from src.pixal_views import CAMERA_DISTANCE, camera_pose, foreground_fraction, frame_reference, named_views
from src.presets import Settings


def test_geometry_manifest_downloads_only_required_models():
    paths = {name for name, _, _ in PIXAL_FILES}
    assert paths == {"LICENSE", "NOTICE", "pipeline_mv.json"} | {
        f"{stem}{suffix}" for stem in MODEL_ROLES.values() for suffix in (".json", ".safetensors")
    }
    for name, _, identity in (*PIXAL_FILES, *DINO_FILES):
        assert len(bytes.fromhex(identity)) == (32 if name.endswith(".safetensors") else 20)


def test_file_identity_checks_git_blob_and_model_sha256(tmp_path):
    path = tmp_path / "asset"
    payload = b"test data"
    path.write_bytes(payload)
    blob = hashlib.sha1(f"blob {len(payload)}\0".encode() + payload).hexdigest()
    assert asset_matches(path, len(payload), blob)
    assert asset_matches(path, len(payload), hashlib.sha256(payload).hexdigest())
    assert not asset_matches(path, len(payload) + 1, blob)
    path.write_bytes(b"bad! data")
    assert not asset_matches(path, len(payload), blob)


@pytest.mark.parametrize("newline", [b"\r\n", b"\n"])
def test_windows_o_voxel_patch_keeps_geometry_imports(tmp_path, newline):
    init = tmp_path / "__init__.py"
    prefix = [b"from . import (", b"    convert,", b"    io,"]
    suffix = [b"    rasterize,", b"    serialize", b")", b""]
    init.write_bytes(newline.join([*prefix, b"    postprocess,", *suffix]))
    prepare_o_voxel_geometry(init)
    assert init.read_bytes() == newline.join([*prefix, *suffix])


def test_windows_o_voxel_patch_rejects_an_unexpected_initializer(tmp_path):
    init = tmp_path / "__init__.py"
    init.write_bytes(b"from . import something_else\n")
    with pytest.raises(RuntimeError, match="Unexpected O-Voxel"):
        prepare_o_voxel_geometry(init)
    assert init.read_bytes() == b"from . import something_else\n"


def test_model_config_accepts_only_the_pinned_geometry_roles():
    spec = {"models": {**MODEL_ROLES, "tex_slat_decoder": "texture"}}
    assert pixal3d.geometry_roles(spec) == MODEL_ROLES
    spec["models"]["shape_slat_decoder"] = "different"
    with pytest.raises(RuntimeError, match="Конфигурация Pixal3D"):
        pixal3d.geometry_roles(spec)


def test_camera_poses_keep_views_and_use_proper_rotations():
    expected = {"front": (0, -1, 0), "back": (0, 1, 0), "left": (1, 0, 0), "right": (-1, 0, 0)}
    for view, direction in expected.items():
        pose = camera_pose(view)
        np.testing.assert_allclose(pose[:3, 3], np.array(direction) * CAMERA_DISTANCE, rtol=1e-6)
        np.testing.assert_allclose(pose[:3, 2], direction)
        np.testing.assert_allclose(pose[:3, 1], (0, 0, 1))
        assert np.linalg.det(pose) == pytest.approx(1)
    assert named_views({"right": None, "front": None, "left": None}) == ("front", "left", "right")
    assert named_views({"back": None}) == ("back",)


def test_frame_preserves_proportions_and_alpha():
    image = Image.new("RGBA", (120, 100))
    image.paste((255, 0, 0, 255), (20, 30, 100, 50))
    framed = frame_reference(image, 100)
    assert framed.shape == (3, 100, 100)
    ys, xs = np.where(framed[0] > 0.5)
    assert (xs.max() - xs.min() + 1) == 82
    assert (ys.max() - ys.min() + 1) == 20
    assert framed[:, 0, 0].sum() == 0
    assert framed[0, 50, 50] == 1
    smaller = frame_reference(image, 100, reference_fraction=foreground_fraction(image) * 2)
    assert np.count_nonzero(smaller[0, 50]) == 41


def test_pixal_profiles_preserve_the_existing_hunyuan_defaults():
    assert Settings.build("fast", pixal=True).resolution == 512
    detail = Settings.build("balanced", resolution=192, pixal=True)
    assert (detail.resolution, detail.steps, detail.guidance) == (1024, 12, 7.5)
    assert Settings.build("balanced").resolution == 192
    with pytest.raises(ValueError):
        Settings.build("high", pixal=True)


class Tensor(np.ndarray):
    def int(self):
        return self.astype(np.int32)

    def unique(self, dim):
        return np.unique(self, axis=dim).view(Tensor)

    def numel(self):
        return self.size

    def numpy(self):
        return np.asarray(self)

    def detach(self):
        return self

    def cpu(self):
        return self


@pytest.mark.parametrize(("profile", "sizes"), [("fast", [512]), ("balanced", [512, 1024])])
def test_pixal_pipeline_loads_geometry_in_stages_and_exports_the_mesh(tmp_path, monkeypatch, profile, sizes):
    fixture = trimesh.creation.box(extents=(1, 2, 3))
    vertices = fixture.vertices.view(Tensor)
    faces = fixture.faces.view(Tensor)
    fake_torch = ModuleType("torch")
    fake_torch.manual_seed = Mock()
    fake_torch.cat = lambda matrices, dim: np.concatenate(matrices, axis=dim).view(Tensor)
    fake_torch.cuda = SimpleNamespace(empty_cache=Mock())
    fake_torch.random = SimpleNamespace(fork_rng=lambda **_: nullcontext())
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    original_coords = np.array([[0, 1, 2, 3], [0, 4, 5, 6]]).view(Tensor)
    detail_coords = np.array([[0, 32, 64, 96], [0, 128, 160, 192]]).view(Tensor)
    upstream = ModuleType("pixal3d")
    opened = []

    def load(path):
        assert "tex" not in path
        opened.append(Path(path).name)
        model = Mock()
        model.eval.return_value = model
        model.to.return_value = model
        model.upsample.return_value = detail_coords
        return model

    upstream.models = SimpleNamespace(from_pretrained=load)
    monkeypatch.setitem(sys.modules, "pixal3d", upstream)
    monkeypatch.setattr(pixal3d, "PIXAL_MODELS", tmp_path)
    for stem in MODEL_ROLES.values():
        for extension in (".json", ".safetensors"):
            path = tmp_path / (stem + extension)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()

    engine = pixal3d.PixalBackend()
    engine.pipeline = SimpleNamespace(
        models={}, device="cuda",
        get_proj_cond_ss=Mock(return_value="volume condition"),
        sample_sparse_structure=Mock(return_value=original_coords),
        get_proj_cond_shape=Mock(return_value="shape condition"),
        sample_shape_slat=Mock(return_value="shape latent"),
        decode_shape_slat=Mock(return_value=([SimpleNamespace(vertices=vertices, faces=faces)], None)),
    )
    monkeypatch.setattr(engine, "_shape_extractor", lambda size: size)
    monkeypatch.setattr(
        pixal3d, "_view_bundle", lambda views, size: {
            "camera_angle_x": [1], "camera_distance": [2], "mesh_scale": 1.0,
        },
    )
    result = engine._generate({"front": Image.new("RGBA", (1, 1))}, Settings.build(profile, seed=2, pixal=True))
    assert result.extents == pytest.approx((1, 2, 3))
    assert not engine.pipeline.models
    assert [call.args[0] for call in engine.pipeline.get_proj_cond_shape.call_args_list] == sizes
    assert engine.pipeline.decode_shape_slat.call_args.args[1] == sizes[-1]
    assert len(opened) == (4 if profile == "fast" else 6)
