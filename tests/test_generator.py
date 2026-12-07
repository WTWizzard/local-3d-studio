import sys
from contextlib import nullcontext
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import trimesh
from PIL import Image

from src.generator import HunyuanBackend, InferenceResult, OutOfMemory
from src.presets import Settings
from src.studio import Generation, Studio


def test_end_to_end_mock_backend_with_partial_views_and_reuse(tmp_path):
    backend = Mock()
    backend.infer.return_value = InferenceResult(trimesh.creation.box(extents=(2, 4, 3)), 512, 1024)
    studio = Studio(backend, tmp_path)
    file = tmp_path / "upload.png"
    Image.new("RGB", (24, 24), "blue").save(file)
    settings = Settings.build("fast", seed=123)
    first = list(studio.generate(
        {"back": file}, settings, 100, remove_background=False, remove_fragments=False,
    ))
    second = list(studio.generate(
        {"front": file, "left": file, "right": file}, settings, 50,
        remove_background=False, remove_fragments=False,
    ))
    assert len(first) == len(second) == 6
    for run, height in ((first, 100), (second, 50)):
        assert all(isinstance(stage, str) for stage in run[:-1])
        result = run[-1]
        assert isinstance(result, Generation)
        assert result.seed == 123
        assert result.raw.is_file() and result.assets.stl.is_file() and result.assets.preview.is_file()
        assert result.assets.report.height == height
        assert result.peak_allocated_mib == 512
    assert tuple(backend.infer.call_args_list[0].args[0]) == ("back",)
    assert tuple(backend.infer.call_args_list[1].args[0]) == ("front", "left", "right")
    assert backend.infer.call_args.args[1] == settings


def test_missing_reference_does_not_load_model(tmp_path):
    backend = Mock()
    studio = Studio(backend, tmp_path)
    with pytest.raises(ValueError):
        list(studio.generate({}, Settings.build("fast"), 100, remove_background=False, remove_fragments=False))
    backend.load.assert_not_called()


def test_invalid_wall_is_rejected_before_inference(tmp_path):
    backend = Mock()
    file = tmp_path / "upload.png"
    Image.new("RGB", (24, 24), "blue").save(file)
    with pytest.raises(ValueError, match="стенки"):
        list(Studio(backend, tmp_path).generate(
            {"front": file}, Settings.build("fast"), 100,
            remove_background=False, remove_fragments=False, wall_mm=50,
        ))
    backend.load.assert_not_called()


def test_adapter_reuses_pipeline_and_cuda_oom_is_recoverable(monkeypatch):
    class FakeCudaOom(RuntimeError):
        pass

    torch = ModuleType("torch")
    torch.cuda = SimpleNamespace(
        OutOfMemoryError=FakeCudaOom, empty_cache=Mock(), reset_peak_memory_stats=Mock(),
        max_memory_allocated=lambda _: 1024**2, max_memory_reserved=lambda _: 2 * 1024**2,
    )
    torch.inference_mode = nullcontext
    torch.float16 = object()
    rng = Mock()
    rng.manual_seed.return_value = rng
    torch.Generator = Mock(return_value=rng)
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setattr("src.generator.check_cuda", lambda: SimpleNamespace(name="Mock GPU", vram_gib=12))
    monkeypatch.setattr("src.generator.check_assets", Mock())
    monkeypatch.setattr("src.generator.add_upstream_to_path", Mock())

    mesh = trimesh.creation.box()
    raw = SimpleNamespace(mesh_v=mesh.vertices, mesh_f=mesh.faces[:, ::-1])
    pipeline = Mock(side_effect=[FakeCudaOom(), [raw]])
    api = ModuleType("hy3dgen.shapegen")
    api.Hunyuan3DDiTFlowMatchingPipeline = SimpleNamespace(from_pretrained=Mock(return_value=pipeline))
    monkeypatch.setitem(sys.modules, "hy3dgen.shapegen", api)

    adapter = HunyuanBackend()
    settings = Settings.build("fast", seed=456)
    views = {"left": Image.new("RGBA", (16, 16))}
    adapter.load()
    with pytest.raises(OutOfMemory, match="Быстро"):
        adapter.infer(views, settings)
    adapter.load()
    result = adapter.infer(views, settings)
    api.Hunyuan3DDiTFlowMatchingPipeline.from_pretrained.assert_called_once()
    assert api.Hunyuan3DDiTFlowMatchingPipeline.from_pretrained.call_args.kwargs["subfolder"] == "hunyuan3d-dit-v2-mv"
    assert pipeline.call_args.kwargs == {
        "image": views, "num_inference_steps": 24, "guidance_scale": 5.0,
        "generator": rng, "octree_resolution": 128, "num_chunks": 4000,
        "output_type": "mesh", "enable_pbar": False,
    }
    rng.manual_seed.assert_called_with(456)
    torch.cuda.empty_cache.assert_called_once()
    assert result.mesh.is_volume
    assert (result.peak_allocated_mib, result.peak_reserved_mib) == (1, 2)
