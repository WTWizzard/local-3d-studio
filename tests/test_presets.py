import pytest

from src.presets import PRESETS, Settings, validate_height, validate_wall


def test_preset_order_and_economy_mode():
    fast, balanced, high = (Settings.build(key, seed=1) for key in PRESETS)
    assert fast.steps < balanced.steps < high.steps
    assert fast.resolution < balanced.resolution < high.resolution
    assert fast.num_chunks == balanced.num_chunks == high.num_chunks == 4000
    assert Settings.build("balanced", low_memory=False).num_chunks == 8000


def test_explicit_settings_and_random_seed():
    assert Settings.build("high", seed=0, steps=10, guidance=0, resolution=64, target_faces=1000) == Settings(
        seed=0, steps=10, guidance=0, resolution=64, num_chunks=4000, target_faces=1000,
    )
    assert 0 <= Settings.build("fast").seed < 2**32
    assert Settings.build("fast", target_faces=0).target_faces is None


@pytest.mark.parametrize(
    "overrides",
    [
        {"steps": 5.5}, {"steps": 101}, {"seed": -1}, {"seed": 2**32},
        {"resolution": 323}, {"guidance": float("nan")}, {"guidance": -2},
        {"target_faces": 50}, {"low_memory": 9},
    ],
)
def test_rejects_invalid_settings(overrides):
    with pytest.raises(ValueError):
        Settings.build("balanced", **overrides)


@pytest.mark.parametrize("height", [None, 0, 1001, True, float("inf"), "100"])
def test_rejects_invalid_height(height):
    with pytest.raises(ValueError):
        validate_height(height)


def test_wall_is_bounded_by_range_and_model_height():
    assert validate_wall(1.2, 100) == 1.2
    assert validate_wall(0.4, 1.6) == 0.4
    for wall, height in ((0.3, 100), (11, 100), (True, 100), ("1", 100), (1.0, 3)):
        with pytest.raises(ValueError):
            validate_wall(wall, height)
