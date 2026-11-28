from pathlib import Path

import pytest
from PIL import Image

from src.image_utils import collect_views, load_reference, prepare_views


@pytest.mark.parametrize("extension", ["png", "jpg", "JPEG", "webp"])
def test_supported_formats(tmp_path, extension):
    path = tmp_path / f"image.{extension}"
    Image.new("RGB", (16, 24), "#ff8041").save(path)
    image = load_reference(path)
    assert image.mode == "RGBA"
    assert image.size == (16, 24)


def test_exif_orientation(tmp_path):
    path = tmp_path / "camera.jpg"
    image = Image.new("RGB", (16, 32))
    exif = image.getexif()
    exif[274] = 6
    image.save(path, exif=exif)
    assert load_reference(path).size == (32, 16)


@pytest.mark.parametrize("name", ["corrupt.png", "unsupported.gif", "missing.webp"])
def test_invalid_images(tmp_path, name):
    if not name.startswith("missing"):
        (tmp_path / name).write_bytes(b"broken")
    with pytest.raises(ValueError):
        load_reference(tmp_path / name)


def test_rejects_mislabeled_image(tmp_path):
    path = tmp_path / "wrong.jpg"
    Image.new("RGB", (20, 20)).save(path, format="PNG")
    with pytest.raises(ValueError, match="формат|Формат"):
        load_reference(path)


def test_missing_and_unknown_views():
    with pytest.raises(ValueError, match="хотя бы одно"):
        collect_views({"front": None})
    with pytest.raises(ValueError, match="ракурс"):
        collect_views({"side": Path("x.png")})


def test_partial_views_preserve_camera_and_existing_alpha(tmp_path):
    front = tmp_path / "front.png"
    back = tmp_path / "back.png"
    image = Image.new("RGBA", (24, 24), (10, 20, 30, 255))
    image.putpixel((0, 0), (0, 0, 0, 0))
    image.save(front)
    Image.new("RGB", (24, 24), "red").save(back)
    segmented = []

    def remove_background(image):
        segmented.append(image.getpixel((0, 0)))
        return image

    views = prepare_views({"right": back, "back": None, "left": front}, remove_background)
    assert tuple(views) == ("left", "right")
    assert views["left"].getpixel((0, 0))[3] == 0
    assert segmented == [(255, 0, 0)]


def test_rejects_empty_mask_and_labels_affected_view(tmp_path):
    path = tmp_path / "empty.png"
    Image.new("RGBA", (20, 20)).save(path)
    with pytest.raises(ValueError, match="Сзади"):
        prepare_views({"back": path})


def test_rejects_over_limit_before_decoding(tmp_path, monkeypatch):
    path = tmp_path / "image.png"
    Image.new("RGB", (32, 32)).save(path)
    monkeypatch.setattr("src.image_utils.MAX_PIXELS", 100)
    with pytest.raises(ValueError, match="разрешение"):
        load_reference(path)
