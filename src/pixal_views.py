"""Adapt the Studio's named photos to Pixal3D's approximate camera orbit."""

from math import pi, tan

import numpy as np
from PIL import Image

from .config import VIEWS

# The object faces the camera at (0, -d, 0). Left/right refer to the
# object's own sides. The 90-degree shot is at +X in the reference orbit.
_ORBIT = {"front": (0, -1), "right": (-1, 0), "back": (0, 1), "left": (1, 0)}
CAMERA_FOV = pi / 9
FRAME_FRACTION = 0.82
CAMERA_DISTANCE = 0.5 / (FRAME_FRACTION * tan(CAMERA_FOV / 2))


def camera_pose(view: str) -> np.ndarray:
    """Blender camera-to-world transform for one upright horizontal view."""
    x, y = _ORBIT[view]
    return np.array([
        [-y, 0, x, x * CAMERA_DISTANCE],
        [x, 0, y, y * CAMERA_DISTANCE],
        [0, 1, 0, 0],
        [0, 0, 0, 1],
    ], dtype=np.float32)


def foreground_fraction(image: Image.Image) -> float:
    x0, y0, x1, y1 = image.getchannel("A").getbbox()
    return max(x1 - x0, y1 - y0) / max(image.size)


def frame_reference(image: Image.Image, size: int, *, reference_fraction: float | None = None) -> np.ndarray:
    """Center an alpha cutout and preserve proportions on a square canvas."""
    rgba = image.convert("RGBA")
    cutout = rgba.crop(rgba.getchannel("A").getbbox())
    relative = foreground_fraction(rgba) / reference_fraction if reference_fraction is not None else 1.0
    scale = size * FRAME_FRACTION * relative / max(cutout.size)
    dimensions = tuple(max(1, round(side * scale)) for side in cutout.size)
    framed = cutout.resize(dimensions, Image.Resampling.LANCZOS)
    background = Image.new("RGB", (size, size))
    background.paste(framed, ((size - framed.width) // 2, (size - framed.height) // 2), framed.getchannel("A"))
    return np.asarray(background, dtype=np.float32).transpose(2, 0, 1) / 255


def named_views(views: dict[str, Image.Image]) -> tuple[str, ...]:
    # Without a front photo, upstream takes the first supplied view as its
    # canonical reference and rotates the other cameras accordingly.
    return tuple(view for view in VIEWS if view in views)
