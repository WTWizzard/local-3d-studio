"""Validated inference and mesh settings."""

import math
import secrets
from dataclasses import dataclass


@dataclass(frozen=True)
class Preset:
    steps: int
    guidance: float
    resolution: int
    low_memory: bool


PRESETS = {
    "fast": Preset(24, 5.0, 128, True),
    "balanced": Preset(40, 5.0, 192, True),
    "high": Preset(50, 5.0, 256, True),
}
PIXAL_PRESETS = {
    "fast": Preset(12, 7.5, 512, True),
    "balanced": Preset(12, 7.5, 1024, True),
}
SEED_MAX = 2**32 - 1


def _number(value: object, label: str, minimum: float, maximum: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} должно быть числом.")
    if not minimum <= value <= maximum or not math.isfinite(value):
        raise ValueError(f"{label} должно быть от {minimum:g} до {maximum:g}.")
    return float(value)


def _integer(value: object, label: str, minimum: int, maximum: int) -> int:
    number = _number(value, label, minimum, maximum)
    if not number.is_integer():
        raise ValueError(f"{label} должно быть целым числом.")
    return int(number)


def validate_height(value: object) -> float:
    return _number(value, "Значение высоты", 1, 1000)


def validate_wall(value: object, height_mm: float) -> float:
    wall = _number(value, "Толщина стенки", 0.4, 10)
    if wall > height_mm / 4:
        raise ValueError("Толщина стенки должна быть не больше четверти высоты модели.")
    return wall


@dataclass(frozen=True)
class Settings:
    seed: int
    steps: int
    guidance: float
    resolution: int
    num_chunks: int
    target_faces: int | None

    @classmethod
    def build(
        cls, preset: str, *, seed: int | None = None, steps: int | None = None,
        guidance: float | None = None, resolution: int | None = None,
        low_memory: bool | None = None, target_faces: int | None = None, pixal: bool = False,
    ) -> "Settings":
        profiles = PIXAL_PRESETS if pixal else PRESETS
        if preset not in profiles:
            raise ValueError("Выберите существующий профиль качества.")
        defaults = profiles[preset]
        if low_memory is not None and not isinstance(low_memory, bool):
            raise ValueError("Выберите режим расхода памяти.")
        use_low_memory = defaults.low_memory if low_memory is None else low_memory
        face_count = None if target_faces in (None, 0) else _integer(
            target_faces, "Число граней", 100, 1_000_000,
        )
        return cls(
            secrets.randbelow(SEED_MAX + 1) if seed is None else _integer(seed, "Seed", 0, SEED_MAX),
            defaults.steps if steps is None else _integer(steps, "Число шагов", 4, 100),
            defaults.guidance if guidance is None else _number(guidance, "Значение guidance", 0, 15),
            defaults.resolution if pixal or resolution is None else _integer(
                resolution, "Значение разрешения", 64, 320,
            ),
            4000 if use_low_memory else 8000,
            face_count,
        )
