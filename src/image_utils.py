"""Validate image files and preserve explicitly named camera views."""

import hashlib
import warnings
from collections.abc import Callable, Mapping
from pathlib import Path

from PIL import Image, ImageOps

from .config import MAX_FILE_MB, MAX_IMAGE_SIDE, MAX_PIXELS, VIEWS

FORMATS = {".png": "PNG", ".jpg": "JPEG", ".jpeg": "JPEG", ".webp": "WEBP"}
VIEW_LABELS = {"front": "Спереди", "back": "Сзади", "left": "Слева", "right": "Справа"}


def collect_views(images: Mapping[str, str | Path | None]) -> dict[str, str | Path]:
    if images.keys() - set(VIEWS):
        raise ValueError("Обнаружен неизвестный ракурс.")
    selected = {name: images[name] for name in VIEWS if images.get(name) is not None}
    if not selected:
        raise ValueError("Добавьте хотя бы одно изображение.")
    return selected


def load_reference(path: str | Path) -> Image.Image:
    path = Path(path)
    expected = FORMATS.get(path.suffix.lower())
    if expected is None:
        raise ValueError("Поддерживаются PNG, JPG, JPEG и WEBP.")
    try:
        if path.stat().st_size > MAX_FILE_MB * 1024**2:
            raise ValueError(f"Максимальный размер файла — {MAX_FILE_MB} МБ.")
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(path) as source:
                if source.format != expected:
                    raise ValueError("Формат изображения не соответствует расширению файла.")
                if source.width * source.height > MAX_PIXELS:
                    raise ValueError("Максимальное разрешение изображения — 25 мегапикселей.")
                if getattr(source, "is_animated", False):
                    raise ValueError("Выберите статичное изображение.")
                image = ImageOps.exif_transpose(source).convert("RGBA")
                image.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE), Image.Resampling.LANCZOS)
    except (OSError, SyntaxError, Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise ValueError("Не удалось прочитать изображение. Попробуйте сохранить его заново.") from exc
    return image


def prepare_views(
    files: Mapping[str, str | Path | None],
    segment: Callable[[Image.Image], Image.Image] | None = None,
) -> dict[str, Image.Image]:
    images = {}
    for view, path in collect_views(files).items():
        try:
            image = load_reference(path)
            # A supplied transparency mask takes precedence over automatic segmentation.
            if segment is not None and image.getchannel("A").getextrema() == (255, 255):
                image = segment(image.convert("RGB")).convert("RGBA")
            bbox = image.getchannel("A").getbbox()
            if bbox is None or min(bbox[2] - bbox[0], bbox[3] - bbox[1]) < 5:
                raise ValueError("Видимый объект слишком мал. Проверьте изображение и удаление фона.")
            images[view] = image
        except ValueError as exc:
            raise ValueError(f"{VIEW_LABELS[view]}: {exc}") from exc
    return images


class BackgroundRemover:
    """Keep one U²-Net model on CPU and load it only when needed."""

    def __init__(self) -> None:
        self.session = None

    def __call__(self, image: Image.Image) -> Image.Image:
        from rembg import new_session, remove

        from .config import BACKGROUND_HASH, BACKGROUND_MODEL

        if self.session is None:
            if (
                not BACKGROUND_MODEL.is_file()
                or hashlib.sha256(BACKGROUND_MODEL.read_bytes()).hexdigest() != BACKGROUND_HASH
            ):
                raise ValueError("Модель удаления фона отсутствует или повреждена. Запустите install.bat.")
            self.session = new_session("u2netp", providers=["CPUExecutionProvider"])
        return remove(image, session=self.session)
