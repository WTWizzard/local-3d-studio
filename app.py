"""Russian-first Gradio interface for local image-to-STL generation."""

import argparse
import logging
import re
from dataclasses import replace
from html import escape
from logging.handlers import RotatingFileHandler

from src.config import (
    CACHE,
    HOST,
    LOGS,
    MAX_FILE_MB,
    MODELS,
    OUTPUTS,
    PORT,
    ROOT,
    UPSTREAM,
    VIEWS,
    configure_environment,
)
from src.diagnostics import check_assets, check_cuda
from src.generator import GenerationError
from src.image_utils import VIEW_LABELS
from src.mesh_utils import export_assets
from src.mesh_worker import MeshWorkerError, isolated
from src.presets import PIXAL_PRESETS, PRESETS, Settings, validate_height, validate_wall
from src.studio import Generation, Studio

log = logging.getLogger(__name__)
BUSY_WARNING = "Профиль «Высокое» требует больше видеопамяти. При ошибке CUDA выберите «Быстро»."


def status(message: str, kind: str = "") -> str:
    return f'<div class="studio-status {kind}" role="status" aria-live="polite">{escape(message)}</div>'


def report_html(result: Generation) -> str:
    report = result.assets.report
    stats = {
        "Ширина": f"{report.width:.2f} мм",
        "Высота": f"{report.height:.2f} мм",
        "Глубина": f"{report.depth:.2f} мм",
        "Вершины": f"{report.vertices:,}".replace(",", " "),
        "Грани": f"{report.faces:,}".replace(",", " "),
        "Отдельные оболочки": str(report.components),
        "Замкнутая сетка": "Да" if report.watertight else "Нет",
        "Согласованная ориентация": "Да" if report.winding else "Нет",
        "Время генерации": f"{result.elapsed_seconds:.1f} с",
        "Seed": str(result.seed),
    }
    summary = "".join(
        f"<div><dt>{escape(name)}</dt><dd>{escape(value)}</dd></div>" for name, value in stats.items()
    )
    notes = result.mesh.notes + result.assets.notes + report.warnings
    details = ""
    if notes:
        items = "".join(f"<li>{escape(note)}</li>" for note in notes)
        details = f'<div class="studio-warnings"><strong>Проверка сетки</strong><ul>{items}</ul></div>'
    return f'<dl class="studio-stats">{summary}</dl>{details}'


def build_app(studio: Studio | None = None, *, pixal: bool = False):
    import gradio as gr

    studio = studio if studio is not None else Studio()
    presets = PIXAL_PRESETS if pixal else PRESETS
    default_preset = "fast" if pixal else "balanced"
    defaults = presets[default_preset]
    quality_choices = (
        [("Быстро · 512", "fast"), ("Детально · 1024", "balanced")] if pixal else
        [("Быстро", "fast"), ("Сбалансировано", "balanced"), ("Высокое", "high")]
    )
    warning = (
        "Режим 1024 требует больше видеопамяти. При ошибке CUDA попробуйте «Быстро · 512»."
        if pixal else BUSY_WARNING
    )

    def generate(
        front, back, left, right, preset, height, solid, wall, bg, seed, steps, guidance, resolution, low, faces,
        fragments,
    ):
        try:
            settings = Settings.build(
                preset, seed=seed, steps=steps, guidance=guidance, resolution=resolution,
                low_memory=low, target_faces=faces, pixal=pixal,
            )
            files = dict(zip(VIEWS, (front, back, left, right), strict=True))
            for stage in studio.generate(
                files, settings, height, remove_background=bg, remove_fragments=fragments,
                wall_mm=wall if solid else None,
            ):
                if isinstance(stage, str):
                    yield (
                        status(stage, "busy"), gr.update(interactive=False), gr.skip(),
                        gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.update(interactive=False),
                    )
                else:
                    yield (
                        status("Модель готова к экспорту.", "ready"), gr.update(interactive=True),
                        stage, stage.assets.preview, report_html(stage),
                        gr.update(value=stage.assets.stl, interactive=True),
                        gr.update(value=stage.raw, interactive=True), gr.update(interactive=True),
                    )
        except (ValueError, GenerationError, OSError) as exc:
            yield (
                status(str(exc), "error"), gr.update(interactive=True), gr.skip(), gr.skip(),
                gr.skip(), gr.skip(), gr.skip(), gr.update(interactive=True),
            )
        except Exception:
            log.exception("Generation failed")
            yield (
                status("Не удалось создать модель. Подробности записаны в logs/studio.log.", "error"),
                gr.update(interactive=True), gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip(),
                gr.update(interactive=True),
            )

    def resize(result, height, solid, wall):
        try:
            if result is None:
                raise ValueError("Сначала создайте модель.")
            height = validate_height(height)
            wall = validate_wall(wall, height) if solid else None
            if abs(height - result.assets.report.height) < 1e-5 and wall == result.assets.wall_mm:
                return gr.skip(), gr.skip(), gr.skip(), gr.skip(), status("Параметры уже применены.", "ready")
            assets = isolated(export_assets, result.mesh.mesh, height, result.raw.parent, wall)
            result = replace(result, assets=assets)
            return (
                result, assets.preview, report_html(result), gr.update(value=assets.stl),
                status("Параметры печати применены. STL готов к экспорту.", "ready"),
            )
        except (OSError, ValueError, MeshWorkerError) as exc:
            return gr.skip(), gr.skip(), gr.skip(), gr.skip(), status(str(exc), "error")

    def update_preset(value):
        choice = presets[value]
        return (
            choice.steps, choice.guidance, choice.resolution, choice.low_memory,
            gr.update(visible=value == ("balanced" if pixal else "high"), value=warning),
        )

    with gr.Blocks(title="Local 3D Studio", analytics_enabled=False, delete_cache=(3600, 86400)) as app:
        result_state = gr.State()
        heading = "Local 3D Studio · Pixal3D" if pixal else "Local 3D Studio"
        gr.HTML(
            f'<header id="masthead"><h1>{heading}</h1>'
            '<p>Создавайте 3D-модели по фотографиям и сохраняйте их в STL для печати.</p></header>'
        )
        with gr.Row(equal_height=False):
            with gr.Column(scale=5, min_width=340, elem_classes="studio-panel"):
                gr.HTML("<h2>Референсы</h2>")
                gr.Markdown(
                    (
                        "Добавьте 1–4 снимка одного объекта в одинаковом масштабе. "
                        "Для нескольких фото снимайте на одном уровне с шагом около 90°."
                        if pixal else
                        "Добавьте 1–4 снимка одного объекта. Подбирайте похожий свет, масштаб и фон. "
                        "Проверьте ракурс каждого снимка."
                    ),
                    elem_classes="studio-help",
                )
                references = []
                for row in (VIEWS[:2], VIEWS[2:]):
                    with gr.Row():
                        for view in row:
                            references.append(gr.Image(
                                label=VIEW_LABELS[view], type="filepath", image_mode=None,
                                sources=["upload"], height=174, min_width=110, elem_id=f"view-{view}",
                                placeholder="Перетащите сюда\nили выберите файл", buttons=["fullscreen"],
                            ))
                gr.Markdown("PNG, JPG, JPEG, WEBP · до 24 МБ на снимок", elem_classes="studio-help")
                gr.HTML("<h2>Генерация</h2>")
                with gr.Row():
                    quality = gr.Dropdown(
                        quality_choices, value=default_preset, label="Качество", min_width=145,
                    )
                    bg = gr.Checkbox(value=True, label="Удалять фон", min_width=130)
                preset_warning = gr.Markdown(warning, visible=False, elem_classes="studio-warnings")
                with gr.Accordion("Расширенные настройки", open=False):
                    with gr.Row():
                        seed = gr.Number(label="Seed", info="Пустое поле — случайное значение.", minimum=0, maximum=2**32 - 1)
                        steps = gr.Number(label="Шаги", value=defaults.steps, minimum=4, maximum=100)
                    with gr.Row():
                        guidance = gr.Number(label="Сила следования референсам", value=defaults.guidance, minimum=0, maximum=15)
                        resolution = gr.Number(
                            label="Разрешение октодерева", value=defaults.resolution,
                            minimum=64, maximum=1024 if pixal else 320, visible=not pixal,
                        )
                    low = gr.Checkbox(
                        label="Экономить видеопамять", value=defaults.low_memory,
                        info="Меньшие порции запросов к декодеру.", visible=not pixal,
                    )
                    faces = gr.Number(
                        label="Целевое число граней", value=0, minimum=0, maximum=1_000_000,
                        info="0 — оставить исходную детализацию. Минимальная цель — 100 граней.",
                    )
                    fragments = gr.Checkbox(label="Удалить мелкие отдельные фрагменты", value=False)
                generate_button = gr.Button("Создать модель", variant="primary")
                generation_status = gr.HTML(status("Добавьте изображение, чтобы начать."))
            with gr.Column(scale=6, min_width=340, elem_classes="studio-panel"):
                gr.HTML("<h2>Просмотр модели</h2>")
                preview = gr.Model3D(
                    elem_id="preview", label="3D-модель", show_label=False, height=490,
                    clear_color=(0.075, 0.09, 0.12, 1.0), camera_position=(45, 70, None), interactive=False,
                )
                gr.Markdown(
                    "Перетаскивание — поворот · Колесо — масштаб · Правая кнопка — панорамирование",
                    elem_classes="studio-help",
                )
                gr.HTML("<h2>Размеры для печати</h2>")
                with gr.Row():
                    height = gr.Number(value=100, label="Высота, мм", minimum=1, maximum=1000)
                    wall = gr.Number(value=1.2, label="Стенка, мм", minimum=0.4, maximum=10)
                    resize_button = gr.Button("Применить", interactive=False, min_width=140)
                solid = gr.Checkbox(
                    value=False, label="Замкнутое тело для печати",
                    info=(
                        "Закрывает отверстия и придаёт тонким участкам толщину стенки. "
                        "Мелкие детали сглаживаются, обработка занимает до минуты."
                    ),
                )
                info = gr.HTML('<p class="studio-help">Размеры и проверка сетки появятся после генерации.</p>')
                with gr.Row():
                    stl = gr.DownloadButton("Скачать STL", variant="primary", interactive=False, min_width=145)
                    original = gr.DownloadButton("Исходная сетка PLY", interactive=False, min_width=145)
                gr.Markdown(
                    "Откройте STL в слайсере и проверьте масштаб, стенки и слои перед печатью.",
                    elem_classes="studio-help",
                )
        gr.Markdown(
            "Независимое приложение. Tencent не участвует в его разработке, спонсировании "
            "или поддержке. Модели и энкодеры имеют отдельные лицензии.",
            elem_id="studio-license", elem_classes="studio-help",
        )
        quality.change(
            update_preset, quality, [steps, guidance, resolution, low, preset_warning],
            queue=False, api_visibility="private",
        )
        resize_button.click(
            resize, [result_state, height, solid, wall], [result_state, preview, info, stl, generation_status],
            concurrency_id="geometry", concurrency_limit=1, api_visibility="private", show_progress="minimal",
        )
        generate_button.click(
            generate, [*references, quality, height, solid, wall, bg, seed, steps, guidance, resolution, low, faces, fragments],
            [generation_status, generate_button, result_state, preview, info, stl, original, resize_button],
            concurrency_id="geometry", concurrency_limit=1, api_visibility="private", show_progress="hidden",
            trigger_mode="once",
        )
    return app.queue(default_concurrency_limit=1, max_size=3)


def launch(studio: Studio | None = None, *, inbrowser: bool = True, pixal: bool = False) -> None:
    import gradio as gr
    from gradio.routes import templates
    from jinja2 import ChoiceLoader, DictLoader

    # Gradio's standalone template includes optional embedding and font CDN tags.
    # Keep the pinned wheel untouched and strip the tags before serving the page.
    name = "frontend/index.html"
    loader = templates.env.loader
    source, _, _ = loader.get_source(templates.env, name)
    local = re.sub(r'<link\b[^>]*\bhref="https?://[^"]+"[^>]*>', "", source)
    local = re.sub(r'<script\b[^>]*\bsrc="https?://[^"]+"[^>]*>\s*</script>', "", local)
    templates.env.loader = ChoiceLoader([DictLoader({name: local}), loader])
    templates.env.cache.clear()

    # System fonts keep the app usable without a network connection.
    theme = gr.themes.Default(
        primary_hue=gr.themes.colors.orange, neutral_hue=gr.themes.colors.slate,
        font=["system-ui", "Segoe UI", "sans-serif"], font_mono=["Consolas", "monospace"],
    )
    build_app(studio, pixal=pixal).launch(
        server_name=HOST, server_port=PORT, share=False, inbrowser=inbrowser,
        root_path="", theme=theme, css_paths=ROOT / "assets" / "studio.css",
        allowed_paths=[str(OUTPUTS)], blocked_paths=[str(MODELS), str(UPSTREAM), str(LOGS), str(CACHE / "huggingface")],
        footer_links=[], max_file_size=MAX_FILE_MB * 1024**2, enable_monitoring=False,
        ssr_mode=False, mcp_server=False, strict_cors=True, state_session_capacity=4,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Launch Local 3D Studio on localhost.")
    parser.add_argument("--no-browser", action="store_true", help="Do not open the browser automatically.")
    parser.add_argument("--backend", choices=("hunyuan", "pixal3d"), default="hunyuan")
    args = parser.parse_args()
    configure_environment(offline=True)
    handler = RotatingFileHandler(LOGS / "studio.log", maxBytes=2 * 1024**2, backupCount=2, encoding="utf-8")
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s",
        handlers=[handler],
    )
    try:
        pixal = args.backend == "pixal3d"
        if pixal:
            from src.pixal3d import PixalBackend
            from src.pixal_assets import check_pixal_assets, configure_pixal_environment

            configure_pixal_environment()
            check_pixal_assets()
            studio = Studio(backend=PixalBackend())
        else:
            check_assets()
            studio = Studio()
        gpu = check_cuda(exercise=True)
        print(f"GPU: {gpu.name} | {gpu.vram_gib:.1f} GiB | PyTorch {gpu.torch_version} | CUDA {gpu.cuda_version}")
        launch(studio, inbrowser=not args.no_browser, pixal=pixal)
    except (OSError, RuntimeError) as exc:
        log.exception("Startup failed")
        print(f"Ошибка запуска: {exc}")
        print(f"Адрес приложения: http://{HOST}:{PORT}. Если порт занят, закройте предыдущий запуск.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
