# Local 3D Studio

[Русская инструкция](README.ru.md)

Experimental Pixal3D geometry has separate native Windows and WSL2 launchers. [Native Windows setup](docs/PIXAL3D_WINDOWS.md) · [WSL2 setup](docs/PIXAL3D.md)

Create a 3D mesh from one to four photos and export a binary STL for 3D printing. Local 3D Studio runs on your Windows PC and opens a Russian-language interface at `http://127.0.0.1:7860`.

- Upload PNG, JPG, JPEG, or WEBP to the front, back, left, and right slots. Any nonempty combination is supported.
- Generate geometry on the GPU with Tencent Hunyuan3D-2mv. Optional CPU background removal preserves an existing transparency mask.
- Inspect the cleaned mesh in the interactive viewer, adjust its height in millimeters, and download STL. The original geometry is available as PLY.
- Review mesh counts, dimensions, winding, watertightness, disconnected shells, seed, duration, and any repair warnings.

## Install on Windows

The target is Windows 11 x64 with an NVIDIA RTX 4070 Super (12 GB VRAM), 32 GB RAM, and an SSD. Allow at least 20 GB free during installation and install a current NVIDIA driver. The setup needs 64-bit Python 3.10. It can use an existing Python launcher or set up Python using Astral uv if available. Git is optional.

1. On the project’s GitHub page, select **Code → Download ZIP**. In Explorer, right-click the ZIP, select **Extract All**, and open the extracted folder.
2. Double-click `install.bat`. If Python is missing, follow the [Python installation steps](docs/INSTALLATION.md) and run it again.
3. Review the two Tencent licenses shown by the installer, including the territory and acceptable-use terms. Type `ACCEPT` only if you accept the terms and are authorized to download and use the assets. The pinned geometry checkpoint is about 4.93 GB.
4. After verification succeeds, run `start.bat`. Your browser opens automatically. If it does not, open `http://127.0.0.1:7860`. Keep the console open while using the studio.

See [Installation and updates](docs/INSTALLATION.md) and [Troubleshooting](docs/TROUBLESHOOTING.md) for details. Installation downloads the dependencies and model assets. Generation runs offline.

## Generate and export

Use equally framed shots of the same object. Keep lighting, proportions, and backgrounds consistent. Put each image in its matching slot. Start with **Сбалансировано** (Balanced). Enter a height under **Размеры для печати** and click **Создать модель**.

Drag to rotate, scroll to zoom, and right-drag to pan. The reset icon restores the camera. Change **Высота, мм** and click **Применить** to produce a resized preview and STL from the current mesh. Complex subjects such as hair, ears or armor often come out as open, paper-thin surfaces. Tick **Замкнутое тело для печати** (closed solid for printing) and set **Стенка, мм** (wall thickness) to rebuild the mesh as closed solids: thin sheets get that wall thickness, small holes close, and enclosed volumes become solid. The rebuild uses a grid of 384 cells along the longest side, so finer details are smoothed. It takes up to a minute and about 1–2 GB of RAM. Only the preview is decimated; the STL keeps every face. Click **Скачать STL** to download it. Files are also saved in `outputs`, each with a unique name. **Исходная сетка PLY** downloads the unscaled geometry before cleanup in the model’s original coordinate system.

| Preset | Inference steps | Octree resolution | Use |
| --- | ---: | ---: | --- |
| Быстро · Fast | 24 | 128 | Quick trials and recovery from VRAM errors |
| Сбалансировано · Balanced | 40 | 192 | Default starting point for a 12 GB GPU |
| Высокое · High | 50 | 256 | More detail with higher resource use |

All three presets start at guidance 5.0 with decoder chunks of 4,000 queries. Advanced settings include seed, steps, guidance, resolution, decoder chunk size via the memory toggle, target face count and opt-in small-fragment removal. Preset speed, quality, and VRAM budgets await testing on the target hardware. The same seed and settings reproduce the starting noise. Exact geometry can vary with the GPU and software stack.

## Printing limitations

AI geometry is an approximation. Dimensions set in the studio specify the scale of the output and do not measure the real object. An STL has no units field. Import with millimeter interpretation. The app sets the lowest point at Z = 0 and centers X and Y.

Watertightness alone does not establish printability. The studio does not check self-intersections, minimum wall thickness, support requirements, or printer tolerances. Inspect the part in a slicer and review the layers before printing. See the [Cura and OrcaSlicer checklist](docs/GPU_SMOKE_TEST.md).

## Model, dependencies, and testing

| Component | Pin |
| --- | --- |
| Python | 3.10, x64 |
| PyTorch / torchvision | 2.8.0+cu126 / 0.23.0+cu126 |
| Tencent Hunyuan3D-2 inference source | `f8db63096c8282cb27354314d896feba5ba6ff8a` |
| Tencent weights | `tencent/Hunyuan3D-2mv`, revision `3a761b539b29fe4ff64714813aa9560fd66f5de0`, subfolder `hunyuan3d-dit-v2-mv`, FP16 Safetensors |
| UI and geometry | Gradio 6.13.0, Trimesh 4.12.2, NumPy 2.2.6, Pillow 12.2.0 |
| Inference and background removal | Diffusers 0.36.0, Transformers 4.57.6, rembg 2.0.68 with U²-NetP, ONNX Runtime 1.23.2 |

The [application requirements](requirements.txt) and [inference requirements](requirements-inference.txt) list the remaining direct pins. [Architecture](docs/ARCHITECTURE.md) documents the upstream API and mesh conventions.

On Linux with Python 3.10, the CPU suite and Ruff passed. A Chromium session with external traffic blocked exercised upload, generation with a synthetic backend, preview, resize and binary STL download. The Windows installer, actual Hunyuan CUDA inference on an RTX 4070 Super and slicer acceptance still require manual verification. [Manual GPU smoke test](docs/GPU_SMOKE_TEST.md)

To run the CPU suite on a Python 3.10 development environment:

```text
python -m pip install --only-binary=:all: -r requirements-dev.txt
python -m ruff check .
python -m pytest -q
```

## Licensing

The [MIT license](LICENSE) applies to the original Local 3D Studio code. Tencent's separate Community License governs its inference code, weights, and use of outputs. Its grant excludes the EU, UK and South Korea. Hunyuan assets are fetched directly from publishers during installation, subject to their terms. This is an independent project. Tencent is unaffiliated with the application and does not sponsor or endorse it. [Third-party notices and source licenses](THIRD_PARTY_NOTICES.md)
