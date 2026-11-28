# Troubleshooting

Run `check_gpu.bat` to see the detected GPU, driver, Python, PyTorch and CUDA runtime. The app writes local diagnostics to `logs/studio.log`.

| Issue | What to do |
| --- | --- |
| CUDA unavailable or NVIDIA driver too old | Install a current Windows 11 driver from NVIDIA, restart, and rerun `check_gpu.bat`. Confirm `nvidia-smi` lists the GPU. |
| Python version or architecture mismatch | Install Python 3.10 x64 or install uv as described in [Installation](INSTALLATION.md). If `.venv` was created with the wrong interpreter, close the app, rename `.venv`, and rerun `install.bat`. |
| PyTorch has no CUDA runtime | Rerun `install.bat` to install `torch==2.8.0+cu126` from PyTorch's official index. The successful diagnostics show CUDA 12.6. |
| CUDA ran out of memory | Close GPU-heavy apps and retry with **Быстро**, the memory-saving toggle on, and fewer reference views. If loading itself repeatedly fails, a less detailed preset cannot reduce weight storage. Check free GPU memory and restart the app after closing other GPU programs. |
| Model download was interrupted | Check SSD free space and the network, then rerun `install.bat` from the same folder to reuse the partially downloaded file. A bad checksum prompts a retry of the pinned file. |
| Hugging Face denied access or license review is pending | Review the official model page, verify your eligibility, and follow its access requirements. If a token is required by Hugging Face, use a read-only token in the `HF_TOKEN` environment variable only in the shell running `install.bat`. Keep the token out of files and logs. |
| Missing DLL such as VCRUNTIME140.dll | Install the current [Microsoft Visual C++ Redistributable x64](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist). Restart and repeat installation. |
| Port 7860 already in use | Close the previous studio console or the program using this port. Then rerun `start.bat`. |
| Unsupported or unreadable reference | Resave as static PNG, JPG, JPEG or WEBP, with a filename matching the format. Use at most 24 MB and 25 megapixels per image. If the cutout is empty, use an image with better foreground contrast or turn off **Удалять фон**. |
| Blank 3D preview | Enable hardware acceleration or try a current Edge, Chrome or Firefox. Reload the app and generate the preview again. You can inspect the STL saved under `outputs` in a slicer. |
| Mesh is open or has multiple shells | Inspect the generated preview and open the STL in Cura or OrcaSlicer. Try a better-aligned image set. Use Blender or MeshLab for repair when necessary. Keep the original PLY in case cleanup or simplification removed useful details. |
| Incorrect size in the slicer | Use millimeters for import and disable any automatic rescaling. Set **Высота, мм**, click **Применить размер**, and download the newly scaled STL. If the visual standing orientation is wrong, rotate the part in the slicer to match its intended print orientation. |
| Update cannot fast-forward | Keep local changes and use a fresh ZIP installation side by side, or reconcile the Git branch manually. Generated outputs are in the previous folder. |
