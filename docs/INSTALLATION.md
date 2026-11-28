# Windows installation and updates

## Prerequisites

- Windows 11 x64, a supported NVIDIA GPU, and a recent NVIDIA driver. The installer shows the detected GPU and driver. Install the current DCH driver for your GPU and restart Windows if needed. NVIDIA lists Windows driver 560.76 for CUDA 12.6 GA. [NVIDIA drivers](https://www.nvidia.com/Download/index.aspx) · [CUDA 12.6 release notes](https://docs.nvidia.com/cuda/archive/12.6.0/cuda-toolkit-release-notes/index.html)
- Python 3.10 x64, 32 GB RAM recommended and at least 20 GB free SSD storage for installation, model assets and outputs.
- The Microsoft Visual C++ Redistributable x64 if a native-library import reports a missing DLL. Use the official Microsoft link. [Microsoft Visual C++ Redistributable](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist)
- An up-to-date Edge, Chrome or Firefox with WebGL and hardware acceleration for the preview.

The required Windows wheels come from PyPI and the official PyTorch CUDA 12.6 index. The geometry path uses PyTorch and scikit-image marching cubes. It requires no separate CUDA Toolkit or Visual Studio build tools.

## Download and install

1. Choose **Code → Download ZIP** on GitHub. Use **Extract All** and open the resulting folder. Use a writable folder you own, such as one under Documents. Git and administrator shell access are optional.
2. Run `install.bat`. If 64-bit Python 3.10 is already registered with the Windows `py` launcher, the installer uses that interpreter. Otherwise it can use uv. To install uv from its WinGet package, open Windows Terminal and run:

   ```powershell
   winget install --id astral-sh.uv --exact --source winget
   ```

   Reopen the terminal or Windows Explorer if the updated PATH is missing, then rerun `install.bat`. The script runs `uv python install 3.10` if needed. Astral uv downloads maintained standalone CPython builds. The Windows launcher and an existing official Python 3.10 x64 installation also work. [uv installation](https://docs.astral.sh/uv/getting-started/installation/) · [Python releases for Windows](https://www.python.org/downloads/windows/)
3. Read the Tencent source and model license links printed in the installer. The license has territorial and acceptable-use conditions. If you accept it and are authorized to use the assets, type `ACCEPT`. The installer stores the acceptance locally for the pinned revisions.
4. Wait until verification succeeds. The installer creates `.venv`, installs wheel dependencies, downloads the pinned geometry source and roughly 4.93 GB of FP16 model weights, downloads the CPU segmentation model, checks asset hashes and tests CUDA and imports. Rerunning reuses valid downloads. Large, interrupted Hugging Face downloads resume where supported.
5. Run `start.bat`. The app opens at `http://127.0.0.1:7860`. Close the console or press Ctrl+C there to stop the server.

The project folder holds everything specific to the app. Generated files are under `outputs`. Paths containing spaces are supported. Keep the folder in place after creating the Python environment. If you move it, recreate `.venv` using `install.bat`.

To start or diagnose from PowerShell in the project directory:

```powershell
.\start.bat
.\check_gpu.bat
```

## Updating

Close the app before updating.

- **ZIP installation.** Download and extract the new ZIP to a separate folder. Install it there and keep the previous folder until you have verified the new version. Copy `outputs` to the new folder or keep the previous outputs as an archive. Keep the old model installation for offline access if the new setup is unavailable.
- **Git installation.** Run `update.bat` from the existing clone. The script requires clean tracked files and only permits a fast-forward pull, leaving local outputs in place. Read the new installation notes before running `install.bat` again. The update script updates repository files only. Dependency and model installation remains a separate step.
