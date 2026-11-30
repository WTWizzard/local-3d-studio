#!/usr/bin/env bash
set -euo pipefail
umask 077
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

runtime="$HOME/.local/share/local-3d-studio/pixal3d"
python="$runtime/venv/bin/python"
export PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_INPUT=1
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.8}"
export PATH="$CUDA_HOME/bin:$PATH"
export MAX_JOBS="${MAX_JOBS:-2}"

trap 'echo "Pixal3D installation stopped. See docs/PIXAL3D.md and the command output above." >&2' ERR

if [[ "${1:-}" != "" && "${1:-}" != "--login" ]]; then
    echo "Usage: bash scripts/install_pixal3d.sh [--login]" >&2
    exit 2
fi
if ! command -v python3.10 >/dev/null || ! command -v g++ >/dev/null ||
   ! command -v git >/dev/null || [[ ! -x "$CUDA_HOME/bin/nvcc" ]]; then
    echo "Install Ubuntu 22.04 Python 3.10, the C++ build tools, and CUDA Toolkit 12.8 first. See docs/PIXAL3D.md." >&2
    exit 1
fi
if [[ ! -x "$python" ]]; then
    mkdir -p -- "$runtime"
    python3.10 -m venv "$runtime/venv"
fi
"$python" -m pip install --only-binary=:all: 'pip==26.2.2'
"$python" -m pip install --only-binary=:all: 'huggingface-hub==0.36.0'
if [[ "${1:-}" == "--login" ]]; then
    HF_HOME="$runtime/huggingface" "$runtime/venv/bin/hf" auth login
fi
"$python" -m scripts.bootstrap_pixal --check-access

"$python" -m pip install --only-binary=:all: --index-url https://download.pytorch.org/whl/cu128 \
    'torch==2.7.0+cu128' 'torchvision==0.22.0+cu128'
"$python" -m pip install --only-binary=:all: -r requirements-pixal.txt
arch=$("$python" - <<'PY'
import sys
import torch

if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
    sys.exit("Pixal3D needs CUDA and NVIDIA BF16 support. Check the Windows NVIDIA driver and WSL GPU passthrough.")
major, minor = torch.cuda.get_device_capability()
print(f"{major}.{minor}")
PY
)
export TORCH_CUDA_ARCH_LIST="$arch"

natten="natten-0.21.0+torch270cu128-cp310-cp310-linux_x86_64.whl"
if ! "$python" -c 'import natten; assert natten.HAS_LIBNATTEN' >/dev/null 2>&1; then
    "$python" -m scripts.bootstrap_pixal --natten-wheel
    "$python" -m pip install --no-deps "$runtime/wheels/$natten"
fi

# O-Voxel imports a texture exporter eagerly. Build its pinned source with that
# one import removed so the geometry path requires no NVIDIA texture rasterizer.
cumesh="12289e1062f0603f2f0d0771b02e1395d247f26f"
flex="6dd94a859c26ee8246888502eada3dd8ad85532e"
trellis="75fbf0183001ed9876c8dbb35de6b68552ee08bd"
signature="$arch $cumesh $flex $trellis geometry-1"
marker="$runtime/native-build"
if [[ ! -f "$marker" || "$(cat "$marker")" != "$signature" ]] ||
   ! "$python" -c 'import cumesh, flex_gemm, o_voxel.convert' >/dev/null 2>&1; then
    scratch="$(mktemp -d "$runtime/build.XXXXXX")"
    trap 'rm -rf -- "$scratch"' EXIT
    git init -q "$scratch/trellis"
    git -C "$scratch/trellis" fetch --depth 1 https://github.com/microsoft/TRELLIS.2.git "$trellis"
    git -C "$scratch/trellis" checkout -q --detach FETCH_HEAD
    git -C "$scratch/trellis" submodule update --init --depth 1 -- o-voxel/third_party/eigen
    init="$scratch/trellis/o-voxel/o_voxel/__init__.py"
    if ! grep -qx '    postprocess,' "$init"; then
        echo "Unexpected O-Voxel package layout." >&2
        exit 1
    fi
    sed -i '/^    postprocess,$/d' "$init"
    "$python" -m pip install --no-build-isolation --no-deps --force-reinstall \
        "git+https://github.com/JeffreyXiang/CuMesh.git@$cumesh" \
        "git+https://github.com/JeffreyXiang/FlexGEMM.git@$flex" \
        "$scratch/trellis/o-voxel"
    printf '%s\n' "$signature" > "$marker"
fi
"$python" -m pip check
"$python" -m scripts.bootstrap_pixal
