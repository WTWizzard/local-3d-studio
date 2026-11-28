"""Report CUDA installation details without loading the model."""

import platform
import sys

from src.diagnostics import check_cuda


def main() -> int:
    print(f"OS: {platform.platform()}")
    print(f"Python: {sys.version.split()[0]} ({platform.machine()})")
    try:
        import torch

        print(f"PyTorch: {torch.__version__}; CUDA runtime: {torch.version.cuda}")
        device = check_cuda(exercise=True)
    except (ImportError, OSError, RuntimeError) as exc:
        print(f"CUDA check failed: {exc}")
        return 1
    print(f"GPU: {device.name}; VRAM: {device.vram_gib:.2f} GiB; compute capability: {device.capability}")
    print("CUDA tensor check passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
