"""Download and verify the optional Pixal3D geometry runtime's local assets."""

import argparse
import hashlib
import subprocess
import sys
from importlib.metadata import distribution
from pathlib import Path
from urllib.parse import quote

from scripts.bootstrap import BACKGROUND_URL, download, install_source_archive, sha256
from src.config import BACKGROUND_HASH, BACKGROUND_MODEL, configure_environment
from src.diagnostics import check_cuda
from src.pixal_assets import (
    DINO_FILES,
    DINO_MODEL,
    DINO_REPO,
    DINO_REVISION,
    NAF_CODE,
    NAF_CODE_HASH,
    NAF_HASH,
    NAF_REVISION,
    NAF_WEIGHTS,
    NATTEN_HASH,
    NATTEN_WHEEL,
    PIXAL_CODE,
    PIXAL_CODE_HASH,
    PIXAL_CODE_REVISION,
    PIXAL_FILES,
    PIXAL_HOME,
    PIXAL_INSTALLER,
    PIXAL_LAUNCHER,
    PIXAL_MODELS,
    PIXAL_REPO,
    PIXAL_REVISION,
    WINDOWS_WHEELS,
    check_pixal_assets,
    configure_pixal_environment,
)


def asset_matches(path: Path, size: int, identity: str) -> bool:
    if not path.is_file() or path.stat().st_size != size:
        return False
    if len(identity) == 64:
        return sha256(path) == identity
    # Git's metadata identifies small files with its header and blob hash.
    header = f"blob {size}\0".encode("ascii")
    return hashlib.sha1(header + path.read_bytes()).hexdigest() == identity


def install_model(repo: str, revision: str, destination: Path, manifest: tuple) -> None:
    from huggingface_hub import get_token, hf_hub_download

    for filename, size, identity in manifest:
        path = destination / filename
        if asset_matches(path, size, identity):
            continue
        print(f"Downloading {repo}/{filename} ({size:,} bytes)…", flush=True)
        hf_hub_download(
            repo_id=repo, revision=revision, filename=filename, local_dir=destination,
            token=get_token() if repo == DINO_REPO else False, force_download=path.exists(),
        )
        if not asset_matches(path, size, identity):
            raise RuntimeError(f"Checksum mismatch for {repo}/{filename}. Rerun {PIXAL_INSTALLER}.")


def verify_dino_access() -> None:
    from huggingface_hub import get_hf_file_metadata, get_token, hf_hub_url

    if all((DINO_MODEL / name).is_file() and (DINO_MODEL / name).stat().st_size == size
           for name, size, _ in DINO_FILES):
        return
    token = get_token()
    if not token:
        raise RuntimeError(
            f"Request access at https://huggingface.co/{DINO_REPO}, then run {PIXAL_INSTALLER} --login."
        )
    url = hf_hub_url(DINO_REPO, "model.safetensors", revision=DINO_REVISION)
    get_hf_file_metadata(url, token=token)


def prepare_o_voxel_geometry(init: Path) -> None:
    """Remove the eager texture exporter import from the pinned O-Voxel package."""
    content = init.read_bytes()
    for newline in (b"\r\n", b"\n"):
        eager = b"    postprocess," + newline
        if eager in content:
            temporary = init.with_suffix(".tmp")
            temporary.write_bytes(content.replace(eager, b"", 1))
            temporary.replace(init)
            return
    raise RuntimeError("Unexpected O-Voxel import layout in the pinned Windows wheel.")


def install_windows_extensions() -> None:
    if sys.platform != "win32" or sys.version_info[:2] != (3, 12) or sys.base_prefix == sys.prefix:
        raise RuntimeError("Pixal3D Windows extensions require the dedicated Python 3.12 x64 environment.")
    files = []
    for source, filename, digest in WINDOWS_WHEELS:
        path = PIXAL_HOME / "wheels" / filename
        print(f"Checking Windows wheel {filename}…", flush=True)
        download(f"{source}/{quote(filename)}", path, digest)
        files.append(str(path))
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "--no-deps", "--force-reinstall", *files], check=True,
    )
    init = Path(distribution("o_voxel").locate_file("o_voxel/__init__.py")).resolve()
    if not init.is_relative_to(Path(sys.prefix).resolve()):
        raise RuntimeError("O-Voxel was installed outside the Pixal3D environment.")
    prepare_o_voxel_geometry(init)


def install_assets() -> None:
    print("Preparing pinned Pixal3D and NAF source…", flush=True)
    install_source_archive(
        PIXAL_CODE, f"https://codeload.github.com/{PIXAL_REPO}/tar.gz/{PIXAL_CODE_REVISION}", PIXAL_CODE_HASH,
        required=("LICENSE", "NOTICE", "pixal3d/pipelines/pixal3d_mv_image_to_3d.py"),
        keep=lambda name: name in {"LICENSE", "NOTICE"} or (
            name.startswith("pixal3d/") and name.endswith(".py")
        ),
    )
    install_source_archive(
        NAF_CODE, f"https://codeload.github.com/valeoai/NAF/tar.gz/{NAF_REVISION}", NAF_CODE_HASH,
        required=("LICENSE", "src/model/naf.py"),
        keep=lambda name: name == "LICENSE" or (name.startswith("src/") and name.endswith(".py")),
    )
    download(
        "https://github.com/valeoai/NAF/releases/download/model/naf_release.pth", NAF_WEIGHTS, NAF_HASH,
    )
    verify_runtime()
    download(BACKGROUND_URL, BACKGROUND_MODEL, BACKGROUND_HASH)
    install_model(DINO_REPO, DINO_REVISION, DINO_MODEL, DINO_FILES)
    install_model(PIXAL_REPO, PIXAL_REVISION, PIXAL_MODELS, PIXAL_FILES)
    check_pixal_assets()


def verify_runtime() -> None:
    import torch

    from src.pixal3d import configure_sources, load_naf

    check_cuda(exercise=True)
    if torch.version.cuda != "12.8" or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Pixal3D requires the CUDA 12.8 runtime and an NVIDIA GPU with BF16 support.")
    configure_sources()
    from natten import HAS_LIBNATTEN
    from o_voxel.convert import flexible_dual_grid_to_mesh
    from pixal3d.pipelines import Pixal3DMVImageTo3DPipeline
    from transformers import DINOv3ViTModel

    if not HAS_LIBNATTEN:
        raise RuntimeError("NATTEN CUDA kernels could not be loaded.")
    print(
        f"Geometry imports verified: {Pixal3DMVImageTo3DPipeline.__name__}, "
        f"{DINOv3ViTModel.__name__}, {flexible_dual_grid_to_mesh.__name__}."
    )
    with torch.inference_mode():
        naf = load_naf().cuda()
        rgb = torch.ones((1, 3, 32, 32), device="cuda")
        # Use the ViT-L feature width so this exercises the production NAF
        # kernel specialization with a small spatial allocation.
        features = torch.ones((1, 1024, 16, 16), device="cuda")
        upsampled = naf(rgb, features, (32, 32))
        torch.cuda.synchronize()
        if upsampled.shape != (1, 1024, 32, 32) or not torch.isfinite(upsampled).all():
            raise RuntimeError("NAF CUDA kernel returned an invalid result.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-access", action="store_true")
    mode.add_argument("--natten-wheel", action="store_true")
    mode.add_argument("--windows-extensions", action="store_true")
    args = parser.parse_args()
    configure_environment(offline=False)
    configure_pixal_environment()
    from huggingface_hub.errors import HfHubHTTPError

    try:
        if args.check_access:
            verify_dino_access()
        elif args.natten_wheel:
            download(
                f"https://github.com/SHI-Labs/NATTEN/releases/download/v0.21.0/{quote(NATTEN_WHEEL)}",
                PIXAL_HOME / "wheels" / NATTEN_WHEEL, NATTEN_HASH,
            )
        elif args.windows_extensions:
            install_windows_extensions()
        else:
            verify_dino_access()
            install_assets()
            print(f"Pixal3D installed. Run {PIXAL_LAUNCHER} to open the studio.")
    except HfHubHTTPError as exc:
        if exc.response is not None and exc.response.status_code in {401, 403}:
            print(f"Access denied. Review https://huggingface.co/{DINO_REPO} and run {PIXAL_INSTALLER} --login.")
        else:
            print(f"Hugging Face download failed: {exc}")
        return 1
    except (OSError, RuntimeError, ImportError, subprocess.CalledProcessError) as exc:
        print(f"Pixal3D installation stopped: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
