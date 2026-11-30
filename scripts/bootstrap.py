"""Fetch and verify separately licensed assets during installation."""

import hashlib
import json
import os
import shutil
import tarfile
import tempfile
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from urllib.error import HTTPError
from urllib.request import urlopen

from src.config import (
    BACKGROUND_HASH,
    BACKGROUND_MODEL,
    INSTALL_MARKER,
    LICENSE_RECORD,
    MODEL_FILES,
    MODEL_ID,
    MODEL_REVISION,
    MODEL_ROOT,
    TENCENT_REVISIONS,
    UPSTREAM,
    UPSTREAM_REVISION,
    configure_environment,
)
from src.diagnostics import check_assets, check_cuda, license_accepted, verify_imports

SOURCE_URL = f"https://codeload.github.com/Tencent-Hunyuan/Hunyuan3D-2/tar.gz/{UPSTREAM_REVISION}"
SOURCE_HASH = "52b7c9647e457f9b4055e3488e06e675117eae01d6c48b28d8ec1b869a697b2c"
BACKGROUND_URL = "https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2netp.onnx"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(4 * 1024**2):
            digest.update(block)
    return digest.hexdigest()


def confirm_license() -> None:
    if license_accepted():
        return
    print("\nReview both Tencent license texts and the Acceptable Use Policy:")
    print(f"https://github.com/Tencent-Hunyuan/Hunyuan3D-2/blob/{UPSTREAM_REVISION}/LICENSE")
    print(f"https://huggingface.co/{MODEL_ID}/blob/{MODEL_REVISION}/LICENSE")
    print("The license does not authorize use of the model or its outputs in the EU, UK or South Korea.")
    print("Only continue if you have reviewed the terms, accept them, and are authorized to download and use the assets.")
    if input("Type ACCEPT to continue: ").strip() != "ACCEPT":
        raise RuntimeError("License terms were not accepted. Tencent assets were not downloaded.")
    tmp = LICENSE_RECORD.with_suffix(".tmp")
    tmp.write_text(
        json.dumps({**TENCENT_REVISIONS, "accepted_at": datetime.now(timezone.utc).isoformat()}, indent=2),
        encoding="utf-8",
    )
    tmp.replace(LICENSE_RECORD)


def download(url: str, target: Path, expected: str) -> None:
    if target.is_file() and sha256(target) == expected:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".part")
    try:
        with urlopen(url, timeout=120) as response, tmp.open("wb") as stream:
            shutil.copyfileobj(response, stream)
        if sha256(tmp) != expected:
            raise RuntimeError(f"Checksum mismatch for {target.name}. Review the pinned download before retrying.")
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)


def install_source() -> None:
    install_source_archive(
        UPSTREAM, SOURCE_URL, SOURCE_HASH,
        required=("LICENSE", "NOTICE", "hy3dgen/__init__.py", "hy3dgen/shapegen/pipelines.py"),
        keep=lambda name: name in {"LICENSE", "NOTICE", "hy3dgen/__init__.py"}
        or name.startswith("hy3dgen/shapegen/"),
    )


def install_source_archive(
    destination: Path, url: str, digest: str, *, required: tuple[str, ...], keep: Callable[[str], bool],
) -> None:
    if destination.is_dir():
        if all((destination / name).is_file() for name in required):
            return
        raise RuntimeError(f"Incomplete source at {destination}. Rename that folder and rerun the installer.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as staging:
        folder = Path(staging)
        archive = folder / "source.tar.gz"
        download(url, archive, digest)
        source = folder / "source"
        source.mkdir()
        with tarfile.open(archive, "r:gz") as bundle:
            for member in bundle:
                _, _, name = member.name.partition("/")
                if not member.isfile() or not keep(name):
                    continue
                parts = PurePosixPath(name).parts
                if PurePosixPath(name).is_absolute() or ".." in parts or any("\\" in part or ":" in part for part in parts):
                    raise RuntimeError("Unsafe file in source archive.")
                target = source.joinpath(*parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                file = bundle.extractfile(member)
                with file, target.open("xb") as stream:
                    shutil.copyfileobj(file, stream)
        for name in required:
            if not (source / name).is_file():
                raise RuntimeError(f"Source archive is missing {name}.")
        source.replace(destination)


def install_weights() -> None:
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import HfHubHTTPError

    try:
        for filename in ("LICENSE", "NOTICE", *MODEL_FILES):
            path = MODEL_ROOT / filename
            size, digest = MODEL_FILES.get(filename, (None, None))
            if path.is_file() and (size is None or (
                path.stat().st_size == size and sha256(path) == digest
            )):
                continue
            print(f"Downloading {filename} from {MODEL_ID}...", flush=True)
            hf_hub_download(
                repo_id=MODEL_ID, filename=filename, revision=MODEL_REVISION,
                local_dir=MODEL_ROOT, force_download=path.exists(), token=os.environ.get("HF_TOKEN"),
            )
            if digest is not None and (path.stat().st_size != size or sha256(path) != digest):
                raise RuntimeError(f"Checksum mismatch for {filename}. Rerun install.bat to retry.")
    except HfHubHTTPError as exc:
        raise RuntimeError(
            "Hugging Face denied the request or is unavailable. Check network access and the official model "
            "page. Follow its access requirements from an authorized location."
        ) from exc


def main() -> int:
    try:
        configure_environment(offline=False)
        check_cuda(exercise=True)
        confirm_license()
        print("Preparing pinned Tencent geometry source...", flush=True)
        install_source()
        install_weights()
        download(BACKGROUND_URL, BACKGROUND_MODEL, BACKGROUND_HASH)
        check_assets(require_install=False)
        verify_imports()
        INSTALL_MARKER.touch()
        print("Installation verified. Run start.bat to open Local 3D Studio.")
    except (OSError, HTTPError, RuntimeError, ImportError, EOFError) as exc:
        print(f"Installation stopped: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
