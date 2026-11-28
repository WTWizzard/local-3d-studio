"""Generate twice with the real GPU model and save measurements locally."""

import argparse
import json
import platform
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import trimesh

from src.config import (
    LOGS,
    MODEL_ID,
    MODEL_REVISION,
    MODEL_SUBFOLDER,
    UPSTREAM_REVISION,
    VIEWS,
    configure_environment,
)
from src.diagnostics import check_assets, check_cuda
from src.presets import PRESETS, Settings
from src.studio import Generation, Studio


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for view in VIEWS:
        parser.add_argument(f"--{view}", type=Path, help=f"Path to the {view} reference image.")
    parser.add_argument("--single-view", choices=VIEWS, default="front")
    parser.add_argument("--preset", choices=PRESETS, default="balanced")
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--keep-background", action="store_true")
    args = parser.parse_args()
    views = {view: getattr(args, view) for view in VIEWS if getattr(args, view) is not None}
    if args.single_view not in views or len(views) < 2:
        parser.error("Supply the selected single view and at least one additional named view.")

    configure_environment(offline=True)
    check_assets()
    device = check_cuda(exercise=True)
    studio = Studio()
    settings = Settings.build(args.preset, seed=args.seed)
    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "os": platform.platform(),
        "gpu": asdict(device),
        "model_id": MODEL_ID,
        "model_subfolder": MODEL_SUBFOLDER,
        "model_revision": MODEL_REVISION,
        "upstream_revision": UPSTREAM_REVISION,
        "settings": asdict(settings),
        "runs": [],
    }
    destination = LOGS / f"gpu-smoke-{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}.json"
    first_pipeline = None
    for kind, references in (("single", {args.single_view: views[args.single_view]}), ("multi", views)):
        print(f"Running {kind}: {', '.join(references)}", flush=True)
        for stage in studio.generate(
            references, settings, 100, remove_background=not args.keep_background, remove_fragments=False,
        ):
            if not isinstance(stage, Generation):
                print(stage, flush=True)
                continue
            mesh = trimesh.load_mesh(stage.assets.stl)
            if abs(mesh.extents[2] - 100.0) > 0.01 or abs(mesh.bounds[0, 2]) > 0.01:
                raise RuntimeError("Reloaded STL has the wrong height or build-plane position.")
            pipeline = studio.backend.pipeline
            if first_pipeline is None:
                first_pipeline = pipeline
            elif pipeline is not first_pipeline:
                raise RuntimeError("The pipeline was recreated during the warm run.")
            result = {
                "type": kind,
                "views": list(references),
                "wall_seconds": stage.elapsed_seconds,
                "peak_allocated_mib": stage.peak_allocated_mib,
                "peak_reserved_mib": stage.peak_reserved_mib,
                "stl": str(stage.assets.stl),
                "report": asdict(stage.assets.report),
            }
            report["runs"].append(result)
            destination.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
            print(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"Saved measurements to {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
