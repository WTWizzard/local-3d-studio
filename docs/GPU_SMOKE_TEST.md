# Hardware smoke test and slicer acceptance

Status at initial development: CPU tests and a browser run with a synthetic mesh passed on Linux. The Windows installer, RTX 4070 Super inference and slicer runs are pending. Run the checks below on the target system before recording performance or hardware compatibility.

## Windows and CUDA

1. Run `install.bat`. Confirm that imports and the CUDA tensor exercise pass. Run `check_gpu.bat` and record Windows build, NVIDIA driver, GPU, VRAM, Python and PyTorch versions.
2. Pick two or more photos of the same everyday object. In the project's folder, run the smoke script with the matching named views. Use full paths if the photos are elsewhere.

   ```powershell
   .\.venv\Scripts\python.exe -m scripts.gpu_smoke --front "C:\Photos\front.png" --left "C:\Photos\left.png"
   ```

   Use `--single-view left` to verify a non-front single input. The script loads the real geometry checkpoint, exports one STL from the selected single view, and exports another STL from the named multi-view set in the same process. It verifies pipeline reuse, reloads both STLs to check height and build-plane alignment, and writes wall time and peak CUDA allocated and reserved memory to `logs\gpu-smoke-*.json`. The cold run includes initial loading in its wall time and memory peaks. PyTorch peaks describe its allocator and may differ from total adapter use in `nvidia-smi`.
3. Run `start.bat`, turn off internet on the test PC, and verify startup and repeat generation. Check the preview, camera reset, raw PLY, resize without regenerating, and unique STL downloads. Verify High shows the VRAM warning. If an OOM occurs during ordinary testing, confirm a retry at Fast can run without restarting.
4. If possible, repeat with all four views at Balanced. Record any OOM and the lowest settings that complete. Keep the run report with the hardware and driver details.

## Cura or OrcaSlicer

- [ ] Import both STL files using millimeters. Compare width, depth, and Z height with the studio values. Allow for slicer rounding.
- [ ] Confirm the part stands as expected and the bottom rests at Z = 0. Check that the slicer has not automatically rescaled or rotated it.
- [ ] Compare the model with the reference photos. Review all disconnected shells, thin features, and small fragments.
- [ ] Slice for the intended printer and inspect every layer range, including the bottom, unsupported areas, walls and infill. Resolve slicer mesh warnings before printing.
- [ ] Export a resized STL at a second height, verify its proportions, and confirm both the previous and new files are still available.
