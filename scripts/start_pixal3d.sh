#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
python="$HOME/.local/share/local-3d-studio/pixal3d/venv/bin/python"
if [[ ! -x "$python" ]]; then
    echo "Run install_pixal3d.bat first. See docs/PIXAL3D.md." >&2
    exit 1
fi
exec "$python" app.py --backend pixal3d --no-browser
