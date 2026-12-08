#!/usr/bin/env bash
# Add only the client dependency group; constrain existing simulator packages.
set -euo pipefail
target_python="${1:?usage: setup_navigation_client.sh /path/to/isaac/python}"
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
setup_dir="$(mktemp -d "${TMPDIR:?set TMPDIR to a project temporary directory}/navigation-client.XXXXXX")"
"$target_python" - "$setup_dir/constraints.txt" <<'PY'
from importlib.metadata import distributions
from pathlib import Path
import sys
constraints = sorted({f"{d.metadata['Name']}=={d.version}" for d in distributions() if d.metadata['Name']})
Path(sys.argv[1]).write_text("\n".join(constraints) + "\n")
PY
cd "$repo_root"
uv pip install --python "$target_python" --group navigation-client --constraint "$setup_dir/constraints.txt"
