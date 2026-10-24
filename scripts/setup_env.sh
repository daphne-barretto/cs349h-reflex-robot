#!/usr/bin/env bash
# Create .venv with Python 3.11-3.14 and install the project (including Ark/Shem).
# Usage: bash scripts/setup_env.sh
#
# Supported interpreters: CPython 3.11-3.14, and on macOS a native arm64 build.
# The pins in pyproject.toml follow Ark: jaxlib 0.7.2 ships wheels for
# cp311-cp314 only, and no Intel-Mac wheels. Homebrew's unversioned `python3`
# is 3.15 (since Oct 2026) and an Intel/Rosetta conda Python has no jaxlib, so
# both are rejected here with a clear message instead of failing inside pip.
set -euo pipefail
cd "$(dirname "$0")/.."

CHECK='import platform, sys
ok = (3, 11) <= sys.version_info[:2] <= (3, 14)
if sys.platform == "darwin":
    ok = ok and platform.machine() == "arm64"
sys.exit(0 if ok else 1)'

PY=""
for cand in python3.12 python3.11 python3.13 python3.14 "$HOME/miniconda3/bin/python3" "$HOME/opt/miniconda3/bin/python3" python3; do
  if command -v "$cand" >/dev/null 2>&1 && "$cand" -c "$CHECK" 2>/dev/null; then
    PY="$cand"; break
  fi
done
if [ -z "$PY" ]; then
  echo "Need CPython 3.11-3.14 (jaxlib 0.7.2 has no wheels for 3.15 or newer)." >&2
  echo "On macOS it must be a native arm64 Python (not Intel/Rosetta; Intel Macs are not supported by jaxlib >= 0.5)." >&2
  echo "Fix: 'brew install python@3.12' (or a conda env with Python 3.12), then rerun this script." >&2
  exit 1
fi
echo "Using $PY ($("$PY" --version))"

# --clear: rebuild .venv from scratch. Re-creating a venv over an old one keeps
# the old bin/python symlink, so a retry after a failed run would silently keep
# the wrong interpreter.
"$PY" -m venv --clear .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -e ".[dev]"
echo
echo "Done. Activate with:  source .venv/bin/activate"
echo "Then run the tests:   pytest -q"
