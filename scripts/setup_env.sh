#!/usr/bin/env bash
# Create .venv with Python 3.11+ and install the project (including Ark/Shem).
# Usage: bash scripts/setup_env.sh
set -euo pipefail
cd "$(dirname "$0")/.."

PY=""
for cand in python3.12 python3.11 python3.13 "$HOME/miniconda3/bin/python3" "$HOME/opt/miniconda3/bin/python3" python3; do
  if command -v "$cand" >/dev/null 2>&1 && "$cand" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)'; then
    PY="$cand"; break
  fi
done
if [ -z "$PY" ]; then
  echo "Need Python 3.11 or newer (e.g. 'brew install python@3.12' or conda)." >&2
  exit 1
fi
echo "Using $PY ($("$PY" --version))"

"$PY" -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -e ".[dev]"
echo
echo "Done. Activate with:  source .venv/bin/activate"
echo "Then run the tests:   pytest -q"
