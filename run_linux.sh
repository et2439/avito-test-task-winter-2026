#!/usr/bin/env bash
# Linux / WSL one-command run:
#   bash run_linux.sh                       preset chosen by GPU memory (12 GB -> 3060)
#   bash run_linux.sh 3060 --set epochs=2   explicit preset + any pipeline arguments
#   PYTHON=/path/to/python bash run_linux.sh    use an existing environment
# The first run creates .venv-linux (uv + Python 3.12 + CUDA torch).
# Re-running continues where the previous run stopped.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONUTF8=1
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"

for f in train val test; do
  [ -f "data/$f.csv" ] || { echo "ERROR: data/$f.csv not found"; exit 1; }
done

if [ -z "${PYTHON:-}" ]; then
  VENV="$PWD/.venv-linux"
  PYTHON="$VENV/bin/python"
  if ! cmp -s requirements.txt "$VENV/installed.txt"; then
    UV="$PWD/tools/uv"
    if [ ! -f "$UV" ]; then
      mkdir -p tools
      curl -fsSL https://github.com/astral-sh/uv/releases/download/0.14.0/uv-x86_64-unknown-linux-gnu.tar.gz |
        tar -xz -C tools --strip-components=1
    fi
    chmod +x "$UV"
    [ -x "$PYTHON" ] || "$UV" venv "$VENV" --python 3.12
    "$UV" pip install --python "$PYTHON" torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
    "$UV" pip install --python "$PYTHON" -r requirements.txt
    cp requirements.txt "$VENV/installed.txt"
  fi
fi

"$PYTHON" -m src.check_env
MODULE=src.pipeline
[ "${OVERNIGHT:-0}" = 1 ] && MODULE=src.sweep
exec "$PYTHON" -m "$MODULE" "$@"
