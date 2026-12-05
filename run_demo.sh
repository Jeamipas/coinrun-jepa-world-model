#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"

if [[ -x ".venv/bin/python" ]]; then
  PYTHON_BIN=".venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  PYTHON_BIN="python3"
else
  echo "[Error] No se encontró .venv/bin/python ni python3. Ejecuta ./setup_linux.sh primero." >&2
  exit 1
fi

exec "$PYTHON_BIN" -m demo.server "$@"
