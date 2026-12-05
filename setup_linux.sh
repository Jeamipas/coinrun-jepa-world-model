#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"

FORCE_CPU=0
if [[ "${1:-}" == "--cpu" ]]; then
  FORCE_CPU=1
fi

if ! command -v python3 >/dev/null 2>&1; then
  echo "[Error] No se encontró python3 en el sistema." >&2
  exit 1
fi

python3 -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" || {
  echo "[Error] Se requiere Python 3.10 o superior." >&2
  exit 1
}

if [[ ! -d ".venv" ]]; then
  echo "[Setup] Creando entorno virtual .venv..."
  if ! python3 -m venv .venv; then
    echo "[Error] Falló 'python3 -m venv .venv'. En Debian/Ubuntu ejecuta: sudo apt update && sudo apt install -y python3-venv" >&2
    exit 1
  fi
fi

VENV_PY=".venv/bin/python"
"$VENV_PY" -m pip install --upgrade pip setuptools wheel

if [[ "$FORCE_CPU" -eq 0 ]] && command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
  echo "[Setup] GPU NVIDIA detectada: instalando PyTorch con soporte CUDA + dependencias..."
  "$VENV_PY" -m pip install -r requirements.txt
else
  echo "[Setup] Sin GPU CUDA (o --cpu activo): instalando PyTorch CPU + dependencias..."
  "$VENV_PY" -m pip install "torch>=2.4,<3" --index-url https://download.pytorch.org/whl/cpu
  "$VENV_PY" -m pip install -r requirements.txt
fi

echo ""
echo "[OK] Entorno listo. Inicia la demo con:"
echo "  ./run_demo.sh"
