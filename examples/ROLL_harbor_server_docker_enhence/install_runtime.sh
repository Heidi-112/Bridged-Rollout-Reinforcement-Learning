#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python3.12}"
VENV_DIR="${VENV_DIR:-.venv}"

if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
  echo "error: ${PYTHON_BIN} not found. Harbor requires Python >= 3.12." >&2
  exit 1
fi

"${PYTHON_BIN}" -m venv "${VENV_DIR}"
source "${VENV_DIR}/bin/activate"
python -m pip install --upgrade pip

if [[ -n "${HARBOR_SOURCE_DIR:-}" ]]; then
  python -m pip install -e "${HARBOR_SOURCE_DIR}"
else
  python -m pip install harbor
fi

echo "Harbor runtime installed in ${VENV_DIR}."
echo "Use: source ${VENV_DIR}/bin/activate"
