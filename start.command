#!/bin/bash
# Starts TEM-AtomTrace in its own Python environment (.venv inside this folder).
# The packages are installed there, never into the system Python. Delete the .venv folder to start fresh.
cd "$(dirname "$0")" || exit 1

PY=python3
if ! command -v "$PY" >/dev/null 2>&1; then
  echo "Python 3 was not found. Install Python 3.9 or newer from https://www.python.org and try again."
  read -r -p "Press Enter to close." _; exit 1
fi
if ! "$PY" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 9) else 1)'; then
  echo "TEM-AtomTrace needs Python 3.9 or newer (found $("$PY" --version 2>&1))."
  read -r -p "Press Enter to close." _; exit 1
fi

if [ ! -x .venv/bin/python ]; then
  echo "First start: creating the Python environment in .venv (one time, about a minute)..."
  "$PY" -m venv .venv || { echo "Could not create the environment (on Linux: install the python3-venv package)."; read -r -p "Press Enter to close." _; exit 1; }
fi

# (Re)install the packages only when requirements.txt changed since the last install.
STAMP=.venv/.requirements-installed
if [ ! -f "$STAMP" ] || ! cmp -s requirements.txt "$STAMP"; then
  echo "Installing the required packages into .venv..."
  .venv/bin/python -m pip install -q --upgrade pip && .venv/bin/python -m pip install -q -r requirements.txt \
    && cp requirements.txt "$STAMP" \
    || { echo "Package installation failed (check the internet connection)."; read -r -p "Press Enter to close." _; exit 1; }
fi

exec .venv/bin/python server.py "$@"
