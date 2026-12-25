#!/bin/sh
# Builds the version that needs no Python or uv, on a Mac:   dist/ID Redactor.app
#                                                on Linux:   dist/ID Redactor/ID Redactor
# Only this computer needs uv for building. Takes about 5 minutes.
set -e
cd "$(dirname "$0")"
export UV_PROJECT_ENVIRONMENT=build/venv
uv sync --frozen --no-dev --group standalone
build/venv/bin/python -m PyInstaller --noconfirm --distpath dist --workpath build/work packaging/idredactor.spec
echo "Ready, see the folder dist."
