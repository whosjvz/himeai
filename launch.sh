#!/usr/bin/env bash
# HimeAI launcher: one command to start the app. Sets up .venv on first run.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

VENV="$ROOT/.venv"
STAMP="$VENV/.himeai-requirements.sha256"

needs_install=0
if [ ! -x "$VENV/bin/python" ] || [ ! -f "$STAMP" ]; then
  needs_install=1
elif [ "$(sha256sum "$ROOT/requirements.txt" | awk '{print $1}')" != "$(cat "$STAMP")" ]; then
  needs_install=1
elif ! "$VENV/bin/python" -c 'import textual, rich, requests' >/dev/null 2>&1; then
  needs_install=1
fi

if [ "$needs_install" = 1 ]; then
  "$ROOT/install.sh"
fi

exec "$VENV/bin/python" -m himeai "$@"
