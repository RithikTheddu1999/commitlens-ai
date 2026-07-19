#!/usr/bin/env sh
set -u

# Authoritative tests for CommitLens AI.
# Backend: pytest over backend/api/tests via the API venv.
# Frontend: TypeScript type-check via bun, when available.

ROOT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
API_DIR="$ROOT_DIR/backend/api"
status=0

if [ -x "$API_DIR/.venv/bin/python" ]; then
  PYTHON="$API_DIR/.venv/bin/python"
else
  PYTHON=python3
fi

echo "== backend compile =="
"$PYTHON" -m compileall -q "$API_DIR" || status=1

echo "== backend tests =="
if "$PYTHON" -m pytest --version >/dev/null 2>&1; then
  (cd "$API_DIR" && "$PYTHON" -m pytest tests -q) || status=1
else
  # Fall back to stdlib unittest if pytest is not installed.
  (cd "$API_DIR" && "$PYTHON" -m unittest discover -s tests -p "test_*.py") || status=1
fi

if command -v bun >/dev/null 2>&1 && [ -d "$ROOT_DIR/frontend/node_modules" ]; then
  echo "== frontend type-check =="
  (cd "$ROOT_DIR/frontend" && ./node_modules/.bin/tsc --noEmit) || status=1
else
  echo "Skipping frontend type-check: bun and frontend/node_modules are required."
fi

exit "$status"
