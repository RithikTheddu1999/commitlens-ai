#!/usr/bin/env sh
set -u

# Authoritative lint for CommitLens AI.
# Backend: ruff (lint + import order) and mypy (type-check) via the API venv.
# Frontend: eslint via bun, when available.

ROOT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
API_DIR="$ROOT_DIR/backend/api"
status=0

if [ -x "$API_DIR/.venv/bin/ruff" ]; then
  echo "== ruff =="
  (cd "$API_DIR" && ./.venv/bin/ruff check .) || status=1
else
  echo "Skipping backend ruff: install dev tooling with"
  echo "  $API_DIR/.venv/bin/pip install -r $API_DIR/requirements-dev.txt"
  status=1
fi

if [ -x "$API_DIR/.venv/bin/mypy" ]; then
  echo "== mypy =="
  (cd "$API_DIR" && ./.venv/bin/mypy .) || status=1
else
  echo "Skipping backend mypy: install dev tooling with"
  echo "  $API_DIR/.venv/bin/pip install -r $API_DIR/requirements-dev.txt"
  status=1
fi

if command -v bun >/dev/null 2>&1 && [ -d "$ROOT_DIR/frontend/node_modules" ]; then
  echo "== frontend eslint =="
  (cd "$ROOT_DIR/frontend" && bun run lint) || status=1
else
  echo "Skipping frontend lint: bun and frontend/node_modules are required."
fi

exit "$status"
