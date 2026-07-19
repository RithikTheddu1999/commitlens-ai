#!/usr/bin/env sh
set -eu

ROOT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
# shellcheck disable=SC1091
. "$ROOT_DIR/scripts/_env.sh"

# Load the real .env first so its values win; .env.example only fills in defaults
# for variables the user did not set (load_env_file keeps the first value seen).
load_env_file "$ROOT_DIR/backend/api/.env"
load_env_file "$ROOT_DIR/backend/api/.env.example"

export APP_MODE="${APP_MODE:-demo}"
export LLM_PROVIDER="${LLM_PROVIDER:-mock}"
export SQLITE_DB_PATH="${SQLITE_DB_PATH:-local.db}"
export BACKEND_HOST="${BACKEND_HOST:-127.0.0.1}"
export BACKEND_PORT="${BACKEND_PORT:-8000}"
export BACKEND_CORS_ORIGINS="${BACKEND_CORS_ORIGINS:-http://127.0.0.1:3000,http://localhost:3000}"
export BACKEND_RELOAD="${BACKEND_RELOAD:-0}"

cd "$ROOT_DIR/backend/api"
if [ -x "$ROOT_DIR/backend/api/.venv/bin/python" ]; then
  PYTHON="$ROOT_DIR/backend/api/.venv/bin/python"
else
  PYTHON=python3
fi

if [ "$BACKEND_RELOAD" = "1" ]; then
  exec "$PYTHON" -m uvicorn main:app --host "$BACKEND_HOST" --port "$BACKEND_PORT" --reload
fi

exec "$PYTHON" -m uvicorn main:app --host "$BACKEND_HOST" --port "$BACKEND_PORT"
