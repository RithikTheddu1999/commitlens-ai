#!/usr/bin/env sh
set -eu

ROOT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)

export APP_MODE="${APP_MODE:-demo}"
export LLM_PROVIDER="${LLM_PROVIDER:-mock}"
export NEXT_PUBLIC_APP_MODE="${NEXT_PUBLIC_APP_MODE:-demo}"
export NEXT_PUBLIC_API_BASE_URL="${NEXT_PUBLIC_API_BASE_URL:-http://127.0.0.1:8000}"
export BACKEND_CORS_ORIGINS="${BACKEND_CORS_ORIGINS:-http://127.0.0.1:3000,http://localhost:3000}"
export DEMO_EVENT_DELAY_SECONDS="${DEMO_EVENT_DELAY_SECONDS:-0.08}"
export FRONTEND_HOST="${FRONTEND_HOST:-127.0.0.1}"
export FRONTEND_PORT="${FRONTEND_PORT:-3000}"
export BACKEND_HOST="${BACKEND_HOST:-127.0.0.1}"
export BACKEND_PORT="${BACKEND_PORT:-8000}"

echo "Starting CommitLens AI demo."
echo "Frontend: http://$FRONTEND_HOST:$FRONTEND_PORT"
echo "Backend:  http://$BACKEND_HOST:$BACKEND_PORT"
echo "Mode:     APP_MODE=$APP_MODE LLM_PROVIDER=$LLM_PROVIDER"

exec "$ROOT_DIR/scripts/dev-all.sh"
