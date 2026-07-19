#!/usr/bin/env sh
set -eu

ROOT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
# shellcheck disable=SC1091
. "$ROOT_DIR/scripts/_env.sh"

# Load real env files first so their values win (load_env_file keeps the first
# value seen); .env.example only fills in defaults for anything left unset.
load_env_file "$ROOT_DIR/frontend/.env.local"
load_env_file "$ROOT_DIR/frontend/.env"
load_env_file "$ROOT_DIR/frontend/.env.example"

export NEXT_PUBLIC_APP_MODE="${NEXT_PUBLIC_APP_MODE:-demo}"
export NEXT_PUBLIC_API_BASE_URL="${NEXT_PUBLIC_API_BASE_URL:-http://127.0.0.1:8000}"
export NEXT_PUBLIC_DEMO_VIDEO_URL="${NEXT_PUBLIC_DEMO_VIDEO_URL:-/landing.mp4}"
export FRONTEND_HOST="${FRONTEND_HOST:-127.0.0.1}"
export FRONTEND_PORT="${FRONTEND_PORT:-3000}"

if ! command -v bun >/dev/null 2>&1; then
  echo "bun is required because frontend/bun.lock is the committed lockfile." >&2
  echo "Install Bun, then run: cd frontend && bun install --frozen-lockfile" >&2
  exit 127
fi

cd "$ROOT_DIR/frontend"

if [ ! -x "$ROOT_DIR/frontend/node_modules/.bin/next" ]; then
  echo "frontend dependencies are not installed." >&2
  echo "Run: cd frontend && bun install --frozen-lockfile" >&2
  exit 127
fi

exec bun dev --hostname "$FRONTEND_HOST" --port "$FRONTEND_PORT"
