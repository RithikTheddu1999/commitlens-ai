#!/usr/bin/env sh
set -eu

ROOT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
BACKEND_HOST="${BACKEND_HOST:-127.0.0.1}"
BACKEND_PORT="${BASELINE_BACKEND_PORT:-8010}"
SMOKE_DB="${BASELINE_SQLITE_DB_PATH:-$ROOT_DIR/backend/api/baseline-smoke.db}"
HEALTH_URL="http://$BACKEND_HOST:$BACKEND_PORT/health"

if [ -x "$ROOT_DIR/backend/api/.venv/bin/python" ]; then
  PYTHON="$ROOT_DIR/backend/api/.venv/bin/python"
else
  PYTHON=python3
fi

if ! command -v bun >/dev/null 2>&1; then
  echo "bun is required for the frontend build smoke test." >&2
  exit 127
fi

if [ ! -x "$ROOT_DIR/frontend/node_modules/.bin/next" ]; then
  echo "frontend dependencies are not installed." >&2
  echo "Run: cd frontend && bun install --frozen-lockfile" >&2
  exit 127
fi

APP_MODE=demo \
LLM_PROVIDER=mock \
DATABASE_URL= \
SQLITE_DB_PATH="$SMOKE_DB" \
BACKEND_CORS_ORIGINS="http://127.0.0.1:3000,http://localhost:3000" \
"$PYTHON" -m uvicorn main:app --host "$BACKEND_HOST" --port "$BACKEND_PORT" \
  --app-dir "$ROOT_DIR/backend/api" &
BACKEND_PID=$!

cleanup() {
  kill "$BACKEND_PID" >/dev/null 2>&1 || true
}
trap cleanup EXIT INT TERM

i=0
while [ "$i" -lt 30 ]; do
  if "$PYTHON" - "$HEALTH_URL" <<'PY'
import json
import sys
import urllib.request

try:
    with urllib.request.urlopen(sys.argv[1], timeout=1) as response:
        data = json.load(response)
    assert data["status"] == "ok"
    assert data["application_mode"] == "demo"
    assert data["database"]["connected"] is True
    assert data["model_provider"]["effective_provider"] == "mock"
except Exception:
    sys.exit(1)
PY
  then
    break
  fi
  i=$((i + 1))
  sleep 1
done

if [ "$i" -ge 30 ]; then
  echo "backend health check did not pass within 30 seconds" >&2
  exit 1
fi

"$PYTHON" - "http://$BACKEND_HOST:$BACKEND_PORT/propositions" <<'PY'
import json
import sys
import urllib.request

with urllib.request.urlopen(sys.argv[1], timeout=5) as response:
    data = json.load(response)

assert len(data) >= 2, "expected deterministic seed propositions"
assert any("Demo seed data" in (item.get("verdictReasoning") or "") for item in data)
PY

cd "$ROOT_DIR/frontend"
NEXT_PUBLIC_APP_MODE=demo \
NEXT_PUBLIC_API_BASE_URL="http://$BACKEND_HOST:$BACKEND_PORT" \
NEXT_PUBLIC_DEMO_VIDEO_URL=/landing.mp4 \
bun run build

echo "baseline smoke test passed"
