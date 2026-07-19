#!/usr/bin/env sh
set -eu

ROOT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)

if [ -x "$ROOT_DIR/backend/api/.venv/bin/python" ]; then
  PYTHON="$ROOT_DIR/backend/api/.venv/bin/python"
else
  PYTHON=python3
fi

APP_MODE=demo LLM_PROVIDER=mock "$PYTHON" - <<'PY'
import sys
from pathlib import Path

root = Path.cwd()
api_dir = root / "backend" / "api"
sys.path.insert(0, str(api_dir))

from database import SessionLocal, initialize_database
from main import _reset_demo_database
from seed_data import seed_if_empty

initialize_database()
db = SessionLocal()
try:
    _reset_demo_database(db)
    seed_if_empty(db)
finally:
    db.close()

print("Demo database reset. APP_MODE=demo and LLM_PROVIDER=mock remain the safe defaults.")
PY
