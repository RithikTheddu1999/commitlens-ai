#!/usr/bin/env sh
set -eu

ROOT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)

if [ -x "$ROOT_DIR/backend/api/.venv/bin/python" ]; then
  PYTHON="$ROOT_DIR/backend/api/.venv/bin/python"
else
  PYTHON=python3
fi

APP_MODE=demo LLM_PROVIDER=mock "$PYTHON" - <<'PY'
import json
import sys
from pathlib import Path

root = Path.cwd()
api_dir = root / "backend" / "api"
sys.path.insert(0, str(api_dir))

from database import SessionLocal, initialize_database
from main import run_complete_demo_case

initialize_database()
db = SessionLocal()
try:
    payload = run_complete_demo_case(db)
finally:
    db.close()

summary_keys = [
    "status",
    "case_id",
    "company",
    "app_mode",
    "external_calls_made",
    "documents_loaded",
    "missing_documents",
    "expected_status_counts",
    "actual_status_counts",
    "matches_expected",
    "disabled_components",
    "mocked_components",
    "stored_timeline",
]
print(json.dumps({key: payload[key] for key in summary_keys}, indent=2))
PY
