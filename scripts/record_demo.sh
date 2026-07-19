#!/usr/bin/env sh
set -eu

ROOT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
OUTPUT="$ROOT_DIR/backend/api/demo_fixtures/asteria_commerce_group/recorded_demo_run.json"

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
output_path = root / "backend" / "api" / "demo_fixtures" / "asteria_commerce_group" / "recorded_demo_run.json"
sys.path.insert(0, str(api_dir))

from database import SessionLocal, initialize_database
from main import run_complete_demo_case
from fastapi.encoders import jsonable_encoder

FIXED_RUN_ID = "recorded_asteria_demo_success"
FIXED_BASE_TIME = "2027-02-15T15:00:00Z"
stable_ids = {
    "audit_": {},
    "tool_": {},
    "check_": {},
}


def stable_string(value):
    if value.startswith("run_"):
        return FIXED_RUN_ID
    if value.startswith("report_run_"):
        return "report_recorded_asteria_demo_success"
    for prefix, mapping in stable_ids.items():
        if value.startswith(prefix):
            if value not in mapping:
                mapping[value] = f"{prefix}recorded_{len(mapping) + 1:03d}"
            return mapping[value]
    return value


def normalize(value):
    if isinstance(value, list):
        return [normalize(item) for item in value]
    if isinstance(value, dict):
        normalized = {}
        for key, item in value.items():
            if key == "run_id":
                normalized[key] = FIXED_RUN_ID
            elif key in {"created_at", "updated_at", "generated_at", "verified_at"}:
                normalized[key] = FIXED_BASE_TIME
            elif isinstance(item, str):
                normalized[key] = stable_string(item)
            else:
                normalized[key] = normalize(item)
        return normalized
    if isinstance(value, str):
        return stable_string(value)
    return value


initialize_database()
db = SessionLocal()
try:
    payload = run_complete_demo_case(db)
finally:
    db.close()

payload = normalize(jsonable_encoder(payload))
payload["execution_option"] = "recorded_demonstration_replay"
payload["recorded_demonstration"] = True
payload["display_label"] = "Recorded Demonstration"
payload["recorded_at"] = FIXED_BASE_TIME
payload["replay_disclosure"] = (
    "This file is a saved successful CommitLens AI demo event log. "
    "It is replayed for interviews and does not represent a live AI execution."
)

output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
print(f"Recorded demonstration written to {output_path}")
PY
