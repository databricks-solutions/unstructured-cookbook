#!/bin/bash
# Build the React UI into backend/static, upload backend/ (FastAPI + static build), deploy the app.
# Only backend/ is uploaded, so the Apps build runs `pip install` only (no npm on the platform).
set -euo pipefail
PROFILE="${PROFILE:-DEFAULT}"   # Databricks CLI profile, e.g. PROFILE=my-workspace ./deploy.sh
APP="${APP:-unstructured-cookbook}"
HERE="$(cd "$(dirname "$0")" && pwd)"
WS="/Workspace/Users/$(databricks current-user me -p "$PROFILE" -o json | python3 -c 'import json,sys; print(json.load(sys.stdin)["userName"])')/unstructured_cookbook/webapp/backend"

echo "==> building UI"
(cd "$HERE/frontend" && npm ci --silent && npm run build)

echo "==> copying notebooks (for the per-recipe notebook link)"
rm -rf "$HERE/backend/notebooks" && mkdir -p "$HERE/backend/notebooks"
cp -R "$HERE"/../notebooks/[0-9][0-9]_* "$HERE/backend/notebooks/"
find "$HERE/backend/notebooks" -name "*.py" -exec sh -c 'mv "$1" "${1%.py}.txt"' _ {} \;

echo "==> uploading $HERE/backend -> $WS"
databricks workspace import-dir "$HERE/backend" "$WS" --overwrite -p "$PROFILE" >/dev/null

echo "==> deploying $APP"
databricks apps deploy "$APP" --source-code-path "$WS" -p "$PROFILE" -o json \
  | python3 -c 'import json,sys; d=json.load(sys.stdin); print(d.get("status",{}).get("state"), d.get("status",{}).get("message",""))'
databricks apps get "$APP" -p "$PROFILE" -o json | python3 -c 'import json,sys; print("URL:", json.load(sys.stdin)["url"])'
