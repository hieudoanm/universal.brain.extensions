#!/usr/bin/env bash
# Download CI screenshot artifacts from GitHub Actions.
#
#   ./assets/get-screenshots.sh              # latest completed ci-release run on master
#                                             # (release job may fail after e2e — artifacts still upload)
#   ./assets/get-screenshots.sh <run-id>     # a specific run
#   ./assets/get-screenshots.sh --branch <b> # latest successful run on a branch
#
# Downloads:
#   desktop-screenshots    -> assets/screenshots/e2e/  (mocked-IPC workspace shots, 01-*.png …)
#   desktop-app-screenshot -> assets/screenshots/app/  (real Tauri window under Xvfb)
#
# Requires: gh (authenticated), unzip (gh handles it).

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="$REPO_ROOT/assets/screenshots"
WORKFLOW="ci-release.yaml"
BRANCH="master"
RUN_ID=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --branch) BRANCH="$2"; shift 2 ;;
    -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
    *) RUN_ID="$1"; shift ;;
  esac
done

if [[ -z "$RUN_ID" ]]; then
  RUN_ID="$(gh run list --workflow "$WORKFLOW" --branch "$BRANCH" \
    --status completed --limit 1 --json databaseId -q '.[0].databaseId')"
  [[ -n "$RUN_ID" ]] || { echo "no completed $WORKFLOW run on $BRANCH" >&2; exit 1; }
fi

echo "downloading artifacts from run $RUN_ID …"

for spec in "desktop-screenshots:e2e" "desktop-app-screenshot:app"; do
  artifact="${spec%%:*}"; sub="${spec##*:}"
  dest="$OUT_DIR/$sub"
  mkdir -p "$dest"
  if gh run download "$RUN_ID" --name "$artifact" --dir "$dest" 2>/dev/null; then
    echo "  $artifact -> $dest"
  else
    echo "  $artifact not found on run $RUN_ID (skipped)" >&2
  fi
done

echo
echo "screenshots in $OUT_DIR"
find "$OUT_DIR" -type f | sort
