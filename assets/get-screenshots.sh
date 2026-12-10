#!/usr/bin/env bash
# Download CI screenshot artifacts from GitHub Actions.
#
#   ./assets/get-screenshots.sh              # newest completed ci-release run on
#                                             # master that actually has the
#                                             # screenshot artifacts
#   ./assets/get-screenshots.sh <run-id>     # a specific run
#   ./assets/get-screenshots.sh --branch <b> # same, on another branch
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

SLUG="$(gh repo view --json nameWithOwner -q .nameWithOwner)"

artifacts_of() {
  gh api "repos/$SLUG/actions/runs/$1/artifacts" --paginate \
    --jq '.artifacts[].name' 2>/dev/null || true
}

if [[ -z "$RUN_ID" ]]; then
  # "completed" includes failed/cancelled runs — a run can complete without the
  # e2e artifact jobs ever succeeding, so pick the newest run that actually
  # uploaded desktop-screenshots rather than just the newest completed one.
  RUN_ID=""
  for candidate in $(gh run list --workflow "$WORKFLOW" --branch "$BRANCH" \
      --status completed --limit 10 --json databaseId -q '.[].databaseId'); do
    if artifacts_of "$candidate" | grep -qx "desktop-screenshots"; then
      RUN_ID="$candidate"
      break
    fi
  done
  [[ -n "$RUN_ID" ]] || { echo "no $WORKFLOW run on $BRANCH has the screenshot artifacts" >&2; exit 1; }
fi

echo "downloading artifacts from run $RUN_ID …"

# gh run download refuses to overwrite existing files ("file exists" zip
# error), so extract into a scratch dir and copy over the destination.
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
AVAILABLE="$(artifacts_of "$RUN_ID")"

for spec in "desktop-screenshots:e2e" "desktop-app-screenshot:app"; do
  artifact="${spec%%:*}"; sub="${spec##*:}"
  dest="$OUT_DIR/$sub"
  mkdir -p "$dest"
  if ! grep -qx "$artifact" <<<"$AVAILABLE"; then
    echo "  $artifact not found on run $RUN_ID (skipped)" >&2
    continue
  fi
  gh run download "$RUN_ID" --name "$artifact" --dir "$TMP/$artifact"
  cp -Rf "$TMP/$artifact/." "$dest/"
  echo "  $artifact -> $dest"
done

echo
echo "screenshots in $OUT_DIR"
find "$OUT_DIR" -type f | sort
