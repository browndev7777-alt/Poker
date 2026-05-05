#!/bin/bash
# upstream_sync_check.sh
#
# Detects new patches on the upstream Poker44 fork
# (https://github.com/danyloooah-web/Poker) that have NOT yet been mirrored
# into this clone. It prints:
#
#   1. New commits on upstream/main since the last recorded sync point
#   2. File-level diff stat between the last sync point and upstream/main
#   3. The full upstream patch (the small set of net changes upstream made,
#      independent of our renamed variables) — this is what you actually
#      want to read and port into our fork
#
# This script never merges anything. After reading the patch you decide
# how to apply it (Path 1: hand-port into renamed code; Path 2: take
# upstream's version and re-apply your cosmetic changes if you still
# want them).
#
# Usage:
#   bash scripts/admin/upstream_sync_check.sh
#
# Optional flags:
#   --files-only        Skip the full patch dump; just list changed files.
#   --record            Save the current upstream HEAD as the new "last
#                       synced" reference (do this AFTER you have actually
#                       finished applying upstream's changes).
#
set -eu

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

STATE_FILE=".last_upstream_sync"
UPSTREAM_REMOTE="upstream"
UPSTREAM_BRANCH="main"

if ! git remote get-url "$UPSTREAM_REMOTE" >/dev/null 2>&1; then
  echo "ERROR: '$UPSTREAM_REMOTE' remote is not configured. Run:"
  echo "  git remote add upstream https://github.com/danyloooah-web/Poker.git"
  exit 1
fi

FILES_ONLY=0
RECORD=0
for arg in "$@"; do
  case "$arg" in
    --files-only) FILES_ONLY=1 ;;
    --record)     RECORD=1 ;;
    *)            echo "Unknown flag: $arg"; exit 1 ;;
  esac
done

echo "[1/4] Fetching $UPSTREAM_REMOTE/$UPSTREAM_BRANCH ..."
git fetch "$UPSTREAM_REMOTE" "$UPSTREAM_BRANCH" --quiet

CURRENT_UPSTREAM="$(git rev-parse "$UPSTREAM_REMOTE/$UPSTREAM_BRANCH")"

if [[ -f "$STATE_FILE" ]]; then
  LAST_SYNCED="$(cat "$STATE_FILE" | head -1 | tr -d '[:space:]')"
else
  # First run: assume the commit we originally cloned from is "last synced"
  # so the first invocation shows the diff vs that point.
  LAST_SYNCED="5d8f743d337a27e8ab88574c69758640a200bc1d"
  echo "  (no $STATE_FILE found; using the original clone-point as reference: $LAST_SYNCED)"
fi

echo "  last synced upstream commit : $LAST_SYNCED"
echo "  current upstream commit     : $CURRENT_UPSTREAM"

if [[ "$LAST_SYNCED" == "$CURRENT_UPSTREAM" ]]; then
  echo
  echo "[OK] Upstream has NOT moved. Nothing to upgrade."
  exit 0
fi

echo
echo "[2/4] New upstream commits since last sync:"
git log --pretty=format:'  %h  %ad  %s' --date=short \
  "$LAST_SYNCED..$UPSTREAM_REMOTE/$UPSTREAM_BRANCH" 2>/dev/null \
  || echo "  (could not produce commit log -- shallow clone or unrelated history?)"

echo
echo
echo "[3/4] File-level diff stat (only files upstream changed in their own history):"
git diff --stat "$LAST_SYNCED" "$UPSTREAM_REMOTE/$UPSTREAM_BRANCH"

if [[ "$FILES_ONLY" -eq 1 ]]; then
  echo
  echo "(--files-only requested; skipping full patch dump.)"
else
  echo
  echo "[4/4] FULL upstream patch (only the net change upstream made):"
  echo "      Read this. This is what you need to port into our fork."
  echo "      ----------------------------------------------------"
  git diff "$LAST_SYNCED" "$UPSTREAM_REMOTE/$UPSTREAM_BRANCH"
fi

if [[ "$RECORD" -eq 1 ]]; then
  echo "$CURRENT_UPSTREAM" > "$STATE_FILE"
  echo
  echo "[recorded] $STATE_FILE updated to $CURRENT_UPSTREAM"
  echo "   (commit + push this file along with your ported changes so the"
  echo "    next sync check starts from the new reference point)"
fi

echo
echo "DONE. Next steps after reading the patch:"
echo "  1. Edit the affected files in this repo, applying upstream's logic"
echo "     changes by hand (preserving your variable names + comments)."
echo "  2. Run any tests / smoke checks you have."
echo "  3. Commit + push to YOUR fork:"
echo "        git add -A && git commit -m \"Sync from upstream <short-sha>\""
echo "        git push origin main"
echo "  4. Re-run this script with --record to mark the sync as complete."
echo "  5. Restart miners so the new manifest commit propagates:"
echo "        pm2 restart poker44_miner1 poker44_miner2 poker44_miner3"
