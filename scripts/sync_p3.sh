#!/usr/bin/env bash
# Copy a pinned commit of Project 3 (representational-learning-agent) into tools/p3/.
#
#   scripts/sync_p3.sh <commit>            # e.g. scripts/sync_p3.sh 362ed67
#
# Read-only on P3: uses `git archive`, which reads the commit from P3's object store and never
# touches P3's working tree, index, or branches. Copies only what the P4 adapter runs (scripts/,
# bin/, requirements.txt, the data descriptions); never P3's docs/, CLAUDE.md, README, outputs/,
# cache/, venv/ or reports. Replaces tools/p3/ entirely and records the commit in tools/p3/P3_COMMIT.
set -euo pipefail
[[ $# -eq 1 ]] || { echo "usage: scripts/sync_p3.sh <P3 commit hash>" >&2; exit 2; }
REPO="$(cd "$(dirname "$0")/.." && pwd)"
P3="${P3_DIR:-$REPO/../representational-learning-agent}"
COMMIT="$1"
FULL=$(git -C "$P3" rev-parse --verify "$COMMIT^{commit}") || { echo "ERROR: $COMMIT is not a commit in $P3" >&2; exit 1; }
DEST="$REPO/tools/p3"
TMP=$(mktemp -d)
git -C "$P3" archive "$FULL" scripts bin requirements.txt $(git -C "$P3" ls-tree -r --name-only "$FULL" data | grep 'DATA_DESCRIPTION.md$') | tar -x -C "$TMP"
for banned in docs CLAUDE.md README.md outputs cache venv reports longleaf; do
  [[ ! -e "$TMP/$banned" ]] || { echo "ERROR: $banned would be copied" >&2; exit 1; }
done
rm -rf "$DEST"
mkdir -p "$(dirname "$DEST")"
mv "$TMP" "$DEST"
echo "$FULL" > "$DEST/P3_COMMIT"
echo "synced P3 $FULL into tools/p3/ ($(find "$DEST" -type f | wc -l | tr -d ' ') files)"
echo "next: venv/bin/pip install -r tools/p3/requirements.txt (if new packages), then run the tests"
