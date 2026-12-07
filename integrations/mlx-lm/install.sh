#!/bin/sh
# Add LittleBit to a clone of ml-explore/mlx-lm.
#   sh integrations/mlx-lm/install.sh /path/to/mlx-lm
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
TARGET=${1:?usage: install.sh /path/to/mlx-lm}
BASE=$(cat "$HERE/BASE_COMMIT")
if [ "$(git -C "$TARGET" rev-parse HEAD)" != "$BASE" ]; then
  echo "note: tested on mlx-lm $BASE; the patch may need changes on other commits"
fi
git -C "$TARGET" apply --check "$HERE/mlx-lm.patch"
git -C "$TARGET" apply "$HERE/mlx-lm.patch"
(cd "$HERE/files" && find . -type f) | while read -r f; do
  mkdir -p "$TARGET/$(dirname "$f")"
  cp "$HERE/files/$f" "$TARGET/$f"
done
echo "LittleBit added to $TARGET. Next: pip install -e \"$TARGET\" && python -m unittest tests.test_littlebit"
