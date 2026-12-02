#!/bin/bash
# usage: bash notes/web/build.sh <unit md> <out html> <title> <crumb> <storage key>
# Embeds a notes markdown file into a self-rendering HTML page (marked from cdnjs) for reading on a tablet.
set -euo pipefail
D=$(dirname "$0")
MD=$1; OUT=$2; TITLE=$3; CRUMB=$4; KEY=$5
grep -q '</script' "$MD" && { echo "markdown contains </script, abort" >&2; exit 1; }
{
  sed -e "s|__TITLE__|$TITLE|" -e "s|__CRUMB__|$CRUMB|" "$D/template_head.html"
  cat "$MD"
  sed -e "s|__KEY__|$KEY|" "$D/template_tail.html"
} > "$OUT"
echo "$OUT"
