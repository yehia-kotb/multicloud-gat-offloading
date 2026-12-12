#!/usr/bin/env bash
# Download parts of the Google cluster trace 2011 (version 2).
# The bucket is public, so no Google account is needed.
#
# Usage:  bash scripts/download_google_trace.sh [NUM_PARTS] [OUT_DIR]
#   NUM_PARTS  how many of the 500 parts to fetch (default 1)
#   OUT_DIR    where to save them (default data/google2011)
#
# Trace documentation and terms of use:
#   https://github.com/google/cluster-data
set -euo pipefail

NUM_PARTS="${1:-1}"
OUT_DIR="${2:-data/google2011}"
BASE="https://storage.googleapis.com/clusterdata-2011-2"

mkdir -p "$OUT_DIR/task_events" "$OUT_DIR/task_constraints"
for ((i = 0; i < NUM_PARTS; i++)); do
  part=$(printf "part-%05d-of-00500.csv.gz" "$i")
  for table in task_events task_constraints; do
    dest="$OUT_DIR/$table/$part"
    if [[ -s "$dest" ]]; then
      echo "exists: $dest"
    else
      echo "downloading $table/$part"
      curl -fL --retry 3 -o "$dest" "$BASE/$table/$part"
    fi
  done
done
echo "Done. Files are in $OUT_DIR"
