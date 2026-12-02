#!/usr/bin/env bash
# Batch 2 single asset (gut_extended_plus_18485genes): same procedure as 01_download_assets.sh; secondary object (label-transferred extension).
set -u
B=/path/to/cellcleanroom_work/work/revision/B_reference_screen
# dataset_id  dataset_version_id  tag
while read -r DID VID TAG; do
  [ -z "$DID" ] && continue
  D=$B/data/h5ad/${TAG}__${DID}
  mkdir -p "$D"
  URL=https://datasets.cellxgene.cziscience.com/${VID}.h5ad
  echo "[$(date -u +%FT%TZ)] START $TAG $URL"
  curl -sS -L --fail --retry 5 --retry-delay 10 -C - -o "$D/${VID}.h5ad" -D "$D/${VID}.headers.txt" "$URL"
  echo "[$(date -u +%FT%TZ)] curl_exit=$? size=$(stat -c %s "$D/${VID}.h5ad")"
  sha256sum "$D/${VID}.h5ad" | tee "$D/${VID}.h5ad.sha256"
  echo "[$(date -u +%FT%TZ)] DONE $TAG"
done <<LIST
19053a82-9c89-4fb8-bd19-d7b1800b0b7b 757945c8-a916-431d-aceb-1afbc80a7c55 gut_extended_plus_18485genes
LIST
echo ALL_DONE
