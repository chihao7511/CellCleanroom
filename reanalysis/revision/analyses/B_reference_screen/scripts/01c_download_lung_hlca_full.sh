#!/usr/bin/env bash
# Batch 2 single asset (lung_hlca_full): same procedure as 01_download_assets.sh; secondary object (label-transferred extension).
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
9f222629-9e39-47d0-b83f-e08d610c7479 5f863718-02a6-46cb-83e7-52be988b915b lung_hlca_full
LIST
echo ALL_DONE
