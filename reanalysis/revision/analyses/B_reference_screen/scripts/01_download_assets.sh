#!/usr/bin/env bash
# Sequential download of CELLxGENE Discover H5AD assets (version-pinned URLs). Metadata-only screen: files are only read for obs/var/uns.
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
066943a2-fdac-4b29-b348-40cede398e4e 688185ad-11c2-4172-a53a-f4f1f4076860 lung_hlca_core
bb0818d3-474e-44f4-a82a-169f3c62c94c b801706d-6345-4af2-b3fe-8e30e0e6150b gut_healthy_reference
e6aaf5a4-16e9-4ea6-9733-4eafd4e473d3 8b6c3914-0505-40a5-a241-a9390759f7ac gut_extended_allgenes
LIST
echo ALL_DONE
