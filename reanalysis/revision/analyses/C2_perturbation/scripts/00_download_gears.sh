#!/usr/bin/env bash
# Download GEARS-processed Perturb-seq objects (Harvard Dataverse) used by Ahlmann-Eltze et al. 2025.
# usage: 00_download_gears.sh <name> <dataverse_file_id>
set -u
C=/path/to/cellcleanroom_work/work/revision/C2_perturbation
n=$1; id=$2
mkdir -p $C/data/gears_dataverse/$n
cd $C/data/gears_dataverse/$n
date -u +"start %Y-%m-%dT%H:%M:%SZ"
curl -sSL -A curl/8 --retry 8 --retry-delay 5 -C - -o $n.zip https://dataverse.harvard.edu/api/access/datafile/$id
echo "curl_exit $?"
date -u +"end %Y-%m-%dT%H:%M:%SZ"
ls -l $n.zip; md5sum $n.zip; sha256sum $n.zip
echo DOWNLOAD_DONE
