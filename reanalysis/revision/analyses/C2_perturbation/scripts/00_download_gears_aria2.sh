#!/usr/bin/env bash
# Resume/accelerate a GEARS Dataverse download with aria2c (8 connections); same URL as 00_download_gears.sh.
# usage: 00_download_gears_aria2.sh <name> <dataverse_file_id>
set -u
C=/path/to/cellcleanroom_work/work/revision/C2_perturbation
n=$1; id=$2
cd $C/data/gears_dataverse/$n
date -u +"start %Y-%m-%dT%H:%M:%SZ"
aria2c -c -x 8 -s 8 -k 8M --user-agent=curl/8 --max-tries=10 --retry-wait=5 --summary-interval=60 --console-log-level=warn -o $n.zip https://dataverse.harvard.edu/api/access/datafile/$id
echo "aria2_exit $?"
date -u +"end %Y-%m-%dT%H:%M:%SZ"
ls -l $n.zip; md5sum $n.zip; sha256sum $n.zip
echo DOWNLOAD_DONE
