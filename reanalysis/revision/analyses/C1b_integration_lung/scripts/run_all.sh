#!/bin/bash
# C1b detached launcher (new in C1b; replaces C1's relaunch/handover/stop helpers, which are not used here).
# One resumable driver invocation at a time (flock; C1 deviation OP1 was a second driver on the same CPUs), then the
# bookkeeping finalisation. Everything runs on the server; nothing depends on an SSH session.
# usage: setsid nohup bash scripts/run_all.sh <lo-hi (8 CPUs)> > logs/run_all.out 2>&1 < /dev/null &
set -u
R=/path/to/cellcleanroom_work/work/as_revision_20261102
C=$R/revision/C1b_integration_lung; PY=$R/revision/envs/C1/bin/python
CPUS=${1:?cpu range lo-hi}; lo=${CPUS%-*}; hi=${CPUS#*-}
if [ $((hi - lo + 1)) -gt 8 ]; then echo "more than 8 CPUs requested; refusing"; exit 2; fi
cd $C || exit 2
mkdir -p logs
exec 9> logs/DRIVER.lock
if ! flock -n 9; then echo "$(date -u +%FT%TZ) another C1b driver (or its units) holds logs/DRIVER.lock; not launching"; exit 1; fi
want=$(head -1 PROTOCOL.sha256 | cut -d" " -f1); have=$(sha256sum PROTOCOL.md | cut -d" " -f1)
if [ "$want" != "$have" ]; then echo "PROTOCOL.md differs from PROTOCOL.sha256; refusing"; exit 3; fi
for f in 08_assemble.py 09_receipt.py 11_print_summary.py 12_finalize.sh; do [ -s scripts/$f ] || { echo "missing scripts/$f"; exit 4; }; done
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
echo "$(date -u +%FT%TZ) run_all start cpus=$CPUS pid=$$ load=$(cut -d' ' -f1-3 /proc/loadavg)"
taskset -c $CPUS $PY scripts/10_run_cohort.py --cohort lung --cpus $CPUS --stages build,full,resample --resamples 1-20 >> logs/10_driver_lung.log 2>&1
rc=$?
echo "$(date -u +%FT%TZ) driver exit code $rc"
bash scripts/12_finalize.sh $lo >> logs/12_finalize.log 2>&1
frc=$?
echo "$(date -u +%FT%TZ) finalize exit code $frc"
printf '{"utc": "%s", "driver_returncode": %d, "finalize_returncode": %d, "cpus": "%s"}\n' "$(date -u +%FT%TZ)" $rc $frc "$CPUS" >> logs/RUN_ALL_DONE.jsonl
