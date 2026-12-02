#!/bin/bash
# C1b step 12 (copy of C1 step 12, paths adapted): bookkeeping only (assemble tables, print summary, write receipt).
# Single pinned CPU, no metric is recomputed. usage: 12_finalize.sh <cpu>
set -euo pipefail
R=/path/to/cellcleanroom_work/work/as_revision_20261102
C=$R/revision/C1b_integration_lung; PY=$R/revision/envs/C1/bin/python; CPU=${1:?cpu}
cd $C/scripts
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export MPLCONFIGDIR=$C/cache/mpl NUMBA_CACHE_DIR=$C/cache/numba
taskset -c $CPU $PY 08_assemble.py 2>&1 | grep -v -i warn
taskset -c $CPU $PY 11_print_summary.py > $C/results/tables/C1b_summary_print.txt 2>/dev/null
(taskset -c $CPU $PY 13_pattern_check.py >> $C/results/tables/C1b_summary_print.txt 2>/dev/null) || echo "PATTERN_CHECK_FAILED (bookkeeping step 13; tables of steps 08/11 are unaffected)"
taskset -c $CPU $PY 09_receipt.py 2>&1 | grep -v -i warn
echo "FINALIZE_DONE $(date -u +%Y-%m-%dT%H:%M:%SZ)"
