#!/bin/bash
# C1 step 12: bookkeeping only (assemble tables, print summary, write receipt). Single CPU, no metric is recomputed.
set -euo pipefail
R=/path/to/cellcleanroom_work/work/as_revision_20261102
C=$R/revision/C1_integration; PY=$R/revision/envs/C1/bin/python
cd $C/scripts
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
taskset -c 96 $PY 08_assemble.py 2>&1 | grep -v -i warn
taskset -c 96 $PY 11_print_summary.py > $C/results/tables/C1_summary_print.txt 2>/dev/null
taskset -c 96 $PY 09_receipt.py 2>&1 | grep -v -i warn
echo FINALIZE_DONE
