#!/bin/bash
# Detached watcher: when scoring is complete, write RECEIPT.json (09_finalize.py). Negligible CPU.
set -euo pipefail
D=/path/to/cellcleanroom_work/work/revision/D_lung_encoders
PY=python
cd "$D"
nohup setsid bash -c "
  while [ ! -f results/tables/COMPLETE.json ]; do sleep 120; done
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 $PY -B scripts/09_finalize.py
" > "logs/finalize_watch_$(date -u +%Y%m%dT%H%M%S).log" 2>&1 < /dev/null &
echo "finalize watcher pid $!"
