#!/bin/bash
# Detached launch of the E2 driver (resumes in place; finished units are never run again).
set -euo pipefail
E=/path/to/cellcleanroom_work/work/revision/E2_expression_factorial
cd "$E"
LOG="logs/driver_$(date -u +%Y%m%dT%H%M%S).log"
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nohup setsid python -B scripts/driver.py > "$LOG" 2>&1 < /dev/null &
echo "driver pid $! log $E/$LOG"
