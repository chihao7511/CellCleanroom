#!/bin/bash
# Start or resume the E1b driver (detached; finished units are never refitted).
cd "$(dirname "$0")/.." || exit 1
PY=/path/to/cellcleanroom_work/venv-geneformer/bin/python
stamp=$(date -u +%Y%m%dT%H%M%S)
nohup setsid $PY -B scripts/e1b_driver.py > logs/driver_$stamp.log 2>&1 < /dev/null &
echo started driver, log logs/driver_$stamp.log
