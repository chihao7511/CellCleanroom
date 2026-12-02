#!/bin/bash
# Detached launch of the serial encoder driver. Usage: launch_encoders.sh gate|lung
# Safe to rerun: completed jobs are skipped, incomplete jobs resume at batch level.
set -euo pipefail
D=/path/to/cellcleanroom_work/work/revision/D_lung_encoders
MODE="$1"
cd "$D"
LOG="logs/driver_${MODE}_$(date -u +%Y%m%dT%H%M%S).log"
nohup setsid /usr/bin/python3 -B scripts/pipeline_encoders.py "$MODE" > "$LOG" 2>&1 < /dev/null &
echo "driver pid $! log $D/$LOG"
