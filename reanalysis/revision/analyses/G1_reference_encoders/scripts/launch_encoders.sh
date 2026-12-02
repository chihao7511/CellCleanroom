#!/bin/bash
# Detached launch of the serial G1 encoder driver, pinned to 8 cores. Usage: launch_encoders.sh gate|ref
# Safe to rerun: verified jobs are skipped, incomplete jobs resume at batch level.
set -euo pipefail
G1=/path/to/cellcleanroom_work/work/revision/G1_reference_encoders
MODE="$1"
CPUS="${G1_ENCODER_CPUS:-96-103}"
cd "$G1"
LOG="logs/driver_${MODE}_$(date -u +%Y%m%dT%H%M%S).log"
nohup setsid taskset -c "$CPUS" /usr/bin/python3 -B scripts/pipeline_encoders.py "$MODE" > "$LOG" 2>&1 < /dev/null &
echo "driver pid $! cpus $CPUS log $G1/$LOG"
