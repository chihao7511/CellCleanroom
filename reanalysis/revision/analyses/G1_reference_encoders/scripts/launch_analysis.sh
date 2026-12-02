#!/bin/bash
# Detached launch of the G1 analysis driver (gates, fits, scoring). Safe to rerun: finished steps and units are skipped.
set -euo pipefail
G1=/path/to/cellcleanroom_work/work/revision/G1_reference_encoders
cd "$G1"
LOG="logs/driver_analysis_$(date -u +%Y%m%dT%H%M%S).log"
nohup setsid /usr/bin/python3 -B scripts/pipeline_analysis.py > "$LOG" 2>&1 < /dev/null &
echo "driver pid $! log $G1/$LOG"
