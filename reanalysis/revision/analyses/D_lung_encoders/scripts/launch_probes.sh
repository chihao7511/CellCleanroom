#!/bin/bash
# Detached launch of the probe scheduler (resumes in place; completed fits are never refitted).
set -euo pipefail
D=/path/to/cellcleanroom_work/work/revision/D_lung_encoders
cd "$D"
LOG="logs/driver_probes_$(date -u +%Y%m%dT%H%M%S).log"
nohup setsid /usr/bin/python3 -B scripts/pipeline_probes.py > "$LOG" 2>&1 < /dev/null &
echo "driver pid $! log $D/$LOG"
