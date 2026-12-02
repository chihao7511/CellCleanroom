#!/bin/bash
# Rebuilds every table from the result files. Nothing outside tables_v1/ is written.
set -euo pipefail
PY=python3
cd "$(dirname "$0")"
$PY -B investigate_reversals.py > ../build_logs/investigate_reversals.log
$PY -B build_main_tables.py > ../build_logs/build_main_tables.log
$PY -B build_supplementary.py > ../build_logs/build_supplementary.log
$PY -B build_source_data.py > ../build_logs/build_source_data.log
$PY -B check_outputs.py > ../build_logs/check_outputs.log
$PY -B write_build_notes.py
tail -1 ../build_logs/check_outputs.log
