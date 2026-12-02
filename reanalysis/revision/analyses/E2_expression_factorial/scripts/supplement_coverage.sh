#!/bin/bash
# Reruns coverage tasks that stopped on a code error, WITHOUT exceeding the 8-core limit: one running grid worker of
# this workstream is paused (SIGSTOP), the tasks run serially on its core, then the worker is continued (SIGCONT).
# Usage: supplement_coverage.sh <task> [<task> ...]   with task = scgpt_cp.<cohort> | uce.<cohort> | geneformer_v1.<cohort>
set -uo pipefail
E=/path/to/cellcleanroom_work/work/revision/E2_expression_factorial
P=/path/to/cellcleanroom_work
cd "$E"
read -r PID CORE < <(pgrep -u "$USER" -f "E2_expression_factorial/scripts/run_unit.py.*\.main --cores" | while read -r p; do
  echo "$p $(taskset -pc "$p" | awk '{print $NF}')"; done | grep -v , | tail -1)
[ -n "${PID:-}" ] || { echo "no single-core worker found"; exit 1; }
echo "$(date -u +%FT%TZ) pausing worker $PID on core $CORE"
kill -STOP "$PID"
trap 'kill -CONT "$PID"; echo "$(date -u +%FT%TZ) continued worker $PID"' EXIT
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HOME=$E/cache/huggingface MPLCONFIGDIR=$E/cache/matplotlib \
  NUMBA_CACHE_DIR=$E/cache/numba XDG_CACHE_HOME=$E/cache/xdg TMPDIR=$E/cache/tmp
for task in "$@"; do
  model=${task%%.*}; cohort=${task##*.}
  case $model in scgpt_cp) py=$P/venv-scgpt-repair-v2/bin/python; s=cov_scgpt.py;; uce) py=$P/venv-uce-repair-v2/bin/python; s=cov_uce.py;;
    *) py=$P/venv-geneformer/bin/python; s=cov_geneformer.py;; esac
  log=logs/tasks/coverage.$task.supplement__$(date -u +%Y%m%dT%H%M%S).log
  if [ -e results/coverage/retention_${model}_${cohort}.COMPLETE.json ]; then echo "$task already complete"; continue; fi
  taskset -c "$CORE" "$py" -B scripts/$s "$cohort" > "$log" 2>&1; echo "$(date -u +%FT%TZ) $task exit $? log $log"
done
