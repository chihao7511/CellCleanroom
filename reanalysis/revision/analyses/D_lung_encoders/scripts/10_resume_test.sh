#!/bin/bash
# Resume test of the workstream-D wrapper (run only when no encoder job is active):
# UCE-4L on the 64-cell skin gate input, killed after >=3 committed batches, then resumed in a new
# invocation; the resumed output must be byte-identical to the uninterrupted gate job.
set -uo pipefail
D=/path/to/cellcleanroom_work/work/revision/D_lung_encoders
PY=/path/to/cellcleanroom_work/venv-uce-repair-v2/bin/python
cd "$D"
export PYTHONOPTIMIZE=0 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 NUMEXPR_NUM_THREADS=8
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=$D/cache/huggingface HF_DATASETS_CACHE=$D/cache/huggingface/datasets
export MPLCONFIGDIR=$D/cache/matplotlib NUMBA_CACHE_DIR=$D/cache/numba XDG_CACHE_HOME=$D/cache/xdg
JOB=runs/resumetest_uce_4l
$PY scripts/run_encoder_d.py --model uce_4l --mode gate --receipt data/gate/skin64_receipt.json --job $JOB --invocation a01_interrupted > logs/resumetest_uce_4l_a01.log 2>&1 &
PID=$!
while [ "$(wc -l < $JOB/invocations/a01_interrupted/batch_events.jsonl 2>/dev/null || echo 0)" -lt 3 ]; do
  kill -0 $PID 2>/dev/null || { echo 'first invocation ended before interruption'; break; }
  sleep 0.2
done
kill -KILL $PID 2>/dev/null; wait $PID 2>/dev/null; echo "first invocation exit $? after $(wc -l < $JOB/invocations/a01_interrupted/batch_events.jsonl) committed batches"
$PY scripts/run_encoder_d.py --model uce_4l --mode gate --receipt data/gate/skin64_receipt.json --job $JOB --invocation a02_resumed > logs/resumetest_uce_4l_a02.log 2>&1
echo "resumed invocation exit $?"
