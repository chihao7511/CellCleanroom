#!/bin/bash
# C1b step 00 (new in C1b): dry run of the bookkeeping chain on SYNTHETIC random unit files in a sandbox
# (logs/selftest_synthetic). No study data are read except the frozen metadata table; no metric is computed.
# usage: 00_selftest_bookkeeping_synthetic.sh <cpu>
set -euo pipefail
R=/path/to/cellcleanroom_work/work/as_revision_20261102
C=$R/revision/C1b_integration_lung; PY=$R/revision/envs/C1/bin/python; CPU=${1:?cpu}
SB=$C/logs/selftest_synthetic
rm -rf $SB; mkdir -p $SB/scripts $SB/results $SB/reps/lung $SB/logs $SB/cache/mpl $SB/cache/numba
cp $C/scripts/*.py $C/scripts/*.sh $SB/scripts/
sed -i 's|C = R / "revision/C1b_integration_lung"|C = R / "revision/C1b_integration_lung/logs/selftest_synthetic"|' $SB/scripts/c1_common.py
sed -i 's|^C=\$R/revision/C1b_integration_lung;|C=$R/revision/C1b_integration_lung/logs/selftest_synthetic;|' $SB/scripts/12_finalize.sh
grep -q 'selftest_synthetic"' $SB/scripts/c1_common.py && grep -q 'selftest_synthetic;' $SB/scripts/12_finalize.sh
cp -r $C/results/alignment $SB/results/; cp $C/results/env_C1*.txt $SB/results/
printf '# synthetic sandbox placeholder\n' > $SB/PROTOCOL.md
printf '%s  PROTOCOL.md\nfrozen_utc=SYNTHETIC\n' "$(sha256sum $SB/PROTOCOL.md | cut -d" " -f1)" > $SB/PROTOCOL.sha256
echo '[]' > $SB/DEVIATIONS.json
cd $SB/scripts
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
taskset -c $CPU $PY 00_selftest_bookkeeping_synthetic.py
bash 12_finalize.sh $CPU
ls $SB/results/tables
head -c 1500 $SB/results/tables/C1b_summary_print.txt
grep -c . $SB/results/tables/C1b_metrics_long.tsv $SB/results/tables/C1b_paired_diff_vs_pca.tsv $SB/results/tables/C1b_rank_vs_annotation.tsv $SB/results/tables/C1b_resample_values_long.tsv
$PY - <<PYEOF
import json
r = json.load(open("$SB/RECEIPT.json")); print("receipt keys", sorted(r)); print(r["unit_completeness"]); print(r["scripts_vs_C1_template"]); print(r["protocol"]["protocol_unchanged_since_hash"])
PYEOF
echo SELFTEST_SYNTHETIC_PASS
