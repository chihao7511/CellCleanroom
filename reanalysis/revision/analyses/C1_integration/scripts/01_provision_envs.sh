#!/bin/bash
# Provision two isolated venvs for Workstream C1 (no existing env is touched).
set -euo pipefail
E=/path/to/cellcleanroom_work/work/revision/envs
python3.11 -m venv $E/C1
$E/C1/bin/python -m pip install --upgrade pip
$E/C1/bin/python -m pip install scib-metrics==0.5.8 harmonypy==0.0.10 numpy==2.2.6 anndata==0.11.4 scanpy==1.11.5 scikit-learn==1.6.1 scipy==1.15.3 pandas==2.2.3 h5py==3.14.0 igraph leidenalg
$E/C1/bin/python -m pip check || true
$E/C1/bin/python -c "import scib_metrics, harmonypy, scanpy; print(\"C1_IMPORTS_PASS\")"
$E/C1/bin/python -m pip freeze > /path/to/cellcleanroom_work/work/revision/C1_integration/results/env_C1_pip_freeze.txt
python3.11 -m venv $E/C1_scvi
$E/C1_scvi/bin/python -m pip install --upgrade pip
$E/C1_scvi/bin/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
$E/C1_scvi/bin/python -m pip install scvi-tools scanpy
$E/C1_scvi/bin/python -m pip check || true
$E/C1_scvi/bin/python -c "import scvi, torch; print(\"C1_SCVI_IMPORTS_PASS\", scvi.__version__, torch.__version__)"
$E/C1_scvi/bin/python -m pip freeze > /path/to/cellcleanroom_work/work/revision/C1_integration/results/env_C1_scvi_pip_freeze.txt
echo PROVISION_DONE
