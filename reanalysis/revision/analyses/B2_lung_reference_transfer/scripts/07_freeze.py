#!/usr/bin/env python
"""B2 freeze: record sha256 of PROTOCOL.md and UTC time before any classifier is fitted on study data.
Usage: python -I 07_freeze.py"""
import os, sys, json, time, socket
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from b2_common import *
here = os.path.dirname(os.path.abspath(__file__))
assert not (B2 / "results/predictions").exists() and not (B2 / "results/fits").exists() and not (B2 / "results/scores").exists(), "outputs already exist"
scripts = ["b2_common.py", "04_run_transfer.py", "05_score.py", "06_independent_replay.py", "02_select_panels.py", "03_build_inputs.py", "01_count_evidence.py", "01b_meyer2021_raw_vs_soupx.py"]
write_json(B2 / "FREEZE.json", dict(status="PROTOCOL_FROZEN_BEFORE_ANY_CLASSIFIER_FIT_OR_PREDICTION", utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), host=socket.gethostname(),
    protocol_sha256=sha(B2 / "PROTOCOL.md"), scripts={s: sha(os.path.join(here, s)) for s in scripts}, panels_sha256=sha(B2 / "results/panels/PANELS.json"),
    inputs_sha256=sha(B2 / "results/INPUTS.json"), count_evidence_sha256=sha(B2 / "results/COUNT_EVIDENCE.json"), shared_features_sha256=sha(B2 / "results/shared_features.tsv.gz"),
    fits_on_study_data=0, predictions_seen=0, self_tests="synthetic Poisson counts (04 selftest) and seeded random label draws (00_selftest_scoring) only"))
print(open(B2 / "FREEZE.json").read())
