"""Bind the actual scoped identity decision, then launch the unchanged baseline."""
import csv
import gzip
import hashlib
import json
import os
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
AUDIT = ROOT.parent / 'external_input_identity_v1'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')


def require(value, message):
    if not value:
        raise ValueError(message)


def main():
    require(str(ROOT).startswith('/path/to/home/'), 'Server only')
    for name in ['AUTHORIZED_EXECUTION.json', 'EXTERNAL_IDENTITY_GATE.json', 'execution_logs', 'results']:
        require(not (ROOT / name).exists(), 'Existing attempt must not be overwritten: ' + name)
    manifest = load(AUDIT / 'DELIVERY_MANIFEST.json')
    evidence = []
    for name, digest in manifest['files'].items():
        path = AUDIT / name
        require(sha(path) == digest, 'Changed identity artifact: ' + name)
        evidence.append({'path': str(path), 'sha256': digest})
    assessment = load(AUDIT / 'ASSESSMENT.json')
    require(sha(AUDIT / 'ASSESSMENT.json') == '7e0a67343958d505ff56b819bb28dd4cefcf2e6e75a4046124c8c8bcbebf5b32', 'Unexpected assessment version')
    require(assessment['hiha_gate'] == 'PASS_ALL_24000_SELECTED_RAW_ROWS_AND_STORED_X_SCALING', 'HIHA gate')
    require(assessment['aida_gate'] == 'PASS_1000_SAMPLED_ROWS_FILTER_AWARE_NORMALIZATION', 'AIDA gate')
    require(assessment['onek1k_gate'] == 'SELECTED_SOURCE_AND_METADATA_ONLY_RAW_PROCESSED_CHECK_UNAVAILABLE', 'OneK scope changed')
    require(assessment['unexplained_counts_X_anomalies_in_tested_scope'] == 0, 'Unexplained anomaly')
    qa = load(ROOT / 'INDEPENDENT_PREPARATION_QA.json')
    protocol_path = ROOT / 'frozen/FROZEN_PROTOCOL.json'
    protocol = load(protocol_path)
    digest = sha(protocol_path)
    require(digest == '3180a9974e321b10a17d8a53da79ce23d949108f4d1ef613fe2d7e53c1029e7c', 'Protocol changed')
    require(qa['status'] == 'PASS_PREPARATION_ONLY' and qa['frozen_protocol_sha256'] == digest, 'Preparation gate')
    for name, expected in protocol['outputs'].items():
        require(sha(ROOT / 'frozen' / name) == expected, 'Frozen file changed: ' + name)
    counts = load(ROOT / 'selected_counts/COMPLETE.json')
    require(sha(ROOT / 'selected_counts/COMPLETE.json') == qa['counts_complete_sha256'], 'Counts receipt changed')
    require(sha(ROOT / 'panels/COMPLETE.json') == qa['panels_complete_sha256'], 'Panels changed')
    for key, record in assessment['sources'].items():
        expected_selected = qa['selected_counts'][key]['sha256']
        require(record['selected_sha256'] == expected_selected, 'Selected identity differs: ' + key)
        for category in ['source', 'selected']:
            path = Path(record[category + '_path'])
            print('HASH', key, category, flush=True)
            require(sha(path) == record[category + '_sha256'], 'Actual matrix changed: ' + str(path))
            evidence.append({'path': str(path), 'sha256': record[category + '_sha256']})
        if key != 'hiha':
            require(counts['inputs'][key]['source_sha256'] == record['source_sha256'], 'Source mismatch')
    panels = load(ROOT / 'panels/COMPLETE.json')['panels']
    require(len(panels) == 24, 'Expected 24 panels')
    matched = {}
    prior_ids = {}
    for panel in sorted(panels, key=lambda x: x['budget']):
        path = ROOT / 'panels' / panel['manifest']
        require(sha(path) == panel['sha256'], 'Panel changed')
        with gzip.open(path, 'rt') as stream:
            rows = list(csv.DictReader(stream))
        donors = Counter(row['donor_id'] for row in rows)
        labels = Counter(row['evaluation_label'] for row in rows)
        ids = {row['cell_id'] for row in rows}
        require(len(ids) == len(rows) == panel['budget'], 'Panel count or duplicate')
        require(set(donors) == set(protocol['donors'][panel['reference']]), 'Donor mismatch')
        require(set(donors.values()) == {panel['budget'] // 24}, 'Donor quota')
        require(dict(labels) == panel['label_counts'], 'Label quota')
        require(set(labels) == set(protocol['labels'][panel['resolution']]), 'Label support')
        key = (panel['resolution'], panel['panel'], panel['reference'])
        require(prior_ids.get(key, set()) <= ids, 'Nesting changed')
        prior_ids[key] = ids
        if panel['panel'] == 'matched':
            key = (panel['resolution'], panel['budget'])
            require(matched.get(key, labels) == labels, 'Across-reference composition mismatch')
            matched[key] = labels
    tests = load(ROOT / 'UNIT_TEST_RECEIPT.json')
    require(tests['status'] == 'PASS', 'Tests not passing')
    for name in ['run_transfer.py', 'independent_verify.py', 'prepare_panels.py', 'reference_design.py']:
        require(sha(ROOT / name) == tests['code_sha256'][name], 'Tested code changed: ' + name)
    gate = ROOT / 'EXTERNAL_IDENTITY_GATE.json'
    save(gate, {'status': 'PASS_FOR_RAW_COUNT_BASELINE', 'time': datetime.now(timezone.utc).isoformat(),
        'scope': 'Technical authorization for frozen raw-count PCA/logistic fits only',
        'scientific_clearance': False, 'evidence': evidence, 'source_limits': assessment['risks'],
        'panels_rechecked': 24, 'design_changed': False, 'guard_sha256': sha(__file__)})
    save(ROOT / 'AUTHORIZED_EXECUTION.json', {'frozen_protocol_sha256': digest,
        'authorized_by_parent': True, 'scope': 'raw_count_pca_logistic_only', 'no_encoder_inference': True,
        'runner_sha256': sha(ROOT / 'run_transfer.py'), 'external_identity_gate_path': str(gate),
        'external_identity_gate_sha256': sha(gate), 'planned_fits': 24,
        'authorization_source': 'Explicit parent message after actual identity assessment; no input-design changes',
        'time': datetime.now(timezone.utc).isoformat()})
    env = dict(os.environ)
    for key in ['OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
        env[key] = '4'
    subprocess.run([sys.executable, '-B', '-u', str(ROOT / 'run_authorized_batch.py')], env=env, check=True)


if __name__ == '__main__':
    try:
        main()
    except Exception:
        import traceback
        save(ROOT / 'LAUNCH_V2_FAILED.json', {'time': datetime.now(timezone.utc).isoformat(),
             'traceback': traceback.format_exc(), 'automatic_retry': False})
        raise
