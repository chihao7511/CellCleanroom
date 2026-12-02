"""Seal the bounded, preparation-only checkpoint; do not advance scientific state."""
import ast
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

root = Path(__file__).resolve().parent


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def new_json(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write('\n')


protocol_path = root / 'frozen/FROZEN_PROTOCOL.json'
protocol = json.loads(protocol_path.read_text())
qa = json.loads((root / 'INDEPENDENT_PREPARATION_QA.json').read_text())
tests = json.loads((root / 'UNIT_TEST_RECEIPT.json').read_text())
gate = json.loads((root / 'BASELINE_GATE_HOLD_v1.json').read_text())
assert sha(protocol_path) == qa['frozen_protocol_sha256'] == gate['frozen_protocol_sha256']
assert sha(root / 'independent_verify_preparation_frozen.py') == qa['verifier_sha256']
assert not (root / 'AUTHORIZED_EXECUTION.json').exists()
assert not (root / 'results').exists()
for name, expected in protocol['outputs'].items():
    assert sha(root / 'frozen' / name) == expected
for name in ['run_transfer.py', 'independent_verify.py', 'prepare_panels.py', 'reference_design.py']:
    assert sha(root / name) == tests['code_sha256'][name]
for file in root.glob('*.py'):
    ast.parse(file.read_text(), filename=str(file))
files = {}
for path in sorted(root.rglob('*')):
    if not path.is_file() or '__pycache__' in path.parts or path.name in {'HANDOFF_RECEIPT.json', 'HANDOFF_FILES.json'}:
        continue
    files[str(path.relative_to(root))] = {'sha256': sha(path), 'bytes': path.stat().st_size,
        'availability': 'SERVER_ONLY_COUNT_MATRIX' if path.suffix == '.h5ad' else 'LOCAL_AND_SERVER'}
new_json(root / 'HANDOFF_FILES.json', files)
receipt = {
    'status': 'PREPARATION_VERIFIED_BASELINE_HOLD',
    'sealed_at_utc': datetime.now(timezone.utc).isoformat(),
    'frozen_protocol_sha256': sha(protocol_path),
    'file_manifest_sha256': sha(root / 'HANDOFF_FILES.json'),
    'metadata_feasibility': 'Valid frozen scopes, selected donor categories, shared genes and exact matched quotas',
    'preparation_receipt_sha256': sha(root / 'INDEPENDENT_PREPARATION_QA.json'),
    'unit_test_receipt_sha256': sha(root / 'UNIT_TEST_RECEIPT.json'),
    'unit_tests': 19, 'all_python_files_parse': True,
    'reference_donors': {'aida_v2': 24, 'onek1k': 24},
    'nested_cells_per_reference': [3000, 6000, 12000],
    'verified_panels': 24, 'matched_quotas_valid': True,
    'exact_labels': 11, 'coarse_labels': 6,
    'exact_query_cells': 14168, 'coarse_query_cells': 23877, 'fixed_query_pool': 24000,
    'query_donors': 24, 'query_batches': 17, 'shared_gene_ids': 31743,
    'baseline_execution_gate': gate['status'],
    'gate_evidence_sha256': sha(root / 'BASELINE_GATE_HOLD_v1.json'),
    'user_authorization': 'Conditional approval recorded; source diagnostic condition has not passed',
    'actual_baseline_fits': 0, 'actual_prediction_replays': 0,
    'prepared_execution': '12 serial paired comparisons / 24 PCA-logistic fits, then independent replay',
    'completion_estimate_after_gate_minutes': [10, 15],
    'estimate_is_unmeasured_not_a_promise': True,
    'scientific_GO': False, 'reviewer_comment_closure': False,
    'human_review_claim': False,
    'remaining_gates': ['Source-owner transform/QC adjudication, with exact external receipts bound',
        'Actual authorized baseline fits and independent actual-result replay',
        'Scientific interpretation within restricted donor/label scopes; parent manuscript integration'],
    'preservation': 'Old incomplete freeze retained; no silent relabeling, donor replacement or source repair',
    'scope': 'Own reference_extension_v1 only locally/server; no canonical matrix, manuscript or parent asset writes',
    'handoff_instructions': 'HANDOFF.md'
}
new_json(root / 'HANDOFF_RECEIPT.json', receipt)
print(json.dumps({'handoff_receipt_sha256': sha(root / 'HANDOFF_RECEIPT.json'),
    'manifest_sha256': sha(root / 'HANDOFF_FILES.json'), 'files': len(files), 'status': receipt['status']}, indent=2))
