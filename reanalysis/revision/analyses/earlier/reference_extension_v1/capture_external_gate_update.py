"""Append completed three-source diagnostic evidence without changing v1 artifacts."""
import hashlib
import json
import shutil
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


qa = json.loads((root / 'INDEPENDENT_PREPARATION_QA.json').read_text())
protocol = json.loads((root / 'frozen/FROZEN_PROTOCOL.json').read_text())
snapshot = root / 'external_identity_snapshot_v2'
snapshot.mkdir(exist_ok=False)
results = {}
for key in ['hiha', 'aida_v2', 'onek1k']:
    source = root.parent / 'external_input_identity_v1' / key
    complete = json.loads((source / 'COMPLETE.json').read_text())
    for name, expected in complete['output_sha256'].items():
        assert sha(source / name) == expected, (key, name)
    result = json.loads((source / 'RESULT.json').read_text())
    assert result['source_sha256'] == protocol['source_assets'][key]['sha256']
    assert result['selected_sha256'] == qa['selected_counts'][key]['sha256']
    assert result['selected_source_rows_equal'] == result['cells']
    target = snapshot / key
    target.mkdir()
    for name in ['COMPLETE.json', 'RESULT.json', 'SCHEMA.json', 'QC_COMPARISONS.json', 'STARTED.json']:
        shutil.copyfile(source / name, target / name)
    results[key] = {'result': result, 'source_completion_sha256': sha(source / 'COMPLETE.json'),
        'all_primary_completion_hashes_verified': True,
        'snapshot_hashes': {p.name: sha(p) for p in target.iterdir()}}
assert any(value['result']['status'].startswith('HOLD') for value in results.values())
gate = {'status': 'SOURCE_DIAGNOSTIC_HOLD_FINAL_ADJUDICATION_PENDING',
    'recorded_at_utc': datetime.now(timezone.utc).isoformat(), 'sources': results,
    'frozen_protocol_sha256': sha(root / 'frozen/FROZEN_PROTOCOL.json'),
    'scope': 'Completed primary diagnostics, not an override of the source-audit owner or final transform reconstruction',
    'cohorts_or_quotas_changed': False, 'baseline_fits_executed': 0,
    'authorization_is_conditional': True, 'scientific_GO': False, 'reviewer_comment_closure': False}
new_json(root / 'EXTERNAL_GATE_UPDATE_v2.json', gate)
new_json(root / 'HANDOFF_RECEIPT_v2.json', {
    'status': 'PREPARATION_VERIFIED_BASELINE_HOLD',
    'recorded_at_utc': datetime.now(timezone.utc).isoformat(),
    'previous_handoff_sha256': sha(root / 'HANDOFF_RECEIPT.json'),
    'frozen_protocol_sha256': sha(root / 'frozen/FROZEN_PROTOCOL.json'),
    'gate_update_sha256': sha(root / 'EXTERNAL_GATE_UPDATE_v2.json'),
    'capture_code_sha256': sha(Path(__file__)),
    'baseline_fits': 0, 'actual_prediction_replays': 0,
    'next_step': 'Await completed source-owner transform/QC adjudication; then bind conditional authorization and run the unchanged frozen batch',
    'runtime_estimate_after_pass_minutes': [10, 15], 'estimate_unmeasured': True,
    'scientific_GO': False, 'reviewer_comment_closure': False})
print(json.dumps({'handoff_v2_sha256': sha(root / 'HANDOFF_RECEIPT_v2.json'),
    'gate_update_sha256': sha(root / 'EXTERNAL_GATE_UPDATE_v2.json')}, indent=2))
