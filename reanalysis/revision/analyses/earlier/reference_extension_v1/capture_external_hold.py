"""Record a completed external HIHA diagnostic without overruling its owner."""
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

root = Path(__file__).resolve().parent
source = root.parent / 'external_input_identity_v1/hiha'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


complete = json.loads((source / 'COMPLETE.json').read_text())
for name, expected in complete['output_sha256'].items():
    assert sha(source / name) == expected, name
result = json.loads((source / 'RESULT.json').read_text())
protocol = json.loads((root / 'frozen/FROZEN_PROTOCOL.json').read_text())
qa = json.loads((root / 'INDEPENDENT_PREPARATION_QA.json').read_text())
assert result['source_sha256'] == protocol['source_assets']['hiha']['sha256']
assert result['selected_sha256'] == qa['selected_counts']['hiha']['sha256']
assert result['cells'] == 24000 and result['selected_source_rows_equal'] == 24000
assert result['status'] == 'HOLD_UNEXPLAINED_DIAGNOSTIC'
folder = root / 'external_identity_snapshot_v1'
folder.mkdir(exist_ok=False)
for name in ['COMPLETE.json', 'RESULT.json', 'SCHEMA.json', 'QC_COMPARISONS.json', 'STARTED.json']:
    shutil.copyfile(source / name, folder / name)
record = {'status': 'BASELINE_HOLD_PENDING_SOURCE_TRANSFORM_ADJUDICATION',
    'recorded_at_utc': datetime.now(timezone.utc).isoformat(),
    'frozen_protocol_sha256': sha(root / 'frozen/FROZEN_PROTOCOL.json'),
    'preparation_status': qa['status'],
    'hiha_completed_external_diagnostic': result,
    'evidence_complete_sha256': sha(source / 'COMPLETE.json'),
    'all_external_hiha_completion_hashes_verified': True,
    'snapshot_subset_sha256': {p.name: sha(p) for p in folder.iterdir()},
    'other_cohort_audit_status': 'Not adjudicated by this receipt; external audit remains in progress',
    'interpretation': 'Exact selected/source count identity passed. Current raw/X versus X relationship is not yet explained by the documented final export recipe. This receipt does not declare raw counts invalid and does not override the source-audit owner.',
    'user_authorization': 'Conditional only; no fit until acceptable external identity/QC decision is bound',
    'baseline_fits_executed': 0, 'cohorts_or_quotas_changed': False,
    'scientific_GO': False, 'reviewer_comment_closure': False}
with (root / 'BASELINE_GATE_HOLD_v1.json').open('x') as stream:
    json.dump(record, stream, indent=2, sort_keys=True)
    stream.write('\n')
print(json.dumps(record, indent=2))
