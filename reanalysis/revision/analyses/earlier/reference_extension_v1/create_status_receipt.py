"""Bind the prepared handoff while the external diagnostic gate is pending."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

root = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


qa = json.loads((root / 'INDEPENDENT_PREPARATION_QA.json').read_text())
tests = json.loads((root / 'UNIT_TEST_RECEIPT.json').read_text())
assert qa['status'] == 'PASS_PREPARATION_ONLY' and tests['status'] == 'PASS'
assert sha(root / 'independent_verify_preparation_frozen.py') == qa['verifier_sha256']
for name in ['run_transfer.py', 'independent_verify.py', 'prepare_panels.py', 'reference_design.py']:
    assert sha(root / name) == tests['code_sha256'][name]
record = {
    'status': 'FROZEN_PREPARATION_PASS_PENDING_EXTERNAL_IDENTITY_DIAGNOSTIC',
    'recorded_at_utc': datetime.now(timezone.utc).isoformat(),
    'frozen_protocol_sha256': sha(root / 'frozen/FROZEN_PROTOCOL.json'),
    'rules_sha256': sha(root / 'DESIGN_RULES.json'),
    'authorization_amendment_sha256': sha(root / 'AUTHORIZATION_AMENDMENT_v1.json'),
    'independent_preparation_qa_sha256': sha(root / 'INDEPENDENT_PREPARATION_QA.json'),
    'unit_test_receipt_sha256': sha(root / 'UNIT_TEST_RECEIPT.json'),
    'tested_cases': 19,
    'current_code_sha256': {p.name: sha(p) for p in root.glob('*.py')},
    'scientific_boundaries_sha256': sha(root / 'SCIENTIFIC_BOUNDARIES.md'),
    'training_evidence_snapshot_sha256': sha(root / 'training_manifest_evidence_snapshot.json'),
    'panels_complete_sha256': sha(root / 'panels/COMPLETE.json'),
    'counts_complete_sha256': sha(root / 'selected_counts/COMPLETE.json'),
    'metadata_feasibility_gate': 'PASS_TECHNICAL_WITH_EXPLICIT_SCIENTIFIC_LIMITATIONS',
    'donors_per_reference': 24, 'nested_budgets': [3000, 6000, 12000],
    'panels': 24, 'matched_quotas': 'EXACT_AT_EVERY_RESOLUTION_AND_BUDGET',
    'query': qa['query'], 'selected_count_checks': qa['selected_counts'],
    'shared_genes': qa['shared_genes'],
    'independent_source_reference_families': ['AIDA v1/v2 family', 'OneK1K family'],
    'source_family_count_is_not_training_unseen_or_ground_truth_independence': True,
    'oneK_eligible_identity_categories_before_cell_scope': 137,
    'oneK_unequal_compound_categories_quarantined': 842,
    'oneK_additional_known_problem_categories_excluded': ['88_88', '870_871'],
    'optional_pooled_arm': 'DEFERRED; must use 12000 total, not 24000',
    'baseline_authorization': 'CONDITIONAL_USER_AUTHORIZATION_RECORDED; EXTERNAL_IDENTITY_DECISION_PENDING',
    'blocking_gate': 'Completed external_input_identity_v1 selected/source identity and source-count/QC diagnostic decision',
    'baseline_plan': '12 serial pairs / 24 fits, then 12 independent gzip prediction replays',
    'estimated_minutes_after_gate': [10, 15],
    'runtime_estimate_status': 'Unmeasured until first pair; not a completion promise',
    'baseline_fits_executed': 0, 'baseline_predictions_replayed': 0,
    'encoder_inference_executed': False, 'scientific_GO': False, 'reviewer_comment_closure': False,
    'failed_attempt_preserved': 'frozen_attempt1_incomplete and FREEZE_ATTEMPT1_FAILED.json',
    'ownership': 'Only reference_extension_v1 locally and on server; parent source assets read-only',
    'handoff_instructions': 'HANDOFF.md', 'coordination': 'COORDINATION_REQUEST.json'
}
path = root / 'REFERENCE_EXTENSION_STATUS_v1.json'
with path.open('x') as stream:
    json.dump(record, stream, indent=2, sort_keys=True)
    stream.write('\n')
print(str(path), sha(path))
