"""Verify complete synced outputs and independently replay paired accuracies."""
import csv
import gzip
import hashlib
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text())


def main():
    batch = load(ROOT / 'BASELINE_BATCH_COMPLETE.json')
    assert batch['status'] == 'EXECUTED_AND_NUMERICALLY_REPLAYED' and len(batch['pairs']) == 12
    assert sha(ROOT / 'AUTHORIZED_EXECUTION.json') == batch['authorization_sha256']
    rows, bindings = [], []
    total_predictions = 0
    for record in batch['pairs']:
        folder = ROOT / 'results' / record['pair']
        assert sha(folder / 'COMPLETE.json') == record['complete_sha256']
        assert sha(folder / 'INDEPENDENT_REPLAY.json') == record['replay_sha256']
        complete, replay = load(folder / 'COMPLETE.json'), load(folder / 'INDEPENDENT_REPLAY.json')
        assert replay['status'] == 'PASS_NUMERICAL_REPLAY_ONLY'
        assert replay['verifier_sha256'] == sha(ROOT / 'independent_verify.py')
        for name, expected in complete['outputs'].items():
            assert sha(folder / name) == expected
            bindings.append({'path': str(folder / name), 'sha256': expected})
        summary = load(folder / 'summary.json')
        predictions, means = {}, {}
        for reference in ['aida_v2', 'onek1k']:
            with gzip.open(folder / (reference + '_predictions.csv.gz'), 'rt') as stream:
                predictions[reference] = list(csv.DictReader(stream))
            pred = predictions[reference]
            assert len({p['cell_id'] for p in pred}) == len(pred) == summary['eligible_query_cells']
            donors = defaultdict(list)
            for p in pred:
                donors[p['donor_id']].append(int(p['y_true'] == p['y_pred']))
            means[reference] = {d: sum(v) / len(v) for d, v in donors.items()}
            accuracy = sum(means[reference].values()) / len(means[reference])
            assert abs(accuracy - summary['arms'][reference]['donor_equal_accuracy']) < 1e-12
            total_predictions += len(pred)
        a, b = predictions['aida_v2'], predictions['onek1k']
        keys = ['cell_id', 'donor_id', 'batch_id', 'y_true']
        assert [[p[k] for k in keys] for p in a] == [[p[k] for k in keys] for p in b]
        donor_batches = defaultdict(set)
        for p in a:
            donor_batches[p['donor_id']].add(p['batch_id'])
        assert len(donor_batches) == 24 and all(len(s) == 1 for s in donor_batches.values())
        groups = defaultdict(list)
        for donor, batches in donor_batches.items():
            groups[next(iter(batches))].append(means['aida_v2'][donor] - means['onek1k'][donor])
        groups = [groups[k] for k in sorted(groups)]
        assert len(groups) == 17
        sums = np.array([sum(g) for g in groups])
        sizes = np.array([len(g) for g in groups])
        draws = np.random.default_rng(2707).integers(len(groups), size=(10000, len(groups)))
        boot = sums[draws].sum(axis=1) / sizes[draws].sum(axis=1)
        ci = np.quantile(boot, [.025, .975])
        effect = sums.sum() / sizes.sum()
        assert np.max(np.abs(ci - summary['contrast']['ci95'])) < 1e-12
        assert abs(effect - summary['contrast']['difference']) < 1e-12
        rows.append({'pair': record['pair'], 'query_cells': len(a), 'query_donors': 24, 'query_batches': 17,
            'aida_donor_equal_accuracy_percent': 100 * np.mean(list(means['aida_v2'].values())),
            'onek_donor_equal_accuracy_percent': 100 * np.mean(list(means['onek1k'].values())),
            'aida_minus_onek_pp': 100 * effect, 'conditional_ci_low_pp': 100 * ci[0],
            'conditional_ci_high_pp': 100 * ci[1], 'summary_sha256': sha(folder / 'summary.json')})
    with (ROOT / 'BASELINE_RESULTS_TABLE.csv').open('x') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    receipt = {'status': 'COMPLETE_LOCAL_SYNC_HASH_AND_INDEPENDENT_ACCURACY_REPLAY',
        'time': datetime.now(timezone.utc).isoformat(), 'batch_receipt_sha256': sha(ROOT / 'BASELINE_BATCH_COMPLETE.json'),
        'local_replay_script_sha256': sha(Path(__file__)), 'result_table_sha256': sha(ROOT / 'BASELINE_RESULTS_TABLE.csv'),
        'reference_fits': 24, 'reference_pairs': 12, 'server_full_metric_replays': 12,
        'local_paired_accuracy_and_batch_ci_replays': 12, 'prediction_occurrences': total_predictions,
        'verified_files': bindings, 'scientific_closure': False, 'human_review_claimed': False,
        'encoder_inference': False, 'input_design_changed': False,
        'interpretation': 'Two reference families, one fixed query family; native donor-balanced and class-matched sensitivity, not a causal reference-source effect. Batch intervals conditional on fits/query; no reference retraining uncertainty.',
        'prior_hold_receipts': 'Preserved; superseded for scoped raw-count execution by EXTERNAL_IDENTITY_GATE.json and AUTHORIZED_EXECUTION.json, not deleted.'}
    with (ROOT / 'BASELINE_DELIVERY_RECEIPT.json').open('x') as stream:
        json.dump(receipt, stream, indent=2)
        stream.write('\n')
    print(json.dumps({'status': receipt['status'], 'fits': 24, 'prediction_occurrences': total_predictions, 'rows': rows}, indent=2))


if __name__ == '__main__':
    main()
