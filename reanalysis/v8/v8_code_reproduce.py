#!/usr/bin/env python3
"""Recalculate frozen scores from predictions; no training or downloads."""
import argparse
import csv
import gzip
import hashlib
import io
import json
import math
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

METRICS = ('accuracy', 'macro_recall', 'prior_accuracy', 'prior_macro_recall', 'all_test_accuracy')
SPLITS = ('random_cell', 'donor_heldout', 'tissue_heldout')
PRED_FIELDS = ('split', 'group', 'cell_id', 'true_label', 'prediction', 'majority_prediction', 'eligible_closed_set')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, 'Duplicate JSON key: ' + key)
        result[key] = value
    return result


def relative(root, name):
    path = PurePosixPath(name)
    require(not path.is_absolute() and '..' not in path.parts and path.as_posix() == name
            and '\\' not in name and name not in ('', '.'), 'Unsafe relative path')
    root = root.resolve()
    result = root / name
    current = result
    while current != root:
        require(not current.is_symlink(), 'Linked input')
        current = current.parent
    return result


def read_csv(data):
    reader = csv.DictReader(io.StringIO(data.decode('utf-8'), newline=''))
    require(reader.fieldnames and len(reader.fieldnames) == len(set(reader.fieldnames)), 'Duplicate CSV columns')
    rows = list(reader)
    require(all(None not in r and None not in r.values() for r in rows), 'Malformed CSV row')
    return rows


def keyed(rows, keys):
    result = {}
    for row in rows:
        key = tuple(row[k] for k in keys)
        require(key not in result, 'Duplicate row key: ' + repr(key))
        result[key] = row
    return result


def check_inputs(root, contract):
    required = contract['inputs']
    require(isinstance(required, dict) and required, 'Empty input contract')
    actual = {p.relative_to(root).as_posix() for p in (root / 'data').rglob('*') if p.is_file()}
    require(actual == set(required), 'Missing or unexpected source-data files')
    blobs = {}
    for name, digest in required.items():
        path = relative(root, name)
        require(path.is_file() and path.stat().st_nlink == 1, 'Missing or linked input: ' + name)
        data = path.read_bytes()
        require(sha(data) == digest, 'Changed input: ' + name)
        blobs[name] = data
    return blobs


def score_fold(records):
    require(records, 'Empty fold')
    require(len({r['cell_id'] for r in records}) == len(records), 'Duplicate cell in fold')
    require(all(set(r) == set(PRED_FIELDS) and all(r.values()) for r in records), 'Invalid prediction schema')
    require(all(r['eligible_closed_set'] in ('0', '1') for r in records), 'Invalid eligibility value')
    require(len({r['majority_prediction'] for r in records}) == 1, 'Nonconstant training-majority prediction')
    eligible = [r for r in records if r['eligible_closed_set'] == '1']
    require(eligible, 'NONESTIMABLE fold: no eligible predictions; do not silently impute')
    labels = Counter(r['true_label'] for r in eligible)
    result = dict(n_test=len(records), n_evaluated=len(eligible))
    for prefix, field in (('', 'prediction'), ('prior_', 'majority_prediction')):
        correct = Counter(r['true_label'] for r in eligible if r[field] == r['true_label'])
        result[prefix + 'accuracy'] = sum(correct.values()) / len(eligible)
        result[prefix + 'macro_recall'] = sum(correct[k] / labels[k] for k in sorted(labels)) / len(labels)
    result['all_test_accuracy'] = sum(r['prediction'] == r['true_label'] for r in records) / len(records)
    return result


def effects_from(summaries, runs):
    index = keyed(summaries, ('task', 'method', 'split'))
    effects, matched = [], []
    for run in runs:
        task, method = run['task'], run['method']
        if method == 'legacy_X':
            continue
        a, g = index[task, method, SPLITS[0]], index[task, method, SPLITS[2]]
        raw = a['accuracy'] - g['accuracy']
        prior = a['prior_accuracy'] - g['prior_accuracy']
        macro = a['macro_recall'] - g['macro_recall']
        mp = a['prior_macro_recall'] - g['prior_macro_recall']
        effects.append(dict(task=task, method=method, raw_gap_pp=100*raw, prior_gap_pp=100*prior,
                            adjusted_gap_pp=100*(raw-prior), macro_gap_pp=100*macro,
                            prior_adjusted_macro_gap_pp=100*(macro-mp),
                            prior_adjustment_reverses_direction=raw*(raw-prior) < 0,
                            macro_reverses_raw_direction=raw*macro < 0,
                            macro_reverses_adjusted_direction=(raw-prior)*(macro-mp) < 0))
        if method == 'counts':
            continue
        for split in SPLITS:
            r, e = index[task, method, split], index[task, 'counts', split]
            matched.append(dict(task=task, method=method, split=split, folds=r['folds'],
                                accuracy_pct=100*r['accuracy'], baseline_accuracy_pct=100*e['accuracy'],
                                prior_accuracy_pct=100*r['prior_accuracy'],
                                delta_baseline_pp=100*(r['accuracy']-e['accuracy']),
                                delta_prior_pp=100*(r['accuracy']-r['prior_accuracy']),
                                macro_recall_pct=100*r['macro_recall'],
                                baseline_macro_recall_pct=100*e['macro_recall'],
                                delta_macro_baseline_pp=100*(r['macro_recall']-e['macro_recall'])))
    return effects, matched


def compare(actual, expected, keys, tolerance=1e-12):
    a, e = keyed(actual, keys), keyed(expected, keys)
    require(a.keys() == e.keys(), 'Frozen table key mismatch')
    maximum = 0.0
    for key in e:
        require(a[key].keys() == e[key].keys(), 'Frozen table column mismatch')
        for field, value in a[key].items():
            old = e[key][field]
            if isinstance(value, bool):
                require(str(value) == old, 'Frozen direction mismatch')
            elif isinstance(value, int):
                require(str(value) == old, 'Frozen count mismatch')
            elif isinstance(value, float):
                error = abs(value - float(old))
                require(math.isfinite(value) and math.isfinite(float(old)) and error <= tolerance,
                        'Frozen numeric mismatch: ' + repr(key) + ' ' + field)
                maximum = max(maximum, error)
            else:
                require(value == old, 'Frozen identity mismatch')
    return maximum


def reproduce(root, contract):
    blobs = check_inputs(root, contract)
    runs = contract['runs']
    require(len(keyed(runs, ('task', 'method'))) == 29, 'Expected 29 distinct runs')
    folds, identities = [], {}
    total = 0
    for run in runs:
        blob = blobs[run['predictions']]
        pred = read_csv(gzip.decompress(blob) if run['predictions'].endswith('.gz') else blob)
        require(len(pred) == run['prediction_occurrences'], 'Prediction count mismatch')
        groups = defaultdict(list)
        identity = {}
        for row in pred:
            require(row['split'] in SPLITS, 'Unknown split')
            key = row['split'], row['group'], row['cell_id']
            require(key not in identity, 'Duplicate prediction identity')
            identity[key] = (row['true_label'], row['majority_prediction'], row['eligible_closed_set'])
            groups[row['split'], row['group']].append(row)
        require(len(groups) == run['folds'], 'Fold count mismatch')
        identities[run['task'], run['method']] = identity
        for (split, group), records in groups.items():
            folds.append(dict(task=run['task'], method=run['method'], split=split,
                              group=group, **score_fold(records)))
        total += len(pred)
    for (task, method), identity in identities.items():
        require(identity == identities[task, 'counts'], 'Baseline label/fold/eligibility/prior mismatch')
    summaries = []
    for run in runs:
        for split in SPLITS:
            subset = [f for f in folds if (f['task'], f['method'], f['split']) ==
                      (run['task'], run['method'], split)]
            require(subset, 'Missing split')
            summaries.append(dict(task=run['task'], method=run['method'], split=split, folds=len(subset),
                                  **{k: sum(f[k] for f in subset)/len(subset) for k in METRICS}))
    effects, matched = effects_from(summaries, runs)
    outputs = {'fold_metrics_all.csv': folds, 'summary_all.csv': summaries,
               'effects_all.csv': effects, 'matched_model_comparisons.csv': matched}
    keyfields = [('task', 'method', 'split', 'group'), ('task', 'method', 'split'),
                 ('task', 'method'), ('task', 'method', 'split')]
    errors = {name: compare(rows, read_csv(blobs['data/unified_analysis/' + name]), keys)
              for (name, rows), keys in zip(outputs.items(), keyfields)}
    counts = [len(folds), len(summaries), len(effects), total]
    require(counts == [677, 87, 28, 534248], 'Frozen coverage mismatch')
    signs = [sum(e[k] for e in effects) for k in ('prior_adjustment_reverses_direction',
             'macro_reverses_raw_direction', 'macro_reverses_adjusted_direction')]
    require(signs == [11, 4, 13], 'Frozen sign counts mismatch')
    report = dict(status='PASS_SCORE_REPRODUCTION_ONLY', fold_records=677, split_summaries=87,
                  primary_effects=28, matched_model_rows=len(matched), prediction_occurrences=total,
                  sign_counts=signs, maximum_absolute_errors=errors, input_files_rehashed=len(blobs),
                  raw_data_or_model_inference_rerun=False, submission_ready=False)
    return outputs, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--config', default='score_contract.json', help='Path relative to package root')
    parser.add_argument('--output', type=Path, required=True, help='New output directory; must not exist')
    args = parser.parse_args()
    try:
        root = args.root.absolute()
        require(not args.output.exists(), 'Refusing existing output directory')
        contract_bytes = relative(root, args.config).read_bytes()
        contract = json.loads(contract_bytes, object_pairs_hook=unique_object)
        outputs, report = reproduce(root, contract)
        report['contract_sha256'] = sha(contract_bytes)
        args.output.mkdir(parents=True)
        for name, rows in outputs.items():
            with (args.output / name).open('w', newline='', encoding='utf-8') as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        report['output_sha256'] = {n: sha((args.output/n).read_bytes()) for n in outputs}
        (args.output/'REPRODUCTION.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
        print(json.dumps(report, indent=2))
    except (ValueError, KeyError, OSError, EOFError) as error:
        parser.exit(1, 'FAIL: ' + str(error) + '\n')


if __name__ == '__main__':
    main()
