"""Fresh-disk verifier and prediction replay. No producer implementation imports."""
import argparse
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent / 'external_execution_v1'


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    if path.exists():
        raise FileExistsError('Independent receipt is immutable: ' + str(path))
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')


def evaluate(frame, labels):
    if not frame.cell_id.is_unique or frame[['cell_id', 'donor_id', 'batch_id', 'y_true', 'y_pred']].isna().any().any():
        raise ValueError('Duplicate or missing prediction identity/label')
    positions = {label: i for i, label in enumerate(labels)}
    confusion = np.zeros((len(labels), len(labels)), dtype=int)
    for truth, predicted in zip(frame.y_true, frame.y_pred):
        if truth not in positions or predicted not in positions:
            raise ValueError('Prediction outside frozen label scope')
        confusion[positions[truth], positions[predicted]] += 1
    tp = np.diag(confusion)
    actual, predicted = confusion.sum(1), confusion.sum(0)
    recall = np.divide(tp, actual, out=np.zeros(len(labels)), where=actual != 0)
    precision = np.divide(tp, predicted, out=np.zeros(len(labels)), where=predicted != 0)
    f1 = np.divide(2 * tp, actual + predicted, out=np.zeros(len(labels)), where=(actual + predicted) != 0)
    per_donor = {}
    for donor in sorted(frame.donor_id.unique()):
        rows = frame[frame.donor_id == donor]
        per_donor[donor] = float(np.mean(rows.y_true.to_numpy() == rows.y_pred.to_numpy()))
    return {'cells': len(frame), 'donors': len(per_donor), 'donor_equal_accuracy': float(np.mean(list(per_donor.values()))),
            'pooled_cell_accuracy': float(tp.sum() / len(frame)), 'macro_precision': float(precision.mean()),
            'macro_recall': float(recall.mean()), 'macro_f1': float(f1.mean()), 'donor_accuracy': per_donor,
            'labels': labels, 'confusion': confusion.tolist(),
            'per_label': {l: {'precision': float(p), 'recall': float(r), 'f1': float(f), 'support': int(n)}
                          for l, p, r, f, n in zip(labels, precision, recall, f1, actual)}}


def compare(expected, actual, path='root'):
    if isinstance(expected, dict):
        for key, value in expected.items():
            compare(value, actual[key], path + '.' + key)
    elif isinstance(expected, list):
        if len(expected) != len(actual):
            raise ValueError(path + ': length mismatch')
        for i, (left, right) in enumerate(zip(expected, actual)):
            compare(left, right, path + '.' + str(i))
    elif isinstance(expected, (float, int)) and not isinstance(expected, bool):
        if not np.isfinite(actual) or not np.isclose(expected, actual, atol=1e-12, rtol=0):
            raise ValueError(path + ': numerical mismatch')
    elif expected != actual:
        raise ValueError(path + ': identity mismatch')


def replay(folder):
    if not folder.resolve().is_relative_to((ROOT / 'results').resolve()):
        raise ValueError('Result replay writes only within this owned results folder')
    complete = json.loads((folder / 'COMPLETE.json').read_text())
    for name, expected in complete['outputs'].items():
        assert digest(folder / name) == expected, name
    config = json.loads((ROOT / 'frozen/FROZEN_PROTOCOL.json').read_text())
    assert digest(ROOT / 'frozen/FROZEN_PROTOCOL.json') == complete['frozen_protocol_sha256']
    for name, expected in config['outputs'].items():
        assert digest(ROOT / 'frozen' / name) == expected
    assert digest(ROOT / 'panels/COMPLETE.json') == complete['panels_complete_sha256']
    panel_receipt = json.loads((ROOT / 'panels/COMPLETE.json').read_text())
    resolution, panel, budget = folder.name.split('_')
    labels = config['labels'][resolution]
    query = pd.read_csv(ROOT / 'frozen' / (resolution + '_query_24000.csv.gz'), dtype={'cell_id': str, 'donor_id': str})
    query = query[query.eligible].reset_index(drop=True)
    expected_rows = query[['cell_id', 'donor_id', 'batch_id', 'evaluation_label']].rename(columns={'evaluation_label': 'y_true'})
    summary = json.loads((folder / 'summary.json').read_text())
    frames, donor_deltas = {}, []
    for source in ['aida_v2', 'onek1k']:
        frame = pd.read_csv(folder / (source + '_predictions.csv.gz'), dtype=str)
        if not expected_rows.astype(str).equals(frame[expected_rows.columns]):
            raise ValueError('Prediction rows differ from fixed eligible query mask: ' + source)
        checked = evaluate(frame, labels)
        compare(checked, summary['arms'][source])
        training = pd.read_csv(ROOT / 'panels' / f'{resolution}_{panel}_{source}_{budget}.csv.gz', dtype=str)
        selected_panel = [item for item in panel_receipt['panels'] if item['manifest'] == f'{resolution}_{panel}_{source}_{budget}.csv.gz']
        assert len(selected_panel) == 1
        assert digest(ROOT / 'panels' / selected_panel[0]['manifest']) == selected_panel[0]['sha256']
        counts = training.evaluation_label.value_counts().to_dict()
        majority = min(counts, key=lambda label: (-counts[label], label))
        assert majority == summary['arms'][source]['training_majority_label']
        majority_frame = frame.copy()
        majority_frame.y_pred = majority
        compare(evaluate(majority_frame, labels), summary['arms'][source]['majority_baseline'])
        frames[source] = frame
    a, b = frames['aida_v2'], frames['onek1k']
    for donor in sorted(a.donor_id.unique()):
        index = a.donor_id == donor
        batches = a.loc[index, 'batch_id'].unique()
        if len(batches) != 1:
            raise ValueError('Donor crosses frozen bootstrap clusters')
        difference = np.mean((a.loc[index, 'y_true'].to_numpy() == a.loc[index, 'y_pred'].to_numpy()).astype(float)
                            - (b.loc[index, 'y_true'].to_numpy() == b.loc[index, 'y_pred'].to_numpy()).astype(float))
        donor_deltas.append((batches[0], donor, float(difference)))
    batch_ids = sorted(set(row[0] for row in donor_deltas))
    batches = [[row[2] for row in donor_deltas if row[0] == batch] for batch in batch_ids]
    checked_contrast = {'difference': float(np.mean([row[2] for row in donor_deltas])),
        'donor_differences': {row[1]: row[2] for row in donor_deltas}, 'batch_clusters': len(batches)}
    if len(batches) >= 6:
        rng = np.random.default_rng(2707)
        values = []
        for _ in range(10000):
            sample = rng.integers(len(batches), size=len(batches))
            values.append(np.mean([value for index in sample for value in batches[index]]))
        checked_contrast['ci95'] = np.percentile(values, [2.5, 97.5], method='linear').tolist()
    else:
        checked_contrast['ci95'] = None
    compare(checked_contrast, summary['contrast'])
    assert summary['query_pool'] == 24000 and summary['eligible_query_cells'] == len(query)
    save(folder / 'INDEPENDENT_REPLAY.json', {'status': 'PASS_NUMERICAL_REPLAY_ONLY',
        'verified_at': datetime.now(timezone.utc).isoformat(), 'verifier_sha256': digest(Path(__file__)),
        'frozen_protocol_sha256': digest(ROOT / 'frozen/FROZEN_PROTOCOL.json'),
        'results_complete_sha256': digest(folder / 'COMPLETE.json'), 'summary_sha256': digest(folder / 'summary.json'),
        'paired_contrast': checked_contrast, 'scientific_closure': False})


def preparation(check_counts):
    config_file = ROOT / 'frozen/FROZEN_PROTOCOL.json'
    config = json.loads(config_file.read_text())
    rules = json.loads((ROOT / 'DESIGN_RULES.json').read_text())
    assert digest(ROOT / 'DESIGN_RULES.json') == config['rules_sha256']
    for name, expected in config['outputs'].items():
        assert digest(config_file.parent / name) == expected, name
    panel_complete = ROOT / 'panels/COMPLETE.json'
    panel_receipt = json.loads(panel_complete.read_text())
    assert digest(config_file) == panel_receipt['frozen_protocol_sha256']
    count_complete = None
    if check_counts:
        count_complete = json.loads((ROOT / 'selected_counts/COMPLETE.json').read_text())
        assert count_complete['frozen_protocol_sha256'] == digest(config_file)
        assert count_complete['panels_complete_sha256'] == digest(panel_complete)
    ontology_json = json.loads((ROOT / 'cl-basic-v2026-06-08.json').read_text())
    assert digest(ROOT / 'cl-basic-v2026-06-08.json') == config['ontology_sha256']
    edges = {}
    for edge in ontology_json['graphs'][0]['edges']:
        if edge['pred'] == 'is_a':
            child = edge['sub'].split('/')[-1].replace('_', ':')
            parent = edge['obj'].split('/')[-1].replace('_', ':')
            edges.setdefault(child, []).append(parent)
    def map_coarse(term):
        seen, queue = set(), [term]
        while queue:
            node = queue.pop()
            if node not in seen:
                seen.add(node)
                queue += edges.get(node, [])
        found = set(rules['coarse_roots']) & seen
        return sorted(found)[0] if len(found) == 1 else 'UNKNOWN'
    records, query_summary, count_summary = [], {}, {}
    panels = {}
    for resolution in config['labels']:
        query = pd.read_csv(ROOT / 'frozen' / (resolution + '_query_24000.csv.gz'), dtype={'cell_id': str, 'donor_id': str})
        source_query = pd.read_csv(PARENT / 'selected_inputs/hiha_age_sex24_v1/full_manifest.csv', dtype=str)
        assert len(query) == 24000 and query.cell_id.is_unique
        assert query.cell_id.tolist() == source_query.cell_id.tolist()
        for col in ['donor_id', 'batch_id', 'cell_type_ontology_term_id', 'AIFI_L3']:
            assert query[col].astype(str).equals(source_query[col].astype(str)), col
        expected = source_query.cell_type_ontology_term_id if resolution == 'exact' else source_query.cell_type_ontology_term_id.map(map_coarse)
        mask = expected.isin(config['labels'][resolution]) & (source_query.AIFI_L3 != 'GZMK+ memory CD4 Treg')
        assert mask.equals(query.eligible)
        assert expected.astype(str).equals(query.evaluation_label.astype(str))
        retained = query[mask]
        query_summary[resolution] = {'eligible_cells': len(retained), 'excluded_cells': 24000 - len(retained),
            'donors': retained.donor_id.nunique(), 'batches': retained.batch_id.nunique(),
            'retained_by_donor': retained.donor_id.value_counts().sort_index().to_dict()}
    for key, frozen_donors in config['donors'].items():
        parent_metadata = PARENT / 'metadata' / key
        meta = json.loads((parent_metadata / 'COMPLETE.json').read_text())
        assert digest(parent_metadata / 'obs.pkl') == meta['output_sha256']['obs.pkl']
        original = pd.read_pickle(parent_metadata / 'obs.pkl')
        assert original.index.is_unique
        allowed_donors = {}
        controls = {'LONZA3038016', 'LONZA3038097', 'LONZA3038099', 'LONZA3038306', 'LONZA3030004', 'LONZA3061635',
                    'SG_HEL_H141', 'SG_HEL_H185', 'SG_HEL_H203', 'SG_HEL_H239', 'SG_HEL_H347'}
        for donor in original.donor_id.astype(str).unique():
            if key == 'aida_v2':
                allowed_donors[donor] = donor not in controls and donor not in ('nan', '', 'unknown')
            else:
                match = re.fullmatch(r'(\d+)_(\d+)', donor)
                allowed_donors[donor] = bool(match and match[1] == match[2] and donor != '88_88')
        base = original.donor_id.astype(str).map(allowed_donors).astype(bool)
        if key == 'aida_v2':
            base &= ~original.Annotation_Level4.astype(str).str.startswith('flagged_')
            base &= ~original.library_id.astype(str).isin(['SG_HEL_B011_L002', 'SG_HEL_B021_L001'])
        else:
            base &= original['predicted.celltype.l2'].astype(str) != 'Doublet'
        scope = base & original.cell_type_ontology_term_id.astype(str).isin(config['labels']['exact'])
        counts = original.loc[scope].groupby('donor_id', observed=True).size()
        candidates = counts[counts >= 500].index.astype(str)
        expected_donors = sorted(candidates, key=lambda d: (
            hashlib.sha256((rules['donor_salt'] + ':' + key + ':' + d).encode()).hexdigest(), d))[:24]
        assert frozen_donors == expected_donors and len(expected_donors) == 24
        mapped = original.cell_type_ontology_term_id.astype(str).map(map_coarse)
        for panel in panel_receipt['panels']:
            if panel['reference'] != key:
                continue
            path = ROOT / 'panels' / panel['manifest']
            assert digest(path) == panel['sha256']
            frame = pd.read_csv(path, dtype=str)
            assert frame.cell_id.is_unique and len(frame) == panel['budget']
            assert set(frame.donor_id) == set(frozen_donors)
            assert (frame.groupby('donor_id').size() == panel['budget'] // 24).all()
            source = original.loc[frame.cell_id]
            assert base.loc[frame.cell_id].all()
            for column in ['donor_id', 'cell_type_ontology_term_id']:
                assert frame[column].tolist() == source[column].astype(str).tolist()
            labels = source.cell_type_ontology_term_id.astype(str) if panel['resolution'] == 'exact' else mapped.loc[frame.cell_id]
            assert frame.evaluation_label.tolist() == labels.tolist()
            assert set(labels) == set(config['labels'][panel['resolution']])
            assert panel['label_counts'] == frame.evaluation_label.value_counts().to_dict()
            salt = rules['cell_salt'] + ':' + key + ':' + panel['resolution'] + ':'
            all_labels = original.cell_type_ontology_term_id.astype(str) if panel['resolution'] == 'exact' else mapped
            full_eligible = original[base & all_labels.isin(config['labels'][panel['resolution']])]
            for donor in frozen_donors:
                donor_source = full_eligible[full_eligible.donor_id.astype(str) == donor]
                selected = frame[frame.donor_id == donor]
                groups = [None] if panel['panel'] == 'native' else config['labels'][panel['resolution']]
                for label in groups:
                    candidate_ids = donor_source.index if label is None else donor_source.index[all_labels.loc[donor_source.index] == label]
                    actual_ids = selected.cell_id if label is None else selected.loc[selected.evaluation_label == label, 'cell_id']
                    ordered = sorted(map(str, candidate_ids), key=lambda value: (hashlib.sha256((salt + value).encode()).hexdigest(), value))
                    assert actual_ids.tolist() == ordered[:len(actual_ids)]
            panels[key, panel['resolution'], panel['panel'], panel['budget']] = frame
            records.append({'manifest': panel['manifest'], 'sha256': digest(path), 'cells': len(frame), 'donors': 24})
        if check_counts:
            import anndata as ad
            import h5py
            from anndata.io import sparse_dataset
            receipt_path = ROOT / 'selected_counts' / (key + '_receipt.json')
            receipt = json.loads(receipt_path.read_text())
            assert receipt == count_complete['inputs'][key]
            path = receipt_path.parent / receipt['file']
            assert digest(path) == receipt['sha256']
            selected = ad.read_h5ad(path)
            expected_union = sorted(set(cell for k, f in panels.items() if k[0] == key for cell in f.cell_id))
            assert selected.obs_names.tolist() == expected_union
            source_indices = original.index.get_indexer(expected_union)
            assert np.array_equal(source_indices, selected.obs.source_row_index.to_numpy())
            source_asset = config['source_assets'][key]
            different_values = 0
            with h5py.File(source_asset['path'], 'r') as handle:
                matrix = sparse_dataset(handle[source_asset['counts_location']])
                for start in range(0, len(original), 20000):
                    positions = np.flatnonzero((source_indices >= start) & (source_indices < start + 20000))
                    if len(positions):
                        block = matrix[start:min(start + 20000, len(original))]
                        delta = block[source_indices[positions] - start].tocsr() - selected.X[positions]
                        delta.eliminate_zeros()
                        different_values += delta.nnz
            assert different_values == 0
            features = pd.read_csv(ROOT / 'source_snapshot' / key / 'var.csv.gz', index_col=0)
            assert selected.var_names.tolist() == features.index.astype(str).tolist()
            assert np.isfinite(selected.X.data).all() and (selected.X.data >= 0).all()
            assert (selected.X.data == np.floor(selected.X.data)).all()
            count_summary[key] = {'cells': selected.n_obs, 'genes': selected.n_vars,
                'sha256': digest(path), 'all_selected_values_compared_to_source': True, 'different_values': different_values}
    for resolution in config['labels']:
        for panel_name in ['native', 'matched']:
            for size in [3000, 6000, 12000]:
                a = panels.get(('aida_v2', resolution, panel_name, size))
                b = panels.get(('onek1k', resolution, panel_name, size))
                if a is None or b is None:
                    assert panel_name == 'matched'
                    continue
                if panel_name == 'matched':
                    expected = np.sum(config['composition'][resolution]['incremental_targets'][:[3000, 6000, 12000].index(size) + 1], axis=0)
                    for frame in [a, b]:
                        actual = frame.evaluation_label.value_counts().reindex(config['labels'][resolution], fill_value=0).to_numpy()
                        assert np.array_equal(actual, expected)
                if size > 3000:
                    previous = 3000 if size == 6000 else 6000
                    for key in ['aida_v2', 'onek1k']:
                        assert set(panels[key, resolution, panel_name, previous].cell_id).issubset(
                            set(panels[key, resolution, panel_name, size].cell_id))
    features = pd.read_csv(ROOT / 'frozen/shared_features.csv')
    genes = features.loc[features.included, 'gene_id'].tolist()
    assert genes == sorted(set(genes)) and len(genes) == 31743
    for source in ['hiha', 'aida_v2', 'onek1k']:
        var = pd.read_csv(ROOT / 'source_snapshot' / source / 'var.csv.gz', index_col=0)
        assert var.index.is_unique and set(genes).issubset(var.index)
        assert var.loc[genes, 'feature_name'].tolist() == features.loc[features.included, 'symbol'].tolist()
        assert (var.loc[genes, 'feature_biotype'] == 'gene').all()
    if check_counts:
        import anndata as ad
        query_receipt = json.loads((ROOT / 'source_snapshot/query_full_input_receipt.json').read_text())
        query_path = PARENT / 'selected_inputs/hiha_age_sex24_v1/full_counts.h5ad'
        assert digest(query_path) == query_receipt['input_sha256']
        query_counts = ad.read_h5ad(query_path)
        assert query_counts.obs_names.tolist() == source_query.cell_id.tolist()
        assert np.isfinite(query_counts.X.data).all() and (query_counts.X.data >= 0).all()
        assert (query_counts.X.data == np.floor(query_counts.X.data)).all()
        assert (np.asarray(query_counts[:, genes].X.sum(1)).ravel() > 0).all()
        count_summary['hiha'] = {'cells': query_counts.n_obs, 'genes': query_counts.n_vars,
            'sha256': digest(query_path), 'matches_parent_fixed_query_receipt': True,
            'all_selected_values_compared_to_full_source': False,
            'boundary': 'Inherited parent raw-source extraction receipt; independently rehashed fixed file and checked count values, IDs and shared-gene totals'}
    receipt = {'status': 'PASS_PREPARATION_ONLY' if check_counts else 'PASS_METADATA_PANELS_ONLY',
        'verified_at': datetime.now(timezone.utc).isoformat(), 'verifier_sha256': digest(Path(__file__)),
        'frozen_protocol_sha256': digest(config_file), 'panels_complete_sha256': digest(panel_complete),
        'panels_verified': len(records), 'panel_checks': records, 'query': query_summary,
        'selected_counts': count_summary, 'shared_genes': len(genes), 'prediction_results_exist': (ROOT / 'results').exists(),
        'counts_complete_sha256': digest(ROOT / 'selected_counts/COMPLETE.json') if check_counts else None,
        'scientific_closure': False, 'human_review_claimed': False}
    save(ROOT / ('INDEPENDENT_PREPARATION_QA.json' if check_counts else 'INDEPENDENT_PANEL_QA.json'), receipt)
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['panels', 'counts', 'replay'])
    parser.add_argument('--result', type=Path)
    args = parser.parse_args()
    if args.mode == 'replay':
        if args.result is None:
            parser.error('--result is required for replay')
        replay(args.result)
    else:
        preparation(args.mode == 'counts')
