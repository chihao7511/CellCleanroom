"""Future authorized raw-count baseline; not launched during preparation."""
import argparse
import json
import os
import platform
import warnings
from pathlib import Path

for env in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
    os.environ[env] = '4'

import numpy as np
import pandas as pd
import scipy
from scipy import sparse
import sklearn
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from threadpoolctl import threadpool_limits

from inspect_sources import sha, write
from prepare_panels import ROOT, PARENT, verify_freeze


def normalize(counts):
    x = sparse.csr_matrix(counts, dtype=np.float64)
    if not np.isfinite(x.data).all() or (x.data < 0).any() or (x.data != np.floor(x.data)).any():
        raise ValueError('Not raw counts')
    total = np.asarray(x.sum(1)).ravel()
    if (total <= 0).any():
        raise ValueError('Zero shared-gene count row: protocol amendment required')
    x = sparse.diags(10000 / total) @ x
    x.data = np.log1p(x.data)
    return x.tocsr()


def metrics(frame, labels):
    correct = frame.y_true == frame.y_pred
    donor = correct.groupby(frame.donor_id).mean()
    precision, recall, f1, support = precision_recall_fscore_support(
        frame.y_true, frame.y_pred, labels=labels, zero_division=0)
    return {'cells': len(frame), 'donors': len(donor), 'donor_equal_accuracy': float(donor.mean()),
            'pooled_cell_accuracy': float(correct.mean()), 'macro_precision': float(precision.mean()),
            'macro_recall': float(recall.mean()), 'macro_f1': float(f1.mean()),
            'donor_accuracy': donor.to_dict(), 'labels': labels,
            'confusion': confusion_matrix(frame.y_true, frame.y_pred, labels=labels).tolist(),
            'per_label': {l: {'precision': float(p), 'recall': float(r), 'f1': float(f), 'support': int(n)}
                          for l, p, r, f, n in zip(labels, precision, recall, f1, support)}}


def paired_contrast(left, right):
    columns = ['cell_id', 'donor_id', 'batch_id', 'y_true']
    if not left[columns].equals(right[columns]):
        raise ValueError('Reference predictions do not use identical query rows')
    delta = (left.y_true == left.y_pred).astype(float) - (right.y_true == right.y_pred).astype(float)
    frame = left[['donor_id', 'batch_id']].copy()
    frame['delta'] = delta
    if (frame.groupby('donor_id').batch_id.nunique() != 1).any():
        raise ValueError('Query donors cross batch clusters; frozen bootstrap invalid')
    donor = frame.groupby(['batch_id', 'donor_id']).delta.mean().reset_index()
    batch = donor.groupby('batch_id').delta.agg(['sum', 'count']).sort_index()
    out = {'definition': 'AIDA minus OneK donor-equal accuracy', 'difference': float(donor.delta.mean()),
           'donor_differences': dict(zip(donor.donor_id, donor.delta)), 'batch_clusters': len(batch),
           'interval_scope': 'Conditional batch-cluster bootstrap; no retraining, reference-donor or annotation uncertainty'}
    if len(batch) >= 6:
        rng = np.random.default_rng(2707)
        indices = rng.integers(0, len(batch), size=(10000, len(batch)))
        samples = batch['sum'].to_numpy()[indices].sum(1) / batch['count'].to_numpy()[indices].sum(1)
        out['ci95'] = np.quantile(samples, [0.025, 0.975], method='linear').tolist()
    else:
        out['ci95'] = None
    return out


def main(args):
    import anndata as ad
    if not str(ROOT).startswith('/path/to/home/'):
        raise RuntimeError('Server-only baseline')
    config = verify_freeze()
    digest = sha(ROOT / 'frozen/FROZEN_PROTOCOL.json')
    auth = json.loads(args.authorization.read_text())
    if (auth.get('frozen_protocol_sha256') != digest or auth.get('authorized_by_parent') is not True
            or auth.get('scope') != 'raw_count_pca_logistic_only' or auth.get('no_encoder_inference') is not True
            or auth.get('runner_sha256') != sha(Path(__file__))):
        raise ValueError('Explicit parent authorization bound to frozen protocol is required')
    independent = json.loads((ROOT / 'INDEPENDENT_PREPARATION_QA.json').read_text())
    if independent['status'] != 'PASS_PREPARATION_ONLY' or independent['frozen_protocol_sha256'] != digest:
        raise ValueError('Independent preparation verification missing')
    counts_receipt = json.loads((ROOT / 'selected_counts/COMPLETE.json').read_text())
    assert sha(ROOT / 'selected_counts/COMPLETE.json') == independent['counts_complete_sha256']
    panels_path = ROOT / 'panels/COMPLETE.json'
    assert sha(panels_path) == counts_receipt['panels_complete_sha256']
    assert sha(panels_path) == independent['panels_complete_sha256']
    panels = json.loads(panels_path.read_text())
    matching = [p for p in panels['panels'] if p['resolution'] == args.resolution
                and p['panel'] == args.panel and p['budget'] == args.budget]
    if len(matching) != 2 or not all(p['all_labels_present'] for p in matching):
        raise ValueError('Both reference panels with complete frozen label support are required')
    output = ROOT / 'results' / f'{args.resolution}_{args.panel}_{args.budget}'
    output.mkdir(parents=True, exist_ok=False)
    write(output / 'STARTED.json', {'protocol_sha256': digest, 'script_sha256': sha(Path(__file__)),
          'authorization_sha256': sha(args.authorization), 'versions': {'python': platform.python_version(),
          'sklearn': sklearn.__version__, 'numpy': np.__version__, 'scipy': scipy.__version__, 'anndata': ad.__version__}})
    query_all = pd.read_csv(ROOT / 'frozen' / (args.resolution + '_query_24000.csv.gz'), dtype={'cell_id': str, 'donor_id': str})
    query = query_all[query_all.eligible].copy()
    query_path = PARENT / 'selected_inputs/hiha_age_sex24_v1/full_counts.h5ad'
    query_receipt = json.loads((ROOT / 'source_snapshot/query_full_input_receipt.json').read_text())
    assert sha(query_path) == query_receipt['input_sha256']
    features = pd.read_csv(ROOT / 'frozen/shared_features.csv')
    genes = features.loc[features.included, 'gene_id'].tolist()
    labels = config['labels'][args.resolution]
    q = ad.read_h5ad(query_path)
    assert q.obs_names.is_unique and q.var_names.is_unique
    query_x = normalize(q[query.cell_id.tolist(), genes].X)
    frames, summaries = {}, {}
    for panel in sorted(matching, key=lambda p: p['reference']):
        key = panel['reference']
        manifest_path = ROOT / 'panels' / panel['manifest']
        assert sha(manifest_path) == panel['sha256']
        manifest = pd.read_csv(manifest_path, dtype={'cell_id': str, 'donor_id': str})
        receipt = counts_receipt['inputs'][key]
        path = ROOT / 'selected_counts' / receipt['file']
        assert sha(path) == receipt['sha256']
        train = ad.read_h5ad(path)
        assert train.obs_names.is_unique and train.var_names.is_unique
        x = normalize(train[manifest.cell_id.tolist(), genes].X)
        mean = np.asarray(x.mean(0)).ravel()
        variance = np.asarray(x.power(2).mean(0)).ravel() - mean ** 2
        chosen = np.lexsort((np.array(genes), -variance))[:2000]
        selected_genes = [genes[i] for i in chosen]
        with threadpool_limits(limits=4), warnings.catch_warnings():
            warnings.simplefilter('error', ConvergenceWarning)
            pca = PCA(n_components=50, svd_solver='randomized', random_state=42)
            z = pca.fit_transform(x[:, chosen].toarray())
            classifier = LogisticRegression(C=1.0, solver='lbfgs', max_iter=2000, class_weight=None)
            classifier.fit(z, manifest.evaluation_label.to_numpy())
            predictions = classifier.predict(pca.transform(query_x[:, chosen].toarray()))
        frame = query[['cell_id', 'donor_id', 'batch_id']].copy()
        frame['y_true'] = query.evaluation_label.to_numpy()
        frame['y_pred'] = predictions
        frames[key] = frame.reset_index(drop=True)
        frame.to_csv(output / (key + '_predictions.csv.gz'), index=False)
        summary = metrics(frame, labels)
        train_counts = manifest.evaluation_label.value_counts()
        majority = sorted(train_counts.index, key=lambda l: (-train_counts[l], l))[0]
        majority_frame = frame.copy()
        majority_frame['y_pred'] = majority
        summary['training_majority_label'] = majority
        summary['majority_baseline'] = metrics(majority_frame, labels)
        summary['training_genes'] = selected_genes
        summary['pca_explained_variance_ratio'] = pca.explained_variance_ratio_.tolist()
        summaries[key] = summary
    result = {'query_pool': 24000, 'eligible_query_cells': len(query), 'labels': labels,
              'arms': summaries, 'contrast': paired_contrast(frames['aida_v2'], frames['onek1k'])}
    write(output / 'summary.json', result)
    write(output / 'COMPLETE.json', {'frozen_protocol_sha256': digest, 'script_sha256': sha(Path(__file__)),
          'panels_complete_sha256': sha(panels_path),
          'counts_complete_sha256': sha(ROOT / 'selected_counts/COMPLETE.json'),
          'preparation_qa_sha256': sha(ROOT / 'INDEPENDENT_PREPARATION_QA.json'),
          'outputs': {p.name: sha(p) for p in output.iterdir() if p.is_file()},
          'status': 'EXECUTED_NOT_INDEPENDENTLY_REPLAYED', 'scientific_closure': False})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--authorization', type=Path, required=True)
    parser.add_argument('--resolution', choices=['exact', 'coarse'], required=True)
    parser.add_argument('--panel', choices=['native', 'matched'], required=True)
    parser.add_argument('--budget', type=int, choices=[3000, 6000, 12000], required=True)
    main(parser.parse_args())
