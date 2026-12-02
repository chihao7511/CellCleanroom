"""Frozen baseline functions reused verbatim; no old input routing or selectors."""
import warnings
import numpy as np
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from threadpoolctl import threadpool_limits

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


def fit_predict(x, query_x, genes, manifest):
    mean = np.asarray(x.mean(0)).ravel()
    variance = np.asarray(x.power(2).mean(0)).ravel() - mean ** 2
    chosen = np.lexsort((np.array(genes), -variance))[:2000]
    selected_genes = [genes[i] for i in chosen]
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        pca = PCA(n_components=50, svd_solver='randomized', random_state=42)
        z = pca.fit_transform(x[:, chosen].toarray())
        classifier = LogisticRegression(C=1.0, solver='lbfgs', max_iter=2000, class_weight=None)
        classifier.fit(z, manifest.evaluation_label.to_numpy())
        predictions = classifier.predict(pca.transform(query_x[:, chosen].toarray()))
    return predictions, selected_genes, pca.explained_variance_ratio_
