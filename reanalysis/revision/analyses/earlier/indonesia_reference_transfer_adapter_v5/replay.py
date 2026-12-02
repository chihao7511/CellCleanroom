"""Independent persisted-prediction replay; imports no fit/baseline/selector and never refits."""
import numpy as np
import pandas as pd
import core as c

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


def paired(a,b):
    columns=['cell_id','donor_id','batch_id','y_true']
    if not a[columns].equals(b[columns]):raise ValueError('Identical query pairing required')
    donor_deltas=[]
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
    return checked_contrast


def run(ref):
    go,b,prepared,query_all,genes,inputs=c.authorize(ref,'replay')
    folder=c.HERE/'fit01';complete=c.read_ref(go['fit_complete'])
    names={'summary.json',*(key+'_predictions.csv.gz' for key in c.ARMS)}
    c.need(set(complete['outputs'])==names,'Exact prediction output inventory')
    for name,h in complete['outputs'].items():c.need(c.sha(folder/name)==h,'Persisted output hash')
    summary=c.read(folder/'summary.json')
    c.need(summary['query_pool']==24000 and summary['eligible_query_cells']==23776 and summary['shared_genes']==31742 and summary['labels']==c.LABELS,'Frozen denominator/labels/genes')
    c.need(set(summary['arms'])==set(c.ARMS) and set(summary['contrasts'])=={'Indonesia_minus_'+x for x in c.ARMS[1:]},'Exact arms/contrasts')
    query=pd.DataFrame(prepared['hiha'][0]);expected=query[['cell_id','donor_id','batch_id','evaluation_label']].rename(columns={'evaluation_label':'y_true'})
    frames={};checks={}
    for key in c.ARMS:
        frame=pd.read_csv(folder/(key+'_predictions.csv.gz'),dtype=str,keep_default_na=False)
        c.need(list(frame.columns)==['cell_id','donor_id','batch_id','y_true','y_pred'] and expected.astype(str).equals(frame[expected.columns]),'Exact ordered frozen prediction identity')
        checked=evaluate(frame,c.LABELS);compare(checked,summary['arms'][key])
        training=pd.DataFrame(prepared[key][0]);counts=training.evaluation_label.value_counts().to_dict()
        majority=min(counts,key=lambda label:(-counts[label],label))
        c.need(majority==summary['arms'][key]['training_majority_label'],'Frozen majority label')
        majority_frame=frame.copy();majority_frame.y_pred=majority
        compare(evaluate(majority_frame,c.LABELS),summary['arms'][key]['majority_baseline'])
        selected=summary['arms'][key]['training_genes']
        c.need(len(selected)==len(set(selected))==2000 and set(selected)<=set(genes),'Training gene identity inventory only, not refit verification')
        frames[key]=frame;checks[key]=checked
    contrasts={}
    for key in c.ARMS[1:]:
        contrast=paired(frames['Indonesia'],frames[key]);name='Indonesia_minus_'+key
        compare(contrast,summary['contrasts'][name]);c.need(summary['contrasts'][name]['definition']=='Indonesia minus '+key+' donor-equal accuracy','Contrast direction label')
        contrasts[name]=contrast
    for name,h in complete['outputs'].items():c.need(c.sha(folder/name)==h,'Outputs changed during replay')
    c.need(c.authorize(ref,'replay')==(go,b,prepared,query_all,genes,inputs),'Replay admission drift')
    c.write(c.HERE/'replay01/METRIC_REPLAY.json',dict(arms=checks,contrasts=contrasts))
    return dict(status='PASS_PREDICTION_METRIC_REPLAY_NOT_INDEPENDENT_REFIT',go=ref,code_sha256=c.code_pins(),bindings_sha256=c.sha(c.HERE/'BINDINGS.json'),
                fit_complete=go['fit_complete'],fit_exit=go['fit_exit'],metric_replay_sha256=c.sha(c.HERE/'replay01/METRIC_REPLAY.json'),
                count_values_read=False,models_refitted=0,annotation_truth_validated=False,scientific_closure=False,HTTP=0)
