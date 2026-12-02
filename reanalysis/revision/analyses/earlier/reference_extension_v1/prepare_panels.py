"""Materialize frozen ID panels and selected raw counts, never predictions."""
import argparse
import json
import os
import time
import warnings
from pathlib import Path

for env in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
    os.environ[env] = '4'

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import milp, Bounds, LinearConstraint

from inspect_sources import sha, write
from reference_design import ROOT, PARENT, load_frames, eligible, ontology, coarse_label, rank, native_ids


def bounded_transport(capacity, number, target):
    nd, nl = capacity.shape
    matrix = sparse.vstack([sparse.kron(sparse.eye(nd), np.ones((1, nl))),
                            sparse.kron(np.ones((1, nd)), sparse.eye(nl))], format='csc')
    rhs = np.r_[np.full(nd, number), target]
    cost = np.array([int(rank('quota-v1', i)[:8], 16) % 1000000 for i in range(nd * nl)])
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='Unrecognized options detected.*threads.*')
        fit = milp(cost, integrality=np.ones(nd * nl), bounds=Bounds(0, capacity.ravel()),
                   constraints=LinearConstraint(matrix, rhs, rhs),
                   options={'threads': 4, 'time_limit': 60, 'mip_rel_gap': 0.0})
    if not fit.success:
        raise ValueError('NOT_ESTIMABLE exact transport: ' + str(fit.message))
    q = np.rint(fit.x).astype(int).reshape(nd, nl)
    if (not np.allclose(fit.x, q.ravel(), atol=1e-6, rtol=0) or (q < 0).any()
            or (q > capacity).any() or not (q.sum(1) == number).all()
            or not np.array_equal(q.sum(0), target)):
        raise ValueError('Invalid integer quotas')
    return q


def verify_freeze():
    p = ROOT / 'frozen/FROZEN_PROTOCOL.json'
    config = json.loads(p.read_text())
    for file, expected in config['outputs'].items():
        assert sha(p.parent / file) == expected, file
    assert sha(ROOT / 'reference_design.py') == config['script_sha256']
    assert sha(ROOT / 'DESIGN_RULES.json') == config['rules_sha256']
    assert sha(ROOT / 'cl-basic-v2026-06-08.json') == config['ontology_sha256']
    return config


def select():
    config = verify_freeze()
    rules = json.loads((ROOT / 'DESIGN_RULES.json').read_text())
    dest = ROOT / 'panels'
    dest.mkdir(exist_ok=False)
    frames = load_frames()
    _, ancestors, _ = ontology(ROOT / 'cl-basic-v2026-06-08.json')
    for frame in frames.values():
        frame['exact'] = frame.cell_type_ontology_term_id
        frame['coarse'] = frame.exact.map(lambda x: coarse_label(x, ancestors, rules['coarse_roots']))
    results, matched_status = [], {}

    def save(key, resolution, panel, number, ids):
        frame = frames[key].loc[ids].copy()
        assert frame.index.is_unique and len(frame) == number * 24
        assert (frame.groupby('donor_id', observed=True).size() == number).all()
        frame['evaluation_label'] = frame[resolution]
        filename = f'{resolution}_{panel}_{key}_{number * 24}.csv.gz'
        frame.to_csv(dest / filename, index_label='cell_id')
        counts = frame.evaluation_label.value_counts().to_dict()
        donor_support = frame.groupby('evaluation_label').donor_id.nunique().to_dict()
        results.append({'reference': key, 'resolution': resolution, 'panel': panel,
            'budget': number * 24, 'manifest': filename, 'sha256': sha(dest / filename),
            'label_counts': counts, 'label_donor_support': donor_support,
            'all_labels_present': set(counts) == set(config['labels'][resolution])})

    for resolution, labels in config['labels'].items():
        subsets, salts = {}, {}
        for key, donors in config['donors'].items():
            subsets[key] = eligible(frames[key], resolution, labels)
            salts[key] = rules['cell_salt'] + ':' + key + ':' + resolution
            for number in [125, 250, 500]:
                save(key, resolution, 'native', number,
                     native_ids(subsets[key], donors, number, salts[key]))
        pending = []
        try:
            for key, donors in config['donors'].items():
                sub = subsets[key]
                cap = pd.crosstab(sub.donor_id, sub[resolution]).reindex(
                    index=donors, columns=labels, fill_value=0).to_numpy(dtype=int)
                groups = sub.groupby(['donor_id', resolution], observed=True).groups
                ranked = {(d, l): sorted(map(str, groups.get((d, l), [])),
                    key=lambda x: (rank(salts[key], x), x)) for d in donors for l in labels}
                used = np.zeros_like(cap)
                for number, increment, target in zip([125, 250, 500], [125, 125, 250],
                                                     config['composition'][resolution]['incremental_targets']):
                    used += bounded_transport(cap - used, increment, np.array(target))
                    ids = [cell for i, d in enumerate(donors) for j, label in enumerate(labels)
                           for cell in ranked[d, label][:used[i, j]]]
                    pending.append((key, resolution, 'matched', number, ids))
            for item in pending:
                save(*item)
            matched_status[resolution] = 'FEASIBLE_EXACT_CLASS_MATCH_AT_ALL_THREE_BUDGETS'
        except ValueError as error:
            matched_status[resolution] = str(error)
    write(dest / 'COMPLETE.json', {'frozen_protocol_sha256': sha(ROOT / 'frozen/FROZEN_PROTOCOL.json'),
          'script_sha256': sha(Path(__file__)), 'model_outputs_used': False, 'performance_run': False,
          'matched_status': matched_status, 'panels': results})
    print(json.dumps({'matched_status': matched_status, 'panels': len(results)}, indent=2), flush=True)


def counts():
    import anndata as ad
    import h5py
    from anndata.io import sparse_dataset
    from anndata._io.specs import read_elem
    config = verify_freeze()
    panels = json.loads((ROOT / 'panels/COMPLETE.json').read_text())
    dest = ROOT / 'selected_counts'
    dest.mkdir(exist_ok=False)
    receipts = {}
    for key in config['donors']:
        ids = set()
        for panel in panels['panels']:
            if panel['reference'] == key:
                path = ROOT / 'panels' / panel['manifest']
                assert sha(path) == panel['sha256']
                ids.update(pd.read_csv(path, usecols=['cell_id']).cell_id)
        ids = sorted(ids)
        source = config['source_assets'][key]
        path = Path(source['path'])
        print('HASHING_SOURCE', key, flush=True)
        assert sha(path) == source['sha256']
        with h5py.File(path, 'r') as file:
            obs = read_elem(file['obs'])
            assert obs.index.is_unique
            index = obs.index.get_indexer(ids)
            assert (index >= 0).all()
            order = np.argsort(index)
            sorted_index = index[order]
            matrix = sparse_dataset(file[source['counts_location']])
            chunks = []
            for start in range(0, len(obs), 20000):
                end = min(len(obs), start + 20000)
                selected = sorted_index[(sorted_index >= start) & (sorted_index < end)]
                if len(selected):
                    chunks.append(matrix[start:end][selected - start].tocsr())
            x = sparse.vstack(chunks, format='csr')[np.argsort(order)]
            var = read_elem(file['raw/var'] if source['counts_location'].startswith('raw/') else file['var'])
            selected_obs = obs.loc[ids].copy()
        x.sum_duplicates()
        x.sort_indices()
        if (not np.isfinite(x.data).all() or (x.data < 0).any()
                or not (x.data == np.floor(x.data)).all() or (np.asarray(x.sum(1)).ravel() <= 0).any()):
            raise ValueError('Count-value gate failed')
        assert var.index.is_unique
        selected_obs['source_row_index'] = index
        selected_obs['cellcleanroom_cell_id'] = ids
        a = ad.AnnData(x, obs=selected_obs, var=var)
        a.uns['source_sha256'] = source['sha256']
        a.uns['count_slot'] = source['counts_location']
        a.uns['frozen_protocol_sha256'] = sha(ROOT / 'frozen/FROZEN_PROTOCOL.json')
        output = dest / (key + '_union_counts.h5ad')
        a.write_h5ad(output, compression='gzip')
        pd.DataFrame({'cell_id': ids, 'source_row_index': index,
                      'donor_id': selected_obs.donor_id.astype(str).to_numpy()}).to_csv(
            dest / (key + '_union_rows.csv.gz'), index=False)
        receipts[key] = {'file': output.name, 'sha256': sha(output), 'cells': len(ids),
            'genes': len(var), 'source_sha256': source['sha256'], 'source_count_slot': source['counts_location'],
            'count_compatible_all_selected_values': True, 'zero_rows': 0,
            'cell_ids_sha256': rank('ordered-json-ids-v1', json.dumps(ids, separators=(',', ':'))),
            'gene_ids_sha256': rank('ordered-json-ids-v1', json.dumps(var.index.astype(str).tolist(), separators=(',', ':'))),
            'rows_sha256': sha(dest / (key + '_union_rows.csv.gz'))}
        write(dest / (key + '_receipt.json'), receipts[key])
        print('COUNTS_READY', key, len(ids), len(var), flush=True)
    write(dest / 'COMPLETE.json', {'script_sha256': sha(Path(__file__)),
          'frozen_protocol_sha256': sha(ROOT / 'frozen/FROZEN_PROTOCOL.json'),
          'panels_complete_sha256': sha(ROOT / 'panels/COMPLETE.json'), 'inputs': receipts,
          'performance_run': False, 'source_matrices_rehashed': True})


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('command', choices=['select', 'counts'])
    args = p.parse_args()
    if not str(ROOT).startswith('/path/to/home/'):
        raise RuntimeError('Actual source processing is server-only')
    try:
        globals()[args.command]()
    except Exception:
        import traceback
        write(ROOT / ('FAILED_' + args.command + '_' + str(time.time_ns()) + '.json'),
              {'traceback': traceback.format_exc(), 'performance_run': False})
        raise
