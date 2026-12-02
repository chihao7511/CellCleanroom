"""Metadata-only frozen selection; never reads model scores."""
import argparse
import hashlib
import json
import re
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy import sparse

from inspect_sources import sha, write, ANNOTATIONS

ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent / 'external_execution_v1'
KEYS = ['hiha', 'aida_v2', 'onek1k']
CONTROLS = {'LONZA3038016', 'LONZA3038097', 'LONZA3038099',
            'LONZA3038306', 'LONZA3030004', 'LONZA3061635'}
MEDICATION = {'SG_HEL_H141', 'SG_HEL_H185', 'SG_HEL_H203', 'SG_HEL_H239', 'SG_HEL_H347'}
BAD_LIBRARIES = {'SG_HEL_B011_L002', 'SG_HEL_B021_L001'}


def rank(salt, value):
    return hashlib.sha256((salt + ':' + str(value)).encode()).hexdigest()


def donor_reason(key, value):
    if pd.isna(value) or str(value).lower() in ('', 'nan', 'unknown', 'na'):
        return 'MISSING_DONOR'
    value = str(value)
    if key == 'aida_v2':
        if value in CONTROLS:
            return 'SHARED_CONTROL'
        if value in MEDICATION:
            return 'AUTHOR_MEDICATION_EXCLUSION'
    if key == 'onek1k':
        if value in {'88_88', '966_967'}:
            return 'AUTHOR_EXCLUDED'
        if value == '870_871':
            return 'AUTHOR_CONDITIONAL_ID_UNRESOLVED'
        match = re.fullmatch(r'(\d+)_(\d+)', value)
        if not match:
            return 'UNRECOGNIZED_DONOR_FORMAT'
        if match[1] != match[2]:
            return 'UNEQUAL_COMPOUND_UNRESOLVED'
    return ''


def label_reason(key, row):
    if key == 'aida_v2' and str(row.get('Annotation_Level4', '')).startswith('flagged_'):
        return 'FLAGGED_AUTHOR_LABEL'
    if key == 'aida_v2' and row.get('library_id') in BAD_LIBRARIES:
        return 'AUTHOR_DOUBLET_LIBRARY'
    if key == 'onek1k' and row.get('predicted.celltype.l2') == 'Doublet':
        return 'AUTHOR_DOUBLET'
    if key == 'hiha' and row.get('AIFI_L3') == 'GZMK+ memory CD4 Treg':
        return 'NATIVE_ONTOLOGY_SUBTYPE_CONFLICT'
    return ''


def ontology(path):
    graph = json.loads(path.read_text())['graphs'][0]
    def term(iri):
        return iri.rsplit('/', 1)[-1].replace('CL_', 'CL:')
    names = {term(n['id']): n.get('lbl', '') for n in graph['nodes'] if n.get('type') == 'CLASS'}
    parents = defaultdict(set)
    for edge in graph['edges']:
        if edge['pred'] == 'is_a':
            parents[term(edge['sub'])].add(term(edge['obj']))
    ancestors = {}
    for node in names:
        found, queue = set(), deque([node])
        while queue:
            current = queue.popleft()
            if current in found:
                continue
            found.add(current)
            queue.extend(sorted(parents[current]))
        ancestors[node] = found
    return names, ancestors, parents


def coarse_label(term, ancestors, roots):
    matches = set(roots) & ancestors.get(term, set())
    return next(iter(matches)) if len(matches) == 1 else 'UNKNOWN'


def ancestry_path(term, root, parents):
    queue = deque([[term]])
    seen = set()
    while queue:
        path = queue.popleft()
        if path[-1] == root:
            return path
        if path[-1] not in seen:
            seen.add(path[-1])
            queue.extend(path + [p] for p in sorted(parents[path[-1]]))
    return []


def allocate(probabilities, total):
    raw = np.asarray(probabilities) * total
    result = np.floor(raw).astype(int)
    for i in sorted(range(len(raw)), key=lambda i: (-(raw[i] - result[i]), i))[:total - result.sum()]:
        result[i] += 1
    return result


def transport(capacities, per_donor, target):
    capacities = np.asarray(capacities, dtype=int)
    nd, nl = capacities.shape
    if target.sum() != nd * per_donor:
        raise ValueError('Inconsistent quota totals')
    # Bipartite transport has integral vertices for integer margins/capacities.
    rows = sparse.kron(sparse.eye(nd), np.ones((1, nl)), format='csr')
    columns = sparse.kron(np.ones((1, nd)), sparse.eye(nl), format='csr')
    cost = np.array([int(rank('quota-v1', i)[:8], 16) % 1000000 for i in range(nd * nl)])
    result = linprog(cost, A_eq=sparse.vstack([rows, columns]),
                     b_eq=np.r_[np.full(nd, per_donor), target],
                     bounds=list(zip(np.zeros(nd * nl), capacities.ravel())), method='highs')
    if not result.success:
        raise ValueError('NOT_ESTIMABLE exact class-matched transport: ' + result.message)
    quotas = np.rint(result.x).astype(int).reshape(nd, nl)
    if (not np.allclose(result.x, quotas.ravel(), atol=1e-6, rtol=0)
            or not (quotas.sum(1) == per_donor).all()
            or not (quotas.sum(0) == target).all() or (quotas > capacities).any() or (quotas < 0).any()):
        raise ValueError('Transport output violates exact integer quotas')
    return quotas


def native_ids(frame, donors, per_donor, salt):
    if not frame.index.is_unique or len(set(donors)) != len(donors):
        raise ValueError('Duplicate source IDs or donors')
    groups = frame.groupby('donor_id', observed=True).groups
    result = []
    for donor in donors:
        ids = list(map(str, groups.get(donor, [])))
        if len(ids) < per_donor:
            raise ValueError('Insufficient cells for frozen donor ' + donor)
        result.extend(sorted(ids, key=lambda x: (rank(salt, x), x))[:per_donor])
    return result


def load_frames():
    result = {}
    for key in KEYS:
        source = PARENT / 'metadata' / key
        receipt = json.loads((source / 'COMPLETE.json').read_text())
        assert sha(source / 'obs.pkl') == receipt['output_sha256']['obs.pkl']
        assert sha(source / 'COMPLETE.json') == sha(ROOT / 'source_snapshot' / key / 'COMPLETE.json')
        if key == 'hiha':
            path = PARENT / 'selected_inputs/hiha_age_sex24_v1/full_manifest.csv'
            expected = json.loads((ROOT / 'source_snapshot/query_COMPLETE.json').read_text())
            assert sha(path) == expected['output_sha256']['full_manifest.csv']
            obs = pd.read_csv(path, dtype=str).set_index('cell_id')
        else:
            obs = pd.read_pickle(source / 'obs.pkl')
        assert obs.index.is_unique and not obs.index.isna().any()
        keep = ['donor_id', 'cell_type', 'cell_type_ontology_term_id'] + ANNOTATIONS[key]
        keep += [c for c in ['batch_id', 'pool_id', 'library_id', 'pool_number'] if c in obs]
        obs = obs[keep].copy()
        obs.index = obs.index.astype(str)
        for col in obs:
            obs[col] = obs[col].astype('string')
        reasons = {d: donor_reason(key, d) for d in obs.donor_id.unique()}
        obs['donor_reason'] = obs.donor_id.map(reasons).fillna('MISSING_DONOR')
        native = {'hiha': 'AIFI_L3', 'aida_v2': 'Annotation_Level4', 'onek1k': 'predicted.celltype.l2'}[key]
        mapping = {v: label_reason(key, {native: v}) for v in obs[native].unique()}
        obs['label_reason'] = obs[native].map(mapping).fillna('MISSING_NATIVE_LABEL')
        if key == 'aida_v2':
            obs.loc[obs.library_id.isin(BAD_LIBRARIES), 'label_reason'] = 'AUTHOR_DOUBLET_LIBRARY'
        result[key] = obs
    return result


def eligible(frame, resolution, labels):
    return frame[(frame.donor_reason == '') & (frame.label_reason == '') & frame[resolution].isin(labels)]


def support_filter(frames, column, candidates):
    accepted, ledger = [], []
    for label in sorted(candidates):
        row = {'label': label}
        passed = True
        for key, frame in frames.items():
            sub = eligible(frame, column, [label])
            n, d = len(sub), sub.donor_id.nunique()
            row[key + '_cells'], row[key + '_donors'] = n, d
            if key == 'hiha':
                b = sub.batch_id.nunique()
                row['hiha_batches'] = b
                passed &= n >= 30 and d >= 6 and b >= 2
            else:
                passed &= n >= 100 and d >= 6
        row['passes_support'] = bool(passed)
        ledger.append(row)
        if passed:
            accepted.append(label)
    return accepted, ledger


def freeze():
    if not str(ROOT).startswith('/path/to/home/'):
        raise RuntimeError('Server-only metadata selection')
    dest = ROOT / 'frozen'
    dest.mkdir(exist_ok=False)
    rules = json.loads((ROOT / 'DESIGN_RULES.json').read_text())
    names, ancestors, parents = ontology(ROOT / 'cl-basic-v2026-06-08.json')
    frames = load_frames()
    for key, frame in frames.items():
        frame['exact'] = frame.cell_type_ontology_term_id
        frame['coarse'] = frame.exact.map(lambda x: coarse_label(x, ancestors, rules['coarse_roots']))
        frame.groupby(['donor_id', 'donor_reason'], observed=True, dropna=False).size().reset_index(
            name='cells').to_csv(dest / (key + '_donor_eligibility.csv'), index=False)
    common = set.intersection(*(set(eligible(f, 'exact', set(f.exact)).exact) for f in frames.values()))
    common &= set(names)
    redundant = {x for x in common if any(x != y and x in ancestors[y] for y in common)}
    exact, support_exact = support_filter(frames, 'exact', common - redundant)
    coarse, support_coarse = support_filter(frames, 'coarse', rules['coarse_roots'])
    scopes = {'exact': exact, 'coarse': coarse}
    assert len(exact) >= 2 and len(coarse) >= 2
    pd.DataFrame(support_exact).to_csv(dest / 'exact_support.csv', index=False)
    pd.DataFrame(support_coarse).to_csv(dest / 'coarse_support.csv', index=False)
    donors, composition = {}, {}
    for key in rules['references']:
        counts = eligible(frames[key], 'exact', exact).groupby('donor_id', observed=True).size()
        candidates = counts[counts >= 500].index.astype(str).tolist()
        donors[key] = sorted(candidates, key=lambda d: (rank(rules['donor_salt'] + ':' + key, d), d))[:24]
        if len(donors[key]) != 24:
            raise ValueError('Fewer than 24 eligible source donor IDs: ' + key)
    for resolution, labels in scopes.items():
        proportions = []
        for key in rules['references']:
            frame = eligible(frames[key], resolution, labels)
            table = pd.crosstab(frame.donor_id, frame[resolution]).reindex(
                index=donors[key], columns=labels, fill_value=0)
            if (table.sum(axis=1) < 500).any():
                raise ValueError('Frozen donors have insufficient coarse cells')
            proportions.append(table.div(table.sum(axis=1), axis=0).mean(axis=0).to_numpy())
        p = np.minimum(*proportions)
        if (p <= 0).any():
            raise ValueError('Zero selected-donor support for frozen label')
        p /= p.sum()
        composition[resolution] = {'labels': labels, 'probabilities': p.tolist(),
            'incremental_targets': [allocate(p, n).tolist() for n in [3000, 3000, 6000]]}
        query = frames['hiha'].copy()
        query['evaluation_label'] = query[resolution]
        query['eligible'] = query.index.isin(eligible(query, resolution, labels).index)
        query['exclusion_reason'] = np.where(query.eligible, '', np.where(query.label_reason != '',
            query.label_reason, np.where(query[resolution] == 'UNKNOWN', 'UNKNOWN_COARSE_MAPPING', 'OUTSIDE_FIXED_SCOPE')))
        query.to_csv(dest / (resolution + '_query_24000.csv.gz'), index_label='cell_id')
    for key in KEYS:
        cross = pd.read_csv(ROOT / 'source_snapshot' / key / 'compact_crosswalk.csv').fillna('')
        cross['source_key'] = key
        cross['annotation_exclusion'] = [label_reason(key, r) for r in cross.to_dict('records')]
        cross['ontology_name'] = cross.cell_type_ontology_term_id.map(names).fillna('UNKNOWN')
        cross['exact_label'] = [t if t in exact and not r else 'EXCLUDED'
            for t, r in zip(cross.cell_type_ontology_term_id, cross.annotation_exclusion)]
        cross['exact_reason'] = [r or ('INCLUDED' if t in exact else 'BROAD_PARENT_OVERLAP' if t in redundant
            else 'NOT_THREE_SOURCE_EXACT_OVERLAP' if t not in common else 'INSUFFICIENT_SUPPORT')
            for t, r in zip(cross.cell_type_ontology_term_id, cross.annotation_exclusion)]
        cross['coarse_root'] = cross.cell_type_ontology_term_id.map(lambda t: coarse_label(t, ancestors, rules['coarse_roots']))
        cross['coarse_label'] = [t if t in coarse and not r else 'EXCLUDED'
            for t, r in zip(cross.coarse_root, cross.annotation_exclusion)]
        cross['coarse_reason'] = [r or ('INCLUDED' if t in coarse else 'UNKNOWN_MAPPING' if t == 'UNKNOWN'
            else 'INSUFFICIENT_SUPPORT') for t, r in zip(cross.coarse_root, cross.annotation_exclusion)]
        cross['is_a_path'] = [json.dumps(ancestry_path(t, root, parents)) for t, root in
            zip(cross.cell_type_ontology_term_id, cross.coarse_root)]
        cross.to_csv(dest / (key + '_crosswalk.csv'), index=False)
    variables = {key: pd.read_csv(ROOT / 'source_snapshot' / key / 'var.csv.gz', index_col=0) for key in KEYS}
    shared = sorted(set.intersection(*(set(v.index.astype(str)) for v in variables.values())))
    gene_rows = []
    for gene in shared:
        rows = [variables[k].loc[gene] for k in KEYS]
        symbols = [str(r.get('feature_name', 'UNKNOWN')) for r in rows]
        biotypes = [str(r.get('feature_biotype', 'UNKNOWN')) for r in rows]
        reason = '' if re.fullmatch(r'ENSG\d+', gene) and len(set(symbols)) == 1 and 'UNKNOWN' not in symbols and set(biotypes) == {'gene'} else 'FEATURE_ID_SYMBOL_OR_BIOTYPE_DISAGREEMENT'
        gene_rows.append({'gene_id': gene, 'symbol': symbols[0], 'included': not reason,
                          'reason': reason, 'source_symbols': json.dumps(symbols), 'source_biotypes': json.dumps(biotypes)})
    pd.DataFrame(gene_rows).to_csv(dest / 'shared_features.csv', index=False)
    assert sum(r['included'] for r in gene_rows) >= 2000
    source_evidence = ROOT / 'eligibility_evidence_v2_snapshot.json'
    evidence = json.loads(source_evidence.read_text())
    write(dest / 'source_evidence_bindings.json', {'source_file': str(source_evidence), 'sha256': sha(source_evidence),
          'claims': evidence['claims'], 'limitations': ['Current OneK CZI labels are predicted.celltype.l2 with 29 ontology categories; original annotation code does not bind this current annotation pipeline.',
          'No independent current OneK label truth or genotype-based cross-source donor disjointness established.']})
    protocol = {'rules_sha256': sha(ROOT / 'DESIGN_RULES.json'), 'ontology_sha256': sha(ROOT / 'cl-basic-v2026-06-08.json'),
                'script_sha256': sha(Path(__file__)), 'snapshot_sha256': sha(ROOT / 'source_snapshot/COMPLETE.json'),
                'labels': scopes, 'donors': donors, 'composition': composition,
                'source_assets': {k: json.loads((ROOT / 'source_snapshot' / k / 'asset_receipt.json').read_text()) for k in KEYS},
                'model_outcomes_used': False, 'performance_authorized': False,
                'outputs': {p.name: sha(p) for p in dest.iterdir() if p.is_file()}}
    write(dest / 'FROZEN_PROTOCOL.json', protocol)
    print(json.dumps({'protocol_sha256': sha(dest / 'FROZEN_PROTOCOL.json'), 'labels': scopes, 'donors': donors,
                      'shared_genes': sum(r['included'] for r in gene_rows)}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['freeze'])
    parser.parse_args()
    freeze()
