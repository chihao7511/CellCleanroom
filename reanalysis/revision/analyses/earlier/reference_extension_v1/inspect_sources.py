"""Read completed parent metadata and export only small evidence into our folder."""
import hashlib
import json
import shutil
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent / 'external_execution_v1'
ANNOTATIONS = {'hiha': ['AIFI_L1', 'AIFI_L2', 'AIFI_L3'],
               'aida_v2': ['Annotation_Level1', 'Annotation_Level2', 'Annotation_Level3',
                           'Annotation_Level4', 'author_cell_type'],
               'onek1k': ['predicted.celltype.l2']}


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')


def main():
    if not str(ROOT).startswith('/path/to/home/'):
        raise RuntimeError('Actual metadata processing is server-only')
    out = ROOT / 'source_snapshot'
    out.mkdir(exist_ok=False)
    summary = {}
    for key in ANNOTATIONS:
        src = PARENT / 'metadata' / key
        complete = json.loads((src / 'COMPLETE.json').read_text())
        asset = json.loads((PARENT / 'assets' / (key + '.receipt.json')).read_text())
        assert complete['source_sha256'] == asset['sha256']
        for name in ['obs.pkl', 'var.csv.gz', 'METADATA_AUDIT.json']:
            assert sha(src / name) == complete['output_sha256'][name], name
        folder = out / key
        folder.mkdir()
        for name in ['COMPLETE.json', 'METADATA_AUDIT.json', 'var.csv.gz']:
            shutil.copyfile(src / name, folder / name)
        shutil.copyfile(PARENT / 'assets' / (key + '.receipt.json'), folder / 'asset_receipt.json')
        obs = pd.read_pickle(src / 'obs.pkl')
        assert obs.index.is_unique and not obs.index.isna().any()
        cols = [c for c in ANNOTATIONS[key] if c in obs]
        cols += ['cell_type', 'cell_type_ontology_term_id']
        obs.groupby(cols, observed=True, dropna=False).size().reset_index(name='cells').to_csv(
            folder / 'compact_crosswalk.csv', index=False)
        pd.crosstab(obs.donor_id, obs.cell_type_ontology_term_id).to_csv(folder / 'donor_by_ontology.csv')
        summary[key] = {'cells': len(obs), 'columns': list(obs.columns),
                        'source_sha256': asset['sha256'], 'donors': int(obs.donor_id.nunique()),
                        'missing_donor': int(obs.donor_id.isna().sum())}
    query = PARENT / 'selected_inputs/hiha_age_sex24_v1'
    qc = json.loads((query / 'COMPLETE.json').read_text())
    for name in ['full_manifest.csv', 'full_counts.h5ad', 'full_input_receipt.json']:
        assert sha(query / name) == qc['output_sha256'][name]
    for name in ['COMPLETE.json', 'full_input_receipt.json']:
        shutil.copyfile(query / name, out / ('query_' + name))
    q = pd.read_csv(query / 'full_manifest.csv', dtype=str)
    cols = ['cell_id', 'donor_id', 'cell_type', 'cell_type_ontology_term_id']
    cols += [c for c in ['AIFI_L1', 'AIFI_L2', 'AIFI_L3', 'batch_id', 'pool_id'] if c in q]
    q[cols].to_csv(out / 'fixed_query_metadata.csv.gz', index=False)
    summary['query'] = {'cells': len(q), 'donors': q.donor_id.nunique(), 'columns': list(q.columns)}
    write(out / 'SNAPSHOT.json', summary)
    write(out / 'COMPLETE.json', {'outputs': {str(p.relative_to(out)): sha(p)
          for p in out.rglob('*') if p.is_file()}})
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
