"""Three frozen inputs, unchanged baseline mathematics; no selection or repair."""
from contextlib import ExitStack
import fcntl
import os
from pathlib import Path
import core as c


def check_csr(x):
    import numpy as np
    from scipy import sparse
    c.need(sparse.isspmatrix_csr(x) and x.has_canonical_format and x.has_sorted_indices,'CSR only; no duplicate summation/sorting repair')
    c.need(np.isfinite(x.data).all() and (x.data>0).all() and (x.data==np.floor(x.data)).all(),'Raw finite positive integer entries')


def load_npz(path,rows,genes,shared,counterpart):
    import numpy as np
    from scipy import sparse
    with np.load(path,allow_pickle=False) as z:
        expected={'data','indices','indptr','shape','original_cell_ids','source_rows','gene_ids'}
        if counterpart:expected|={'cache_rows','shared_feature_indices'}
        c.need(len(z.files)==len(expected) and set(z.files)==expected,'Exact custom NPZ members, not scipy.load_npz')
        c.need(z['shape'].dtype.str=='<i8' and z['shape'].tolist()==[len(rows),len(genes)],'Full shape')
        c.need(z['original_cell_ids'].tolist()==[r['cell_id'] for r in rows] and z['source_rows'].dtype.str=='<i8' and z['source_rows'].tolist()==[int(r['source_row']) for r in rows],'Frozen source IDs/order/rows')
        c.need(z['gene_ids'].tolist()==genes,'Native gene axis')
        if counterpart:c.need(z['shared_feature_indices'].dtype.str=='<i8' and z['shared_feature_indices'].tolist()==shared and z['cache_rows'].shape==(len(rows),),'Counterpart shared view')
        d,j,p=z['data'],z['indices'],z['indptr']
        c.need(d.ndim==j.ndim==p.ndim==1 and d.dtype.kind in 'fiu' and j.dtype.str==p.dtype.str=='<i8','Numeric CSR dtypes')
        c.need(len(d)==len(j) and len(p)==len(rows)+1 and p[0]==0 and p[-1]==len(d) and (p>=0).all() and (p<=len(d)).all() and (np.diff(p)>0).all(),'CSR pointers/nonempty rows')
        c.need((j>=0).all() and (j<len(genes)).all(),'CSR column bounds')
        x=sparse.csr_matrix((d,j,p),shape=(len(rows),len(genes)))
        check_csr(x)
        return x[:,shared].tocsr()


def run(ref):
    import numpy as np
    import pandas as pd
    import scipy
    import sklearn
    import baseline as base
    go,b,prepared,all_query,genes,inputs=c.authorize(ref,'fit');out=c.HERE/'fit01'
    frames={};summaries={}
    with ExitStack() as stack:
        locked=[]
        for key in (*c.ARMS,'hiha'):
            source=inputs[key];p=c.ref_path(source);handle=stack.enter_context(c.plain(p).open('rb'))
            fcntl.flock(handle,fcntl.LOCK_SH|fcntl.LOCK_NB)
            c.need(c.sha(p)==source['sha256'],'Admitted numeric input hash: '+key)
            locked.append((p,source['sha256'],os.fstat(handle.fileno())))
        query_rows,query_genes,shared=prepared['hiha']
        q=load_query(c.ref_path(inputs['hiha']),all_query,query_genes)
        query_x=base.normalize(q[[int(r['query_source_row']) for r in query_rows]][:,shared])
        del q
        query=pd.DataFrame(query_rows)
        for key in c.ARMS:
            rows,full,shared=prepared[key];manifest=pd.DataFrame(rows)
            x=base.normalize(load_npz(c.ref_path(inputs[key]),rows,full,shared,key!='Indonesia'))
            predictions,selected,variance_ratio=base.fit_predict(x,query_x,genes,manifest)
            frame=query[['cell_id','donor_id','batch_id']].copy()
            frame['y_true']=query.evaluation_label.to_numpy();frame['y_pred']=predictions
            frames[key]=frame.reset_index(drop=True)
            target=out/(key+'_predictions.csv.gz')
            with target.open('xb') as raw:
                frame.to_csv(raw,index=False,compression={'method':'gzip','mtime':0});raw.flush();os.fsync(raw.fileno())
            summary=base.metrics(frame,c.LABELS)
            counts=manifest.evaluation_label.value_counts();majority=sorted(counts.index,key=lambda x:(-counts[x],x))[0]
            majority_frame=frame.copy();majority_frame['y_pred']=majority
            summary.update(training_majority_label=majority,majority_baseline=base.metrics(majority_frame,c.LABELS),training_genes=selected,pca_explained_variance_ratio=variance_ratio.tolist())
            summaries[key]=summary
        contrasts={}
        for key in c.ARMS[1:]:
            value=base.paired_contrast(frames['Indonesia'],frames[key])
            value['definition']='Indonesia minus '+key+' donor-equal accuracy'
            contrasts['Indonesia_minus_'+key]=value
        result=dict(query_pool=24000,eligible_query_cells=23776,shared_genes=31742,labels=c.LABELS,arms=summaries,contrasts=contrasts,
                    scope='Descriptive native-panel reference-source sensitivity; not composition matched',scientific_closure=False,
                    original_matched_size_obligations_open=True,old_negative_results_unchanged=True)
        c.write(out/'summary.json',result)
        for p,h,before in locked:
            after=c.plain(p).stat()
            c.need((before.st_dev,before.st_ino,before.st_size)==(after.st_dev,after.st_ino,after.st_size) and c.sha(p)==h,'Input changed during fit')
        c.need(c.authorize(ref,'fit')==(go,b,prepared,all_query,genes,inputs),'Admission drift during fit')
    outputs={name:c.sha(out/name) for name in ['summary.json',*(k+'_predictions.csv.gz' for k in c.ARMS)]}
    return dict(status='EXECUTED_THREE_ARM_NOT_INDEPENDENTLY_REPLAYED',go=ref,code_sha256=c.code_pins(),bindings_sha256=c.sha(c.HERE/'BINDINGS.json'),
                inputs=inputs,outputs=outputs,versions=dict(numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__),
                fitted_models=3,scientific_closure=False,HTTP=0,selection_reruns=0)


def load_query(path,rows,genes):
    import importlib.util
    import h5py
    from scipy import sparse
    source=c.ROOT/'indonesia_reference_counterpart_inputs_v1/core.py'
    expected=c.read(c.HERE/'BINDINGS.json')['counterpart_ready']['code_sha256']['core.py']
    c.need(c.sha(source)==expected,'Pinned existing HDF5 structural reader')
    spec=importlib.util.spec_from_file_location('_transfer_counterpart_structure',source)
    reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(reader)
    with h5py.File(path,'r') as f:
        c.need(reader.axis(f,'obs')[:].tolist()==[r['cell_id'] for r in rows] and reader.axis(f,'var')[:].tolist()==genes,'Actual query IDs/order/full axis')
        d,j,p=reader.csr_header(f,'X',len(rows),len(genes))
        x=sparse.csr_matrix((d[:],j[:],p[:]),shape=(len(rows),len(genes)))
    c.need(x.has_canonical_format and x.has_sorted_indices,'Query CSR integrity; no repair')
    return x
