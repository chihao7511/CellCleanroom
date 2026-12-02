"""Frozen metadata and explicit phase admission. No count decoding on import."""
from collections import Counter
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import stat

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
ARMS=('Indonesia','aida_v2','onek1k')
LABELS=['CL:0000084','CL:0000236','CL:0000451','CL:0000576','CL:0000623']
CODE=('core.py','baseline.py','fit.py','replay.py','runner.py','runtime_binding.py','qualification_fixture.py','FIXTURE.json','POLICY_REF.json','qualify.py','device_guard.py','host_launch.py','QUALIFICATION_REUSE.json')
OUTPUTS={'fit':'fit01','replay':'replay01'}
# Legacy key names the physical task ceiling; compute-library threads are policy-bound to one.
LIMITS={'cpu':1,'compute_threads_max':4,'address_space_bytes':17179869184,'wall_seconds':7200,
        'min_available_memory_bytes':17179869184,'min_free_disk_bytes':8589934592}


def need(ok,message):
    if not ok:raise ValueError(message)


def plain(path):
    p=Path(path).absolute();need('..' not in p.parts,'Parent traversal')
    for q in (p,*p.parents):need(not q.is_symlink(),'Linked path: '+str(q))
    s=p.stat();need(stat.S_ISREG(s.st_mode) and s.st_nlink==1,'Single-link regular file required')
    return p


def sha(path):
    h=hashlib.sha256()
    with plain(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def write(path,value):
    path=Path(path)
    for p in (path.parent,*path.parent.parents):need(p.is_dir() and not p.is_symlink(),'Unsafe output parent')
    with path.open('x') as f:
        json.dump(value,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    fd=os.open(path.parent,os.O_RDONLY)
    try:os.fsync(fd)
    finally:os.close(fd)


def read(path):
    def unique(items):
        out={}
        for key,value in items:need(key not in out,'Duplicate JSON key');out[key]=value
        return out
    return json.loads(plain(path).read_text(),object_pairs_hook=unique)


def ref_path(ref):
    need(isinstance(ref,dict) and set(ref)=={'path','sha256'},'Exact path/hash reference')
    p=Path(ref['path']);p=p if p.is_absolute() else ROOT/p
    need(p.is_relative_to(ROOT),'Reference outside project')
    return p


def read_ref(ref):
    p=ref_path(ref);need(sha(p)==ref['sha256'],'Reference hash: '+str(p));return read(p)


def table(path):
    p=plain(path)
    with (gzip.open(p,'rt') if p.suffix=='.gz' else p.open()) as f:return list(csv.DictReader(f,delimiter='\t'))


def strict_bool(value):
    if type(value) is bool:return value
    need(type(value) is str and value in ('True','False'),'Invalid frozen boolean')
    return value=='True'


def metadata():
    b=read(HERE/'BINDINGS.json')
    for name,h in b['metadata_pins'].items():need(sha(ROOT/name)==h,'Frozen metadata changed: '+name)
    admission=read_ref(b['metadata_admission'])
    need(admission['metadata_admitted'] is True and admission['blocking_findings']==[] and admission['query_denominator']==23776 and admission['shared_genes']==31742,'Metadata amendment admission')
    query=table(ROOT/b['query']);all_query=table(ROOT/b['query_all'])
    need(len(all_query)==24000 and len(query)==23776,'New query denominator only')
    need(len({x['cell_id'] for x in all_query})==24000,'Unique query IDs')
    need([int(x['query_source_row']) for x in all_query]==list(range(24000)),'Frozen query source order')
    need([x for x in all_query if strict_bool(x['eligible'])]==query,'Exact eligible query mask')
    need(all(strict_bool(x['eligible'])==(strict_bool(x['old_eligible']) and x['evaluation_label'] in LABELS) for x in all_query),'No new exclusion/old denominator')
    batches={}
    for row in query:
        need(row['evaluation_label'] in LABELS,'Query labels')
        batches.setdefault(row['donor_id'],set()).add(row['batch_id'])
    need(len(batches)==24 and all(len(x)==1 for x in batches.values()),'Query donor/batch nesting')
    features=table(ROOT/b['shared_features']);genes=[r['gene_id'] for r in features]
    need(len(genes)==31742 and genes==sorted(set(genes)),'Shared gene axis')
    prepared={}
    for key in (*ARMS,'hiha'):
        axis=table(ROOT/b['axes'][key]);full=[x['gene_id'] for x in axis]
        need(len(full)==len(set(full)) and [int(x['source_feature_index']) for x in axis]==list(range(len(full))),'Native feature axis')
        indices=[int(x[key+'_feature_index']) for x in features]
        need(len(set(indices))==31742 and all(0<=i<len(full) and full[i]==g for i,g in zip(indices,genes)),'Exact shared axis view')
        rows=query if key=='hiha' else table(ROOT/b['panels'][key])
        if key!='hiha':
            need(len(rows)==12000 and len({x['cell_id'] for x in rows})==12000 and {x['source_key'] for x in rows}=={key},'Frozen reference panel')
            need(set(Counter(x['donor_id'] for x in rows).values())=={500} and len({x['donor_id'] for x in rows})==24,'Frozen24x500')
            need({x['evaluation_label'] for x in rows}==set(LABELS),'Aggregate five labels; no individual-500 redraw')
        prepared[key]=(rows,full,indices)
    return b,prepared,all_query,genes


def code_pins():return {n:sha(HERE/n) for n in CODE}


def validate_go(go,phase,pins,binding):
    need(phase in OUTPUTS and go.get('status')=='GO_FROZEN_COARSE5_THREE_ARM_TRANSFER' and go.get('phase')==phase,'Separate phase GO required')
    need(go.get('parent_authorized') is True and go.get('fits_authorized') is (phase=='fit'),'Phase fit authority')
    need(go.get('numeric_decode_authorized') is (phase=='fit'),'Replay cannot decode counts')
    for flag in ('HTTP_authorized','selection_changes_authorized','automatic_retry_authorized','scientific_closure_authorized'):
        need(go.get(flag) is False,'Forbidden authority: '+flag)
    need(go['code_sha256']==pins and go['bindings_sha256']==binding and go['limits']==LIMITS,'Code/binding/resources')
    need(all(type(go['limits'][k]) is int for k in LIMITS),'Typed limits')
    need(go['scope']=='frozen_coarse5_native12000_three_arms_two_Indonesia_contrasts','Fixed three-arm scope')
    need(go['output']==str(HERE/OUTPUTS[phase]),'Fixed output owner')
    need(go['resource_admission']['concurrent_acquisition_setup_fit_counts'] is False,'Exclusive resource admission')


def counterpart_gate(go,b):
    root=ROOT/'indonesia_reference_counterpart_inputs_v1'
    expected=b['counterpart_ready']
    material=read_ref(go['counterpart_materialize']);verified=read_ref(go['counterpart_verify'])
    for key,phase,item,status in [('counterpart_materialize','materialize',material,'MATERIALIZED_PENDING_INDEPENDENT_ROWBYTE_VERIFY'),('counterpart_verify','verify',verified,'PASS_FROZEN_COUNTERPART_ORIGIN_ROWBYTES_PENDING_EXTERNAL_REVIEW')]:
        owner=root/(phase+'01')
        need(ref_path(go[key])==owner/'COMPLETE.json','Exact counterpart phase completion')
        need(item['status']==status and item['code_sha256']==expected['code_sha256'] and item['bindings_sha256']==expected['bindings_sha256'],'Actual counterpart bindings')
        terminal=read_ref(go[key+'_exit'])
        need(ref_path(go[key+'_exit'])==root/'launch'/phase/'EXIT.json' and type(terminal['exit_code']) is int and terminal['exit_code']==0 and terminal['launcher_error'] is None and terminal['go_sha256']==item['go']['sha256'],'Actual counterpart EXIT0')
        run=read(owner/'RUN_COMPLETE.json')
        need(run['complete']==go[key] and not (owner/'FAILED.json').exists(),'Actual counterpart completed owner')
    need(verified['materialize_complete']==go['counterpart_materialize'] and verified['materialize_exit']==go['counterpart_materialize_exit'],'Same materialization replayed')
    need(go['counterpart_actual_review']==b['counterpart_actual_review'],'Frozen actual counterpart review ref')
    review=read_ref(go['counterpart_actual_review'])
    need(review['status']=='PASS_INDEPENDENT_FROZEN_COUNTERPART_INPUTS_ACTUAL_REVIEW' and review['independent_of_implementer'] is True and review['blocking_findings']==[] and review['actual_inputs_admitted'] is True,'Independent actual counterpart admission')
    need(review['code_sha256']==expected['code_sha256'] and review['bindings_sha256']==expected['bindings_sha256'] and review['materialize_complete']==go['counterpart_materialize'] and review['verify_complete']==go['counterpart_verify'],'Independent counterpart exact outputs')
    artifacts={key:{'path':str(root/'materialize01'/(key+'.npz')),'sha256':material['artifacts'][key+'.npz']} for key in ARMS[1:]}
    need(review['materialize_exit']==go['counterpart_materialize_exit'] and review['verify_exit']==go['counterpart_verify_exit'],'Reviewed actual process exits')
    need(all(review['artifacts'][key+'.npz']==value for key,value in artifacts.items()),'Reviewed actual artifact hashes')
    return artifacts


def authorize(ref,phase):
    go=read_ref(ref);pins=code_pins();validate_go(go,phase,pins,sha(HERE/'BINDINGS.json'))
    b,prepared,query_all,genes=metadata()
    review=read_ref(go['implementation_review'])
    need(review['status']=='PASS_INDEPENDENT_THREE_ARM_TRANSFER_ADAPTER_CODE_REVIEW' and review['independent_of_implementer'] is True and review['blocking_findings']==[] and review['code_sha256']==pins and review['bindings_sha256']==go['bindings_sha256'],'Independent current adapter review')
    need(review.get('runtime_qualification_passed') is True,'Unresolved baseline SVD runtime qualification; static code review alone cannot admit a phase')
    import runtime_binding
    runtime_binding.admit(__import__(__name__),go,review)
    # Prospective parent disposition must bind real annotation evidence; setup PASS alone is insufficient.
    annotation=read_ref(go['annotation_gate_adjudication'])
    need(annotation['status']=='PARENT_ADMIT_FROZEN_COARSE5_ANNOTATION_GATE' and annotation['parent_authorized'] is True and annotation['design_sha256']==b['metadata_pins']['indonesia_reference_design_v1/DESIGN.json'] and annotation['labels_or_selection_changed'] is False,'Unresolved frozen annotation gate')
    need(isinstance(annotation['evidence'],list) and len(annotation['evidence'])>0,'Annotation evidence required')
    for evidence in annotation['evidence']:read_ref(evidence)
    qa=read_ref(b['Indonesia_actual_review'])
    need(qa['status']=='PASS_INDEPENDENT_FROZEN12000_SELECTED_COUNTS_ACTUAL_REVIEW' and qa['blocking_findings']==[] and qa['actual_numeric_QA'] is True and qa['numeric_flags'] is False,'Indonesia actual12k gate')
    inputs=counterpart_gate(go,b)
    inputs['Indonesia']={'path':str(ROOT/qa['archive']['path']),'sha256':qa['archive']['sha256']}
    inputs['hiha']=b['query_counts']
    if phase=='replay':
        complete=read_ref(go['fit_complete']);terminal=read_ref(go['fit_exit'])
        need(ref_path(go['fit_complete'])==HERE/'fit01/COMPLETE.json' and ref_path(go['fit_exit'])==HERE/'launch/fit/EXIT.json','Exact fitted result owner')
        need(complete['status']=='EXECUTED_THREE_ARM_NOT_INDEPENDENTLY_REPLAYED' and complete['code_sha256']==pins and complete['bindings_sha256']==go['bindings_sha256'],'Fit completion binding')
        need(type(terminal['exit_code']) is int and terminal['exit_code']==0 and terminal['launcher_error'] is None and terminal['go_sha256']==complete['go']['sha256'],'Actual fitted process EXIT0')
        need(read(HERE/'fit01/RUN_COMPLETE.json')['complete']==go['fit_complete'] and not (HERE/'fit01/FAILED.json').exists(),'Fit terminal owner')
    return go,b,prepared,query_all,genes,inputs
