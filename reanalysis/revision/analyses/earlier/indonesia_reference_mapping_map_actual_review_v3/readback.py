"""Independent retained-score arithmetic and opaque integrity audit. No R/counts."""
import csv
import fcntl
import gzip
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import resource
import signal
import struct
import sys
import traceback
from collections import Counter, defaultdict
from datetime import datetime, timezone

ROOT=Path('/path/to/cellcleanroom_work/work/as_revision_20261102').resolve()
OUT=ROOT/'indonesia_reference_mapping_map_actual_review_v3'
D=ROOT/'indonesia_reference_mapping_continuation_v3'
S=D/'map01'
OLD=ROOT/'indonesia_reference_mapping_v1'
GO_SHA='ff94bc36c00f04b474c734578eb1590ddf1409d957832d01fd29efc395dfcb1a'
CAP_SHA='ff6cca3000e21eb27b6773978d1d16e3d1b81cde2128e06de39cc3f59603c8fb'
TOL=1e-12
p=ROOT/'indonesia_reference_mapping_sct_actual_review_v1/readback.py'
assert hashlib.sha256(p.read_bytes()).hexdigest()=='ae7c39246f5e854d2e61aec4c76195adc784c682dbc04827c15493fc129b9919'
spec=importlib.util.spec_from_file_location('common_readonly',p)
u=importlib.util.module_from_spec(spec);spec.loader.exec_module(u)
u.OUT=OUT;u.D=D;u.S=S
need,check,read,bound,sha,save=u.need,u.check,u.read,u.bound,u.sha,u.save


def score_audit():
    transport=OLD/'import01/transport'
    for name,h in {
        'cells.tsv':'740b0e7b3d5ac9119f0f8456dad23ca51212c784866820267b057807376e3769',
        'native_metadata.json':'6f303aefd78fee8d5b901e347c7de91b32d9aecf57aebf430cd87c0befdce520',
    }.items():check(transport/name,h)
    cells=u.table(transport/'cells.tsv');native=read(transport/'native_metadata.json')
    selected=ROOT/'indonesia_reference_preparation_execution_v1/Indonesia_native12000.tsv.gz'
    check(selected,'9fc7c259ac02011407d39db673129ee1a37eaebd8b71ffec68e2c025cfa7995a')
    with gzip.open(selected,'rt') as f:frozen=list(csv.DictReader(f,delimiter='\t'))
    need(cells==frozen,'Frozen selected rows exact')
    pred=u.table(S/'RAW_PREDICTIONS.tsv');catalog=read(S/'SCORE_CATALOG.json')
    need(len(cells)==len(native)==len(pred)==12000,'Full 12000 rows')
    ids=[r['cell_id'] for r in cells]
    need(len(set(ids))==12000 and [x['cell_id'] for x in pred]==ids,'Unique original ID/order')
    schema=ROOT/'indonesia_pbmc_reference_schema_execution_v5/SCHEMA.json'
    check(schema,'3c18dcf65351b899a211dbef4fabd2f7688eb6795459da9e28563aed2847a0b0')
    schema=read(schema);observations={}
    numerics=read(S/'SCORE_NUMERICS.json')
    need(numerics['tolerance']==TOL and numerics['clipping'] is False and numerics['renormalization'] is False,'Unchanged tolerance')
    for level,nclass in [('celltype.l1',8),('celltype.l2',31)]:
        c=catalog[level];labels=c['original_label_for_each_score_row']
        need(c['cells']==ids and c['shape']==[nclass,12000] and len(set(labels))==len(labels)==nclass,'Score axes')
        need(c['storage']=='column-major little-endian float64' and c['file']=='scores_'+level+'.f64le','Exact binary format')
        levels={r['label'] for r in schema['labels'][level]['levels_and_counts'] if r['n']}
        need(set(labels)==set(c['source_levels'])==levels,'Original reference label levels')
        need(c['rows']==[x.replace('_','-').replace('|','-') for x in labels],'Lossless internal names')
        path=S/c['file'];need(path.stat().st_size==8*nclass*12000,'Binary length')
        stats=dict(below_zero=0,above_one=0,minimum=math.inf,maximum=-math.inf,tied_cells=0,
                   maximum_selected_score_error=0.0,column_sum_min=math.inf,column_sum_max=-math.inf)
        selected_stats=dict(below_zero=0,above_one=0,minimum=math.inf,maximum=-math.inf)
        with path.open('rb') as f:
            for i in range(12000):
                values=struct.unpack('<'+'d'*nclass,f.read(8*nclass))
                need(all(math.isfinite(v) and -TOL<=v<=1+TOL for v in values),'Finite score interval')
                maximum=max(values);chosen=values.index(maximum)
                need(pred[i]['predicted.'+level]==labels[chosen],'Independent first-argmax label')
                value=float(pred[i]['predicted.'+level+'.score'])
                need(math.isfinite(value) and abs(value-maximum)<=TOL,'Independent selected score')
                stats['maximum_selected_score_error']=max(stats['maximum_selected_score_error'],abs(value-maximum))
                stats['tied_cells']+=sum(v==maximum for v in values)>1
                stats['below_zero']+=sum(v<0 for v in values);stats['above_one']+=sum(v>1 for v in values)
                stats['minimum']=min(stats['minimum'],min(values));stats['maximum']=max(stats['maximum'],maximum)
                total=math.fsum(values);stats['column_sum_min']=min(stats['column_sum_min'],total);stats['column_sum_max']=max(stats['column_sum_max'],total)
                selected_stats['below_zero']+=value<0;selected_stats['above_one']+=value>1
                selected_stats['minimum']=min(selected_stats['minimum'],value);selected_stats['maximum']=max(selected_stats['maximum'],value)
            need(not f.read(1),'No trailing score bytes')
        for actual,reported in [(stats,c['value_excursions']),(selected_stats,numerics['selected_score_excursions']['predicted.'+level+'.score'])]:
            for key in ['below_zero','above_one']:need(actual[key]==reported[key],'Reported excursion count')
            for key in ['minimum','maximum']:need(abs(actual[key]-reported[key])<=TOL,'Reported rounded numeric extrema')
        observations[level]=dict(stats,selected=selected_stats,sha256=check(path),original_levels=labels,clipping=False,renormalization=False)
    cw=ROOT/'indonesia_reference_crosswalk_v1/CROSSWALK.json'
    check(cw,'999f68b6d86808ea9ae5da241019a353989ecf001ead6e201db5feb9f3aeddfa')
    check(ROOT/'indonesia_reference_crosswalk_parent_review_v1/REVIEW_RECEIPT.json','9c192b2d4c25f8a7fda126f18ccabb321447b56f55b3e13ff2c4c7b0cd307588')
    cross={r['label']:r['coarse5'] for r in read(cw)['primary_crosswalk']}
    need(cross['other'] is None and cross['other T']=='CL:0000084','Frozen null/T treatment')
    groups=defaultdict(lambda:defaultdict(Counter));overall=Counter();confusion=defaultdict(Counter)
    output=[];donors=Counter()
    for cell,n,pr in zip(cells,native,pred):
        need(n['selection']==cell,'Native selection all columns')
        m=n['native']
        need(m['original_cell_id']==cell['cell_id'] and m['source_row']==cell['source_row'] and m['donor_id']==cell['donor_id'] and m['fixed_root']==cell['evaluation_label'],'Native row/root/donor bindings')
        need(hashlib.sha256(cell['cell_id'].encode()).hexdigest()==m['full_ID_sha256'],'Full original ID hash')
        label=pr['predicted.celltype.l1'];target=cross.get(label)
        state=('MISSING' if not label else 'ERROR' if label not in cross else 'NULL' if target is None else 'AGREE' if target==m['fixed_root'] else 'DISAGREE')
        overall[state]+=1;donors[cell['donor_id']]+=1;confusion[m['fixed_root']][target or state]+=1
        for key in ['fixed_root','donor_id','sample_id','library_id','suspension_uuid','batch','orig.ident','native_cell_type']:
            groups[key][m[key]][state]+=1
        groups['donor_x_root'][cell['donor_id']+'|'+m['fixed_root']][state]+=1
        output.append(dict(cell,**{'native.'+k:v for k,v in m.items()},**{k:v for k,v in pr.items() if k!='cell_id'},predicted_coarse5=target,agreement_state=state))
    need(len(donors)==24 and set(donors.values())=={500},'Fixed24x500 without redraw')
    need(not overall['ERROR'] and not overall['MISSING'],'No invented or missing labels')
    def summary(c):
        total=sum(c.values());mapped=c['AGREE']+c['DISAGREE']
        return dict(full_N=total,mapped_N=mapped,null_N=c['NULL'],missing_N=c['MISSING'],error_N=c['ERROR'],agree_N=c['AGREE'],disagree_N=c['DISAGREE'],full_denominator_agreement_fraction=c['AGREE']/total if total else None,mapped_agreement_fraction=c['AGREE']/mapped if mapped else None)
    with (OUT/'INDEPENDENT_PREDICTIONS.tsv').open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(output[0]),delimiter='\t',lineterminator='\n');w.writeheader();w.writerows(output)
    result=dict(status='PASS_INDEPENDENT_RETAINED_SCORE_ALGEBRA',overall=summary(overall),
                groups={k:{name:summary(c) for name,c in bins.items()} for k,bins in groups.items()},
                contingency={k:dict(v) for k,v in confusion.items()},scores=observations,
                rows=12000,donors=24,original_native_metadata_preserved=True,source_count_decodes=0,
                RDS_deserializations=0,fit_calls=0,scientific_GO=False,label_agreement_not_ground_truth=True)
    save('SCORE_REPLAY.json',result)
    return result


def audit():
    exit=read(S/'EXIT.json');failed=read(S/'FAILED.json')
    need(exit['exit_code']==1 and exit['GO']['sha256']==GO_SHA and failed['GO']==exit['GO'] and failed['automatic_retry'] is False,'Exact failed authority')
    need(not (S/'COMPLETE.json').exists(),'No invented completion')
    go=bound(exit['GO']);review=bound(go['code_review'])
    need(review['blocking_findings']==[] and go['phase']=='map' and go['authorized'] is True,'Reviewed map-only operation')
    for n,h in go['code_sha256'].items():check(D/n,h)
    check(D/'BINDINGS.json',go['bindings_sha256']);check(D/'CAPSULE_BINDINGS.json',review['capsule_bindings_sha256'])
    for n,h in go['dependencies'].items():check(ROOT/n,h)
    for stage,refs in go['prior_stages'].items():
        c,e,r=(bound(refs[k]) for k in ['complete','exit','review'])
        need(e['exit_code']==0 and r['blocking_findings']==[] and r['complete']==refs['complete'] and r['exit']==refs['exit'],'Reviewed predecessor')
        need(not (OLD/(stage+'01')/'FAILED.json').exists(),'Unchanged successful predecessor')
    adoption=bound(go['anchors_adoption']);bound(go['parent_adoption_acceptance'])
    check(OLD/'anchors01/ANCHORS.rds','95e41c4cf527be9f2344965609cb7bf367cb902941e530fbc01e15d73d6a0465')
    check(OLD/'sct01/QUERY_SCT.rds','94eb01293a1bb4b427a7a6d62e6564a6e95f485a7ad714d441ff50a7ca4aa5eb')
    inventory={}
    for p in sorted(S.rglob('*')):
        need(not p.is_symlink(),'No linked output')
        if p.is_file():inventory[str(p.relative_to(S))]=dict(sha256=check(p),bytes=p.stat().st_size)
    need('QUERY_MAPPED.rds' in inventory and not any(x.endswith('.partial') for x in inventory),'Retained full checkpoint')
    op=read(S/'OPERATION_RESULT.json')
    need(op['operation']==dict(stage='map',SCT_calls=0,anchor_calls=0,MapQuery_calls=1) and op['original_native_labels_unchanged'] is True and op['scientific_GO'] is False,'Actual operation count')
    log=(S/'mapping.log').read_text()
    need(log.splitlines()[-2:]==['Error: length(unexpected) == 0L is not TRUE','Execution halted'] and 'stack imbalance' not in log and 'no slot of name' not in log,'Only terminal allowlist stop')
    need(log.count('OPERATION_WARNING_BEGIN')==log.count('OPERATION_WARNING_END')==len(op['warnings']),'Primitive warnings all retained')
    need(read(S/'mapping.EXIT.json')['exit_code']==1 and read(S/'mapping.EXIT.json')['child_started'] is True,'Actual R exit1')
    cap=D/'authority/map/capsule_attempt01'
    for p in cap.iterdir():need(p.is_file(),'Capsule regular file');check(p)
    check(D/'authority/map/CAPSULE_GO.json',CAP_SHA)
    need(read(cap/'EXIT.json')['exit_code']==1 and not (cap/'COMPLETE.json').exists() and (cap/'FAILED.json').exists(),'Capsule failure preserved')
    b=read(D/'BINDINGS.json');native=bound(b['runtime_inputs']['native_identities']);known={}
    for name,item in native['files'].items():known[name]=item;known[item['resolved']]=item
    for label,key in [('STARTUP','dll_startup'),('PRE_OPERATION','dll_pre_generated'),('POST_OPERATION','dll_post_gc')]:
        need(inventory['DLL_'+label+'.tsv']['sha256']==b['runtime_inputs'][key]['sha256'],'Exact named DLL boundary')
    pre=u.mapped('NATIVE_PRE_OPERATION_MAPS.txt');post=u.mapped('NATIVE_POST_OPERATION_MAPS.txt')
    need(pre==post,'No new native mappings')
    classes={}
    for name in sorted(pre):
        if name in known:
            h=sha(Path(name).resolve());need(h==known[name]['sha256']==known[name]['frozen_sha256'],'Native identity');classes[name]=h
        else:
            need(name=='/var/cache/nscd/passwd','Unexpected native path')
            need(all('x' not in z.split()[1] for z in (S/'NATIVE_POST_OPERATION_MAPS.txt').read_text().splitlines() if z.endswith(name)),'Nonexec nscd cache')
            classes[name]='non-executable account cache'
    cp=ROOT/'indonesia_seurat_setup_v5/core.py';check(cp,'84a53376f4a659f6f365e0c977422f7073bd80a990fe995e7f98525b2cbe5a24')
    sp=importlib.util.spec_from_file_location('tree_reader',cp);core=importlib.util.module_from_spec(sp);sp.loader.exec_module(core)
    trees={}
    for label,rel,ref,key in [
        ('base','indonesia_seurat_reference_environment_v3/env',b['base_manifest'],'files'),
        ('continuation','indonesia_seurat_reference_environment_v4/library',b['library_manifest'],'files'),
        ('sysroot','indonesia_seurat_reference_environment_v4/sysroot',b['sysroot_manifest'],'staged_tree'),
        ('patched','indonesia_seurat_sparsearray_initializer_environment_v1/build/library',b['runtime_inputs']['patched_manifest'],'files')]:
        frozen=bound(ref)[key];actual=core.tree(ROOT/rel)
        for n,v in actual.items():
            if 'external' in v:
                need(label=='sysroot' and n=='usr/share/zoneinfo' and v['external']==dict(exists=False,path=str(ROOT/'share/zoneinfo')),'Exact absent external alias')
                v['external']['path']=str(u.LOGICAL/'share/zoneinfo')
        need(actual==frozen,'Full runtime tree '+label);trees[label]=dict(entries=len(actual),manifest=ref)
    check(ROOT/Path(go['reference']['path']).relative_to(u.LOGICAL),go['reference']['sha256'])
    need(sha(Path('/usr/bin/bwrap'))=='540166763442828ed86489b87cd85e15e4f300ca38864a9e46d22e21666e3feb','Namespace executable')
    scores=score_audit()
    for name,item in inventory.items():check(S/name,item['sha256'])
    return dict(status='PASS_RETAINED_MAP_INTEGRITY_AND_SCORE_ALGEBRA_WARNING_ADJUDICATION_SEPARATE',
        retained_inventory=inventory,files_rehashed=u.FILES,original_exit=exit,original_FAILED_retained=True,
        original_COMPLETE_absent=True,operation=op,native_additions=[],mapped_native=classes,
        post_failure_full_trees=trees,score_replay_overall=scores['overall'],
        producer_raw_preservation='Reviewed raw_check completed before exported scores; no independent RDS decode claimed.',
        RNG_scope='Retained opaque RDS hash, not decoded.',warning_callstacks_available=False,
        R_calls=0,RDS_deserializations=0,count_decodes=0,fit_calls=0,HTTP=0,scientific_GO=False)


if __name__=='__main__':
    need(len(sys.argv)==2 and sha(Path(__file__))==sys.argv[1] and sys.dont_write_bytecode and not sys.flags.optimize,'Pinned -B checker')
    save('READBACK_STARTED.json',dict(checker_sha256=sys.argv[1],utc=datetime.now(timezone.utc).isoformat()))
    error=None;lock=None
    try:
        os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
        for k,v in [(resource.RLIMIT_AS,2147483648),(resource.RLIMIT_CPU,600),(resource.RLIMIT_CORE,0),(resource.RLIMIT_FSIZE,33554432)]:resource.setrlimit(k,(v,v))
        def expired(*a):raise TimeoutError('900s audit deadline')
        signal.signal(signal.SIGALRM,expired);signal.alarm(900)
        lock=(ROOT/'indonesia_reference_dependency_acquisition_authority_v1/NETWORK.lock').open('rb');fcntl.flock(lock.fileno(),fcntl.LOCK_SH|fcntl.LOCK_NB)
        st=os.fstat(lock.fileno());need((st.st_dev,st.st_ino,st.st_nlink)==(64778,365318495986,1),'Shared canonical lock')
        save('ACTUAL_READBACK.json',audit())
    except BaseException:
        error=traceback.format_exc();save('FAILED.json',dict(error=error));print(error,file=sys.stderr)
    finally:
        signal.alarm(0);save('READBACK_EXIT.json',dict(exit_code=0 if error is None else 1,error=error,utc=datetime.now(timezone.utc).isoformat()))
        if lock is not None:lock.close()
    sys.exit(0 if error is None else 1)
