"""Exactly one parent-GO full generated equivalence. No study input admission."""
import argparse
import faulthandler
import fcntl
import importlib
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import time
import traceback
import core as c
import runtime_binding as r
import runner
import device_guard

OUT = c.HERE/'qualification01'
PYTHON = '/path/to/cellcleanroom_work/venv-geneformer/bin/python'
SERVER = Path('/path/to/cellcleanroom_work/work/as_revision_20261102')
LOCK = c.ROOT/'indonesia_reference_dependency_acquisition_authority_v1/NETWORK.lock'
BWRAP_SHA = '540166763442828ed86489b87cd85e15e4f300ca38864a9e46d22e21666e3feb'
QUAL_LIMITS = r.QUAL_LIMITS
GO_STATUS = 'GO_ONE_GENERATED_SINGLE_THREAD_EQUIVALENCE'
REVIEW_STATUS = 'PASS_INDEPENDENT_SINGLE_THREAD_ADAPTER_CODE_REVIEW_FOR_GENERATED_QUALIFICATION'


def expected_bindings():
    return r.expected_bindings(c)


def validate_documents(go, review, expected):
    c.need(go.get('status') == GO_STATUS and go.get('parent_authorized') is True and
           go.get('generated_equivalence_authorized') is True, 'Separate exact qualification GO required')
    for key in ('actual_count_reads_authorized','actual_fits_authorized','HTTP_authorized',
                'automatic_retry_authorized','scientific_GO'):
        c.need(go.get(key) is False, 'No study/network/retry authority: '+key)
    c.need(type(go.get('max_envelope_starts')) is int and go['max_envelope_starts'] == 1 and
           go.get('output') == str(OUT), 'One fixed absent qualification owner')
    c.need(go.get('qualification_limits') == QUAL_LIMITS and
           all(type(go['qualification_limits'][k]) is int for k in QUAL_LIMITS), 'Exact typed qualification limits')
    c.need(review.get('status') == REVIEW_STATUS and review.get('independent_of_implementer') is True and
           review.get('blocking_findings') == [], 'Independent candidate review before invocation')
    for item in (go,review):
        for key, value in expected.items():
            c.need(type(item.get(key)) is type(value) and item[key] == value, 'Exact qualification binding: '+key)
        r.validate_profile(item['runtime_profile'])


def check_sources():
    bindings = c.read(c.HERE/'BINDINGS.json')
    for path, digest in bindings['dependencies'].items():
        c.need(c.sha(c.ROOT/path) == digest, 'Existing dependency drift: '+path)
    for name in ('reference_extension_v1/run_transfer.py','reference_extension_v1/independent_verify.py'):
        c.need(c.sha(c.ROOT/name) == bindings['metadata_pins'][name], 'Frozen source algorithm drift')
    c.need(r.file_identity('/usr/bin/bwrap')['sha256'] == BWRAP_SHA, 'Pinned supported bwrap')


def admit(ref):
    c.need(sys.executable == PYTHON and c.ROOT == SERVER and not sys.flags.optimize,
           'Pinned unoptimized server interpreter')
    go = c.read_ref(ref); expected = expected_bindings()
    review = c.read_ref(go['implementation_review'])
    validate_documents(go,review,expected); check_sources()
    for key in r.NATIVE_ENV:
        c.need(not os.environ.get(key), 'Unreviewed loader environment: '+key)
    return go,expected


def bounds():
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    resource.setrlimit(resource.RLIMIT_AS,(17179869184,)*2)
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    resource.setrlimit(resource.RLIMIT_FSIZE,(4194304,)*2)


def interrupted(number, frame):
    raise TimeoutError('Qualification interrupted: '+str(number))


def guard_for_fixture(ref, go):
    command = c.read(OUT/'COMMAND.json')
    observed = device_guard.snapshot()
    c.write(OUT/'DEVICE_IDENTITY.json',dict(host=command['host_device_identity'],child=observed,
            child_euid=os.geteuid(),go=ref,command_sha256=c.sha(OUT/'COMMAND.json')))
    guard = device_guard.guard_class()(OUT,command['host_device_identity'])
    c.need(guard.child_device == observed, 'Stable child device capture')
    binding = c.read(c.HERE/'BINDINGS.json')
    extras = [c.HERE,c.ROOT/'reference_extension_v1/run_transfer.py',Path('/proc/self').resolve(),
              c.ref_path(ref),c.ref_path(go['implementation_review']),c.ref_path(go['runtime_policy'])]
    for path,digest in binding['runtime_readonly_files'].items():
        c.need(r.file_identity(path)['sha256'] == digest,'Readonly import file pin')
        extras.append(Path(path))
    guard.library_roots = (*guard.library_roots,*extras)
    guard.install()
    def no_assets(event, args):
        if event == 'open' and not isinstance(args[0],int):
            p = Path(os.fsdecode(args[0])).resolve()
            writing = (args[1] and any(x in args[1] for x in 'wax+')) or args[2] & (
                os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND)
            if not writing and not any(p == root or p.is_relative_to(root) for root in guard.library_roots):
                guard.reject(event,args,'Generated qualification denies asset read: '+str(p),PermissionError)
    sys.addaudithook(no_assets)
    return guard


def native_observation(guard, profile):
    paths = r.loaded_native_paths()
    roots = (Path(sys.prefix).resolve(),Path(sys.base_prefix).resolve(),Path('/usr/lib'),Path('/lib').resolve())
    c.need(all(any(Path(p).is_relative_to(root) for root in roots) for p in paths), 'Mapped software roots only')
    guard.library_roots = (*guard.library_roots,*[Path(p) for p in paths])
    files = {p:r.file_identity(p)['sha256'] for p in sorted(paths)}
    modules = {name:str(Path(sys.modules[name].__file__).resolve()) for name in r.PACKAGES}
    current = r.observe_profile(profile)
    proof = dict(loaded_native_files=files,module_paths=modules,runtime_profile=profile,
                 threadpool_identity=r.pool_identity(current['threadpools']))
    state = r.verify_loaded(proof,c.read(c.HERE/'RUNTIME_IDENTITY.json'),'fit')
    return dict(loaded_native_files=files,module_paths=modules,thread_state=state)


def child(ref):
    go,expected = admit(ref); bounds()
    resource.setrlimit(resource.RLIMIT_CPU,(120,120))
    for sig in (signal.SIGALRM,signal.SIGTERM,signal.SIGINT): signal.signal(sig,interrupted)
    signal.alarm(120)
    command = c.read(OUT/'COMMAND.json')
    c.need(command['go'] == ref and command['code_sha256'] == c.code_pins(), 'Exact one-shot command')
    c.need(os.readlink('/proc/self/ns/net') != command['host_network_namespace'], 'Isolated network namespace')
    c.write(OUT/'FIXTURE_ENTERED.json',dict(pid=os.getpid(),go=ref,network_namespace=os.readlink('/proc/self/ns/net'),
                                         generated_only=True,command_sha256=c.sha(OUT/'COMMAND.json')))
    faulthandler.enable(); guard = None
    try:
        guard = guard_for_fixture(ref,go)
        import numpy
        import h5py
        import pandas
        import scipy.sparse
        import scipy.linalg
        import sklearn.decomposition
        import sklearn.linear_model
        import joblib
        import threadpoolctl
        import baseline
        import replay
        import fit
        import qualification_fixture
        guard.finish_import()
        guard.verify_identity()
        c.write(OUT/'DEVICE_IMPORT_COMPLETE.json',dict(device_identity=dict(path=str(OUT/'DEVICE_IDENTITY.json'),
                sha256=c.sha(OUT/'DEVICE_IDENTITY.json')),verified_opens=guard.null_devices,
                child=guard.child_device,go=ref))
        c.need(h5py.__version__ == '3.14.0' and h5py.version.hdf5_version == '1.14.6','Pinned HDF5 import only')
        events = {}; calls = {'SVD_started':0,'SVD_returned':0,'classifier_started':0,'classifier_returned':0}
        def record(name, value):
            c.need(name not in events, 'No repeated fixture phase')
            events[name] = value; c.write(OUT/(name+'.json'),value)
        original_svd = scipy.linalg.svd
        original_fit = sklearn.linear_model.LogisticRegression.fit
        def observed_svd(*args,**kwargs):
            calls['SVD_started'] += 1
            answer = original_svd(*args,**kwargs)
            calls['SVD_returned'] += 1
            return answer
        def observed_fit(self,*args,**kwargs):
            calls['classifier_started'] += 1
            answer = original_fit(self,*args,**kwargs)
            calls['classifier_returned'] += 1
            return answer
        scipy.linalg.svd = observed_svd
        sklearn.linear_model.LogisticRegression.fit = observed_fit
        with threadpoolctl.threadpool_limits(limits=1):
            before = native_observation(guard,expected['runtime_profile'])
            c.write(OUT/'RUNTIME_BEFORE.json',before)
            test = qualification_fixture.AdapterTests('test_baseline_equivalence')
            test.recorder = record
            test.test_baseline_equivalence()
            c.need(all(value == 2 for value in calls.values()),'Exactly two complete generated PCA/classifier paths')
            after = native_observation(guard,expected['runtime_profile'])
            c.need(all(after['loaded_native_files'].get(k) == v for k,v in before['loaded_native_files'].items()),'Loaded software drift')
            c.write(OUT/'RUNTIME_AFTER.json',after)
        scipy.linalg.svd = original_svd
        sklearn.linear_model.LogisticRegression.fit = original_fit
        c.need(set(events) == {'NORMALIZATION_ASSERTION','ORIGINAL_BLOCK_COMPLETE','ADAPTER_BLOCK_COMPLETE','ALL_COMPARISONS_COMPLETE'}, 'Full fixture evidence')
        c.need(not any(x['disposition'] == 'DENIED' and x['phase'] != 'import' for x in guard.events),'Unexpected runtime denial')
        c.need(c.code_pins() == expected['code_sha256'] and expected_bindings() == expected, 'Code/policy drift')
        source = c.ROOT/'reference_extension_v1/run_transfer.py'
        source_sha = c.sha(source)
        c.need(source_sha == c.read(c.HERE/'BINDINGS.json')['metadata_pins'][str(source.relative_to(c.ROOT))],'Original source postrun drift')
        r.same_identity(c.read(c.HERE/'RUNTIME_IDENTITY.json'),r.capture_static())
        result = dict(expected,status='PASS_GENERATED_BASELINE_ADAPTER_EQUIVALENCE',
                      **events['ALL_COMPARISONS_COMPLETE'],pre_PCA_normalization_equal=True,
                      original_block_executed=True,adapter_block_executed=True,generated_PCA_fits=2,
                      generated_classifier_fits=2,SVD_calls=2,real_count_reads=0,actual_fits=0,HTTP=0,exit_code=0,
                      loaded_native_files=after['loaded_native_files'],module_paths=after['module_paths'],
                      threadpool_identity=r.pool_identity(after['thread_state']['threadpools']),
                      runtime_observations={name:dict(path=str(OUT/name),sha256=c.sha(OUT/name))
                                            for name in ('RUNTIME_BEFORE.json','RUNTIME_AFTER.json')},
                      observation_counts=calls,guard_events=guard.events,source_postrun_sha256=source_sha,
                      device_identity=dict(path=str(OUT/'DEVICE_IDENTITY.json'),sha256=c.sha(OUT/'DEVICE_IDENTITY.json')),
                      device_import=dict(path=str(OUT/'DEVICE_IMPORT_COMPLETE.json'),sha256=c.sha(OUT/'DEVICE_IMPORT_COMPLETE.json')),
                      independent_actual_review_pending=True,scientific_GO=False,go=ref)
        r.validate_result(result,expected)
        c.write(OUT/'RESULT.json',result)
    except BaseException as error:
        c.write(OUT/'FAILED.json',dict(error=repr(error),frames=[dict(file=f.filename,line=f.lineno,function=f.name)
                for f in traceback.StackSummary.extract(traceback.walk_tb(error.__traceback__),lookup_lines=False)],
                guard_events=[] if guard is None else guard.events,automatic_retry=False))
        raise
    finally:
        signal.alarm(0)


def launch(ref):
    go,expected = admit(ref); bounds()
    fd = os.open(c.plain(LOCK),os.O_RDONLY | os.O_NOFOLLOW)
    proc = None
    try:
        actual = os.fstat(fd); target = LOCK.stat()
        c.need(actual.st_nlink == 1 and (actual.st_dev,actual.st_ino) == (target.st_dev,target.st_ino),'Existing NETWORK inode')
        try:
            fcntl.flock(fd,fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            defer = c.HERE/'QUALIFICATION_DEFER.json'
            if not defer.exists(): c.write(defer,dict(go=ref,status='WAIT_NETWORK_LOCK_BUSY',attempt_started=False))
            return 75
        c.need(not OUT.exists() and not OUT.is_symlink(),'Exclusive qualification owner refuses repeat')
        OUT.mkdir()
        code = None; error = None; observed = {}; started = time.monotonic()
        try:
            for sig in (signal.SIGALRM,signal.SIGTERM,signal.SIGINT): signal.signal(sig,interrupted)
            signal.alarm(120)
            c.write(OUT/'ADMITTED.json',dict(go=ref,code_sha256=c.code_pins(),runtime_policy=expected['runtime_policy'],
                                          attempt_consumed=True,NETWORK_lock_held=True))
            r.same_identity(c.read(c.HERE/'RUNTIME_IDENTITY.json'),r.capture_static())
            host_device = device_guard.snapshot()
            device_guard.validate_host(host_device)
            command = ['/usr/bin/bwrap','--die-with-parent','--unshare-net','--unshare-pid',
                       '--sync-fd',str(fd),'--ro-bind','/','/','--bind',str(OUT),str(OUT),
                       '--proc','/proc','--dev','/dev','--ro-bind','/dev/null','/dev/null',
                       '--',PYTHON,'-B',str(c.HERE/'qualify.py'),
                       '--go',ref['path'],'--go-sha256',ref['sha256'],'--child']
            env = dict(os.environ,PYTHONOPTIMIZE='0',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',
                       OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
            c.write(OUT/'COMMAND.json',dict(expected,argv=command,go=ref,compute_threads=1,
                    host_device_identity=host_device,
                    qualification_limits=QUAL_LIMITS,host_network_namespace=os.readlink('/proc/self/ns/net'),
                    lock_retention='parent and bwrap sync-fd until sandbox exit/reap',automatic_retry=False))
            with (OUT/'process.log').open('xb') as log:
                proc = subprocess.Popen(command,cwd=c.ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,
                                        pass_fds=(fd,),start_new_session=True)
                c.write(OUT/'STARTED.json',dict(pid=proc.pid,go=ref,wrapper_process_started=True,
                                              fixture_entry_requires_separate_receipt=True))
                code = runner.wait_bounded(proc,max(0,120-(time.monotonic()-started)),4,observed)
                log.flush(); os.fsync(log.fileno())
        except BaseException as exc:
            error = repr(exc)
        finally:
            signal.alarm(0)
            for sig in (signal.SIGINT,signal.SIGTERM): signal.signal(sig,signal.SIG_IGN)
            if proc is not None:
                try:
                    os.killpg(proc.pid,signal.SIGKILL)
                except ProcessLookupError:
                    pass
                try:
                    code = proc.wait(timeout=5)
                except BaseException as exc:
                    error = (error or '')+' CLEANUP_ERROR: '+repr(exc)
                    code = proc.poll()
            result_ref = dict(path=str(OUT/'RESULT.json'),sha256=c.sha(OUT/'RESULT.json')) if (OUT/'RESULT.json').exists() else None
            command_sha = c.sha(OUT/'COMMAND.json') if (OUT/'COMMAND.json').exists() else None
            c.write(OUT/'EXIT.json',dict(exit_code=code,error=error,result=result_ref,command_sha256=command_sha,
                    go=ref,elapsed_seconds=time.monotonic()-started,maximum_observed_threads=observed.get('maximum_observed_threads',0),
                    log_bytes=(OUT/'process.log').stat().st_size if (OUT/'process.log').exists() else 0,
                    automatic_retry=False,real_count_reads=0,actual_fits=0,HTTP=0))
        if code != 0 or error is not None or result_ref is None or (OUT/'FAILED.json').exists():
            return 1
        try:
            result = c.read_ref(result_ref); r.validate_result(result,expected)
            c.need(expected_bindings() == expected, 'Postprocess code/profile drift')
            proof = dict(result,result=result_ref,process_exit=dict(path=str(OUT/'EXIT.json'),sha256=c.sha(OUT/'EXIT.json')),
                         command=dict(path=str(OUT/'COMMAND.json'),sha256=command_sha),command_sha256=command_sha)
            c.write(OUT/'QUALIFICATION_PROOF.json',proof)
        except BaseException as exc:
            c.write(OUT/'POSTPROCESS_FAILED.json',dict(error=repr(exc),automatic_retry=False))
            return 1
        return 0
    finally:
        os.close(fd)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--go',required=True); parser.add_argument('--go-sha256',required=True)
    parser.add_argument('--child',action='store_true')
    args = parser.parse_args(); reference = dict(path=args.go,sha256=args.go_sha256)
    if args.child: child(reference)
    else: sys.exit(launch(reference))
