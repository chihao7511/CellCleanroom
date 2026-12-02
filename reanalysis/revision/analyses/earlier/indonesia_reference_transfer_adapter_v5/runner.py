"""Separate parent-GO fit/replay processes; pinned existing supervision and resource lock."""
import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import time
import sys
import traceback
import core as c
import runtime_binding
import device_guard


def load_runtime():
    b = json.loads((c.HERE/'BINDINGS.json').read_text())
    for path,h in b['dependencies'].items(): c.need(c.sha(c.ROOT/path) == h, 'Runtime dependency changed: '+path)
    def load(name,path):
        c.need(name not in sys.modules, 'Unexpected preloaded runtime module: '+name)
        spec = importlib.util.spec_from_file_location(name,path); module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module; spec.loader.exec_module(module); return module
    selected = load('selected',c.ROOT/'indonesia_selected_counts_v1/selected.py')
    runtime = load('_transfer_pinned_supervisor',c.ROOT/'indonesia_selected_counts_v1/runner.py')
    guard_runtime = selected.reuse('runner')
    return runtime, guard_runtime


def install_guard(output,guard_runtime,go,ref):
    bindings=c.read(c.HERE/'BINDINGS.json')
    files=[]
    for name,digest in bindings['runtime_readonly_files'].items():
        path=Path(name)
        c.need(path.resolve(strict=True)==path and path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest()==digest,'Pinned readonly runtime file')
        files.append(path)
    host=go['production_device']['host']
    device_guard.validate_host(host)
    guard=device_guard.guard_class()(output,host)
    command=c.HERE/'launch'/go['phase']/'LAUNCH.json'
    record=c.read(command)
    c.need(record['host_device_identity']==host and record['go']==ref,'Bound production command/device')
    c.write(output/'DEVICE_IDENTITY.json',dict(host=host,child=guard.child_device,
            child_euid=os.geteuid(),go=ref,command_sha256=c.sha(command)))
    guard.library_roots=(*guard.library_roots,c.HERE,*files,Path('/proc/self').resolve())
    guard.install()
    return guard


def child(ref,phase,fd,old,guard_runtime):
    old.server_only(); old.resource_bounds()
    lock = c.plain(c.ROOT/'indonesia_reference_dependency_acquisition_authority_v1/NETWORK.lock').stat()
    actual = os.fstat(fd)
    c.need(actual.st_nlink == 1 and (actual.st_dev,actual.st_ino) == (lock.st_dev,lock.st_ino), 'Inherited exclusive network/resource lock')
    fcntl.flock(fd,fcntl.LOCK_EX | fcntl.LOCK_NB)
    go,*_ = c.authorize(ref,phase)
    backend = Path(sys.prefix)/guard_runtime.BACKEND_RELATIVE
    c.need(c.sha(backend) == guard_runtime.BACKEND_SHA256, 'Pinned HDF5 backend')
    output = c.HERE/c.OUTPUTS[phase]
    c.need(not output.exists() and not output.is_symlink(), 'Existing output refuses retry')
    output.mkdir(); control = os.open(output/'CONTROL.lock',os.O_CREAT|os.O_EXCL|os.O_RDWR|os.O_NOFOLLOW,0o600)
    fcntl.flock(control,fcntl.LOCK_EX | fcntl.LOCK_NB)
    prior = None; guard = None
    try:
        c.write(output/'RUN_STARTED.json',dict(utc=old.now(),go=ref,phase=phase,pid=os.getpid(),limits=c.LIMITS))
        for sig in (signal.SIGALRM,signal.SIGTERM,signal.SIGINT): signal.signal(sig,old.interrupted)
        signal.alarm(c.LIMITS['wall_seconds'])
        if phase == 'replay':
            prior = c.plain(c.HERE/'fit01/CONTROL.lock').open('rb')
            fcntl.flock(prior,fcntl.LOCK_SH | fcntl.LOCK_NB)
        proof = runtime_binding.admit(c,go,c.read_ref(go['implementation_review']))
        guard = install_guard(output,guard_runtime,go,ref)
        guard.library_roots = (*guard.library_roots,Path('/proc/self').resolve(),
                               *[Path(p) for p in proof['loaded_native_files']])
        import numpy
        import h5py
        import pandas
        import scipy.sparse
        from threadpoolctl import threadpool_limits
        if phase == 'fit':
            import sklearn.decomposition
            import sklearn.linear_model
            import joblib
            import threadpoolctl
            import baseline
            import fit
        else:
            import replay
        # One profile for normalization, all three arms, metrics, and replay.
        with threadpool_limits(limits=1):
            before = runtime_binding.verify_loaded(proof,c.read(c.HERE/'RUNTIME_IDENTITY.json'),phase)
            guard.finish_import()
            guard.verify_identity()
            c.write(output/'DEVICE_IMPORT_COMPLETE.json',dict(go=ref,child=guard.child_device,
                    verified_opens=guard.null_devices,device_identity=dict(path=str(output/'DEVICE_IDENTITY.json'),
                    sha256=c.sha(output/'DEVICE_IDENTITY.json'))))
            c.need(h5py.__version__ == '3.14.0' and h5py.version.hdf5_version == '1.14.6', 'Pinned HDF5 versions')
            if phase == 'fit':
                result = fit.run(ref)
            else:
                result = replay.run(ref)
            c.need(not any(e['disposition'] == 'DENIED' and e['phase'] != 'import' for e in guard.events), 'Runtime guard')
            after = runtime_binding.verify_loaded(proof,c.read(c.HERE/'RUNTIME_IDENTITY.json'),phase)
        guard.verify_identity()
        result['qualification_reuse'] = go['qualification_reuse']
        result['runtime_qualification'] = go['runtime_qualification']
        result['runtime_identity'] = proof['runtime_identity']
        result['runtime_policy'] = proof['runtime_policy']
        result['runtime_profile'] = proof['runtime_profile']
        result['thread_observations'] = dict(before=before,after=after)
        c.write(output/'COMPLETE.json',result)
        c.write(output/'RUN_COMPLETE.json',dict(utc=old.now(),phase=phase,go=ref,
                complete=dict(path=str(output/'COMPLETE.json'),sha256=c.sha(output/'COMPLETE.json')),
                guard_events=guard.events,HTTP=0,fits=3 if phase == 'fit' else 0,scientific_closure=False))
    except BaseException as error:
        trace=dict(error=repr(error),frames=[dict(file=f.filename,line=f.lineno,function=f.name)
                   for f in traceback.StackSummary.extract(traceback.walk_tb(error.__traceback__),lookup_lines=False)])
        c.write(output/'FAILED.json',dict(utc=old.now(),go=ref,phase=phase,traceback=trace,
                guard_events=[] if guard is None else guard.events,partial_outputs_retained=True,automatic_retry=False))
        raise
    finally:
        signal.alarm(0)
        if prior is not None: prior.close()
        os.close(control)


def process_ids(pid):
    found = {pid}; pending = [pid]
    while pending:
        parent = pending.pop()
        try:
            children = (Path('/proc')/str(parent)/'task'/str(parent)/'children').read_text().split()
        except FileNotFoundError:
            continue
        for value in children:
            child = int(value)
            if child not in found:
                found.add(child); pending.append(child)
    return found


def wait_bounded(child, wall_seconds, process_threads_max, observed):
    start = time.monotonic()
    while child.poll() is None:
        c.need(time.monotonic()-start < wall_seconds, 'Finite process deadline')
        for pid in process_ids(child.pid):
            try:
                tasks = len(list((Path('/proc')/str(pid)/'task').iterdir()))
            except FileNotFoundError:
                continue
            observed['maximum_observed_threads'] = max(observed.get('maximum_observed_threads',0),tasks)
            c.need(tasks <= process_threads_max, 'Physical process thread ceiling')
        time.sleep(0.02)
    return child.wait()


def supervise(command, folder, go_ref, fd, env, old):
    child = None; code = None; error = None; observed = {}; started = time.monotonic()
    c.write(folder/'LAUNCH.json',dict(utc=old.now(),go=go_ref,command=command,host_device_identity=c.read_ref(go_ref)['production_device']['host'],automatic_retry=False))
    try:
        with (folder/'process.log').open('xb') as log:
            child = subprocess.Popen(command,cwd=c.ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,
                                     start_new_session=True,pass_fds=(fd,))
            code = wait_bounded(child,7470,4,observed)
            log.flush(); os.fsync(log.fileno())
    except BaseException:
        error = traceback.format_exc()
    finally:
        signal.alarm(0)
        for sig in (signal.SIGINT,signal.SIGTERM): signal.signal(sig,signal.SIG_IGN)
        if child is not None:
            try:
                final = old.terminate_group(child)
                if code is None: code = final
            except BaseException:
                error = (error or '')+'\nCLEANUP_ERROR\n'+traceback.format_exc()
        c.write(folder/'EXIT.json',dict(utc=old.now(),exit_code=code,child_started=child is not None,
                launcher_error=error,go_sha256=go_ref['sha256'],elapsed_seconds=time.monotonic()-started,
                maximum_observed_threads=observed.get('maximum_observed_threads',0),
                exit_only_not_independent_verification=True,automatic_retry=False))
    return code if error is None and code is not None and 0 <= code <= 255 else 1


def launch(ref,phase,old):
    old.server_only(); go,*_ = c.authorize(ref,phase)
    namespace=c.read(c.HERE/'namespace'/phase/'HOST_ADMISSION.json')
    c.need(namespace['go']==ref and namespace['production_device']==go['production_device'] and
           namespace['code_sha256']==c.code_pins(),'Fresh hash-bound host namespace admission')
    device_guard.validate_child(go['production_device']['host'],device_guard.snapshot(),os.geteuid())
    c.need(c.sha(Path('/usr/bin/bwrap'))==go['production_device']['bwrap_sha256']=='540166763442828ed86489b87cd85e15e4f300ca38864a9e46d22e21666e3feb','Pinned namespace executable')
    c.need(not (c.HERE/c.OUTPUTS[phase]).exists() and not (c.HERE/c.OUTPUTS[phase]).is_symlink(), 'Existing phase owner')
    base = c.HERE/'launch'
    c.need(not base.is_symlink(), 'Linked launch owner')
    if not base.exists(): base.mkdir()
    folder = base/phase; folder.mkdir(); fd = None
    try:
        for sig in (signal.SIGALRM,signal.SIGTERM,signal.SIGINT): signal.signal(sig,old.interrupted)
        signal.alarm(7490); old.resource_bounds(); fd = old.lock_network()
        command = [old.PYTHON,'-B',str(c.HERE/'runner.py'),'--phase',phase,'--go',ref['path'],'--go-sha256',ref['sha256'],'--child-lock-fd',str(fd)]
        env = dict(os.environ,PYTHONOPTIMIZE='0',PYTHONDONTWRITEBYTECODE='1',
                   OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
        return supervise(command,folder,ref,fd,env,old)
    except BaseException:
        if not (folder/'LAUNCH.json').exists(): c.write(folder/'LAUNCH.json',dict(go=ref,phase=phase,child_started=False))
        if not (folder/'EXIT.json').exists(): c.write(folder/'EXIT.json',dict(go_sha256=ref['sha256'],exit_code=None,launcher_error=traceback.format_exc(),automatic_retry=False))
        return 1
    finally:
        signal.alarm(0)
        if fd is not None: os.close(fd)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--phase',choices=tuple(c.OUTPUTS),required=True)
    p.add_argument('--go',required=True); p.add_argument('--go-sha256',required=True)
    p.add_argument('--child-lock-fd',type=int,help=argparse.SUPPRESS)
    args = p.parse_args(); ref = dict(path=args.go,sha256=args.go_sha256); old,guard_runtime = load_runtime()
    if args.child_lock_fd is not None: child(ref,args.phase,args.child_lock_fd,old,guard_runtime)
    else: sys.exit(launch(ref,args.phase,old))
