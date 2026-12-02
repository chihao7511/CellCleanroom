"""Fixed production namespace with fresh host identity; no numerical imports."""
import argparse
import hashlib
import importlib.util
import os
from pathlib import Path
import resource
import signal
import sys
import time
import traceback
import core as c
import device_guard

LEGACY=Path('/path/to/cellcleanroom_work')
PHYSICAL=Path('/path/to/cellcleanroom_work')
REL=Path('work/as_revision_20261102')
NAME='indonesia_reference_transfer_adapter_v5'
PYTHON=str(LEGACY/'venv-geneformer/bin/python')
SUPERVISOR='indonesia_reference_mapping_warning_sources_v3/capsule.py'
SUPERVISOR_SHA='cb8b344b8b841cb59d82941ac22cd370f7c266cbae23ac36e3cc3a646253ab21'
BWRAP_SHA='540166763442828ed86489b87cd85e15e4f300ca38864a9e46d22e21666e3feb'


def command(phase,go_relative,go_sha):
    c.need(phase in c.OUTPUTS and not go_relative.is_absolute() and '..' not in go_relative.parts,'Fixed phase/project GO')
    return ['/usr/bin/bwrap','--die-with-parent','--unshare-net','--unshare-pid',
            '--ro-bind','/','/','--tmpfs','/path/to/home/projects',
            '--bind',str(PHYSICAL),str(LEGACY),'--proc','/proc',
            '--dev','/dev','--ro-bind','/dev/null','/dev/null','--chdir',str(LEGACY/REL),
            '--',PYTHON,'-B',str(LEGACY/REL/NAME/'runner.py'),'--phase',phase,
            '--go',str(LEGACY/REL/go_relative),'--go-sha256',go_sha]


def host_contract(go):
    d=go['production_device']
    c.need(set(d)=={'host','boot_id','project_identity','lock_identity','bwrap_sha256','topology'},'Exact production device contract')
    c.need(d['topology']=='private_PID_proc_dev_host_null_v1' and d['bwrap_sha256']==BWRAP_SHA,'Fixed topology/executable')
    device_guard.validate_host(d['host'])
    c.need(device_guard.snapshot()==d['host'],'Fresh exact host snapshot, not qualification-era device')
    c.need(LEGACY.is_symlink() and os.readlink(LEGACY)==str(PHYSICAL),'Exact project migration alias')
    st=PHYSICAL.stat();c.need([st.st_dev,st.st_ino]==d['project_identity'],'Physical project identity')
    st=(PHYSICAL/REL/'indonesia_reference_dependency_acquisition_authority_v1/NETWORK.lock').stat()
    c.need([st.st_dev,st.st_ino,st.st_nlink]==d['lock_identity'],'Current canonical resource lock')
    c.need(Path('/proc/sys/kernel/random/boot_id').read_text().strip()==d['boot_id'],'Current boot')
    c.need(c.sha(Path('/usr/bin/bwrap'))==BWRAP_SHA,'Exact bwrap bytes')
    return d


def main():
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=tuple(c.OUTPUTS),required=True)
    p.add_argument('--go',required=True);p.add_argument('--go-sha256',required=True);args=p.parse_args()
    c.need(sys.platform=='linux' and sys.executable==PYTHON and sys.dont_write_bytecode and not sys.flags.optimize,'Pinned unoptimized host Python -B')
    c.need(c.HERE==PHYSICAL/REL/NAME,'Exact physical execution successor')
    gp=c.plain(Path(args.go));c.need(gp.is_relative_to(PHYSICAL/REL),'Physical project GO required')
    go=c.read(gp);c.need(c.sha(gp)==args.go_sha256 and go['phase']==args.phase and go['parent_authorized'] is True,'Explicit hash-bound phase GO')
    c.need(go['code_sha256']==c.code_pins() and go['bindings_sha256']==c.sha(c.HERE/'BINDINGS.json'),'Current code/bindings')
    d=host_contract(go)
    src=PHYSICAL/REL/SUPERVISOR;c.need(c.sha(src)==SUPERVISOR_SHA,'Pinned bounded nonnumeric supervisor')
    spec=importlib.util.spec_from_file_location('_bounded_host_supervisor',src);supervisor=importlib.util.module_from_spec(spec);spec.loader.exec_module(supervisor)
    c.need(not (c.HERE/c.OUTPUTS[args.phase]).exists(),'No phase repeat')
    base=c.HERE/'namespace';c.need(not base.is_symlink(),'Unlinked namespace owner')
    if not base.exists():base.mkdir()
    out=base/args.phase;out.mkdir();error=None;start=time.monotonic()
    logical_ref=dict(path=str(LEGACY/REL/gp.relative_to(PHYSICAL/REL)),sha256=args.go_sha256)
    try:
        def interrupted(*unused):raise TimeoutError('7500s bounded host namespace lifetime')
        for sig in (signal.SIGALRM,signal.SIGTERM,signal.SIGINT):signal.signal(sig,interrupted)
        signal.alarm(7500);os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
        for k,v in [(resource.RLIMIT_AS,17179869184),(resource.RLIMIT_CPU,7500),(resource.RLIMIT_CORE,0),(resource.RLIMIT_FSIZE,268435456)]:resource.setrlimit(k,(v,v))
        c.write(out/'HOST_ADMISSION.json',dict(go=logical_ref,production_device=d,code_sha256=c.code_pins(),
                inner_atomic_NETWORK_lock_required=True,host_only_no_numeric_imports=True))
        supervisor.run_child(command(args.phase,gp.relative_to(PHYSICAL/REL),args.go_sha256),out,start+7495)
        c.need(c.sha(gp)==args.go_sha256 and c.sha(Path('/usr/bin/bwrap'))==BWRAP_SHA,'Authority/namespace binary stable')
        c.need(c.read(c.HERE/'launch'/args.phase/'EXIT.json')['exit_code']==0 and
               (c.HERE/c.OUTPUTS[args.phase]/'COMPLETE.json').is_file() and
               not (c.HERE/c.OUTPUTS[args.phase]/'FAILED.json').exists(),'Inner successful terminal')
        c.write(out/'COMPLETE.json',dict(go=logical_ref,status='PRODUCTION_NAMESPACE_EXIT0_NOT_INDEPENDENT_REVIEW'))
    except BaseException:
        error=traceback.format_exc();c.write(out/'FAILED.json',dict(error=error,automatic_retry=False))
    finally:
        signal.alarm(0);c.write(out/'EXIT.json',dict(exit_code=0 if error is None else 1,error=error,go=logical_ref,elapsed_seconds=time.monotonic()-start,automatic_retry=False))
    return 0 if error is None else 1


if __name__=='__main__':sys.exit(main())
