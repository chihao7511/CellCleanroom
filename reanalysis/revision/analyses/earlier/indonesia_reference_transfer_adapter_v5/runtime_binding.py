"""Read-only runtime identity and fail-closed qualification. Stdlib only on import."""
import hashlib
import json
import os
from pathlib import Path
import stat
import sys
import sysconfig

PACKAGES = {'numpy': 'numpy', 'scipy': 'scipy', 'sklearn': 'scikit_learn',
            'pandas': 'pandas', 'h5py': 'h5py', 'joblib': 'joblib',
            'threadpoolctl': 'threadpoolctl'}
NATIVE_ENV = ('LD_PRELOAD', 'LD_LIBRARY_PATH', 'LD_AUDIT', 'PYTHONPATH', 'PYTHONHOME')
QUAL_LIMITS = {'wall_seconds':120, 'combined_stdout_stderr_bytes_max':4194304,
               'core_dump_bytes':0, 'max_envelope_starts':1}


def need(ok, message):
    if not ok:
        raise ValueError(message)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def validate_profile(profile):
    expected = dict(applies_to_all_new_arms=['Indonesia/native/12000','aida_v2/native/12000','onek1k/native/12000'],
                    compute_library_threads=1,maximum_process_threads=4,cpu_affinity_count=1,
                    address_space_bytes=17179869184,threadpool_state_checked_before_and_after=True)
    need(isinstance(profile,dict) and profile == expected, 'Exact parent single-thread profile')
    need(all(type(profile[k]) is type(v) for k,v in expected.items()), 'Strict profile types')


def policy(c):
    ref = c.read(c.HERE/'POLICY_REF.json')
    need(ref == {'path':'indonesia_reference_single_thread_policy_v1/PARENT_POLICY.json',
                 'sha256':'7a48b87759c08437121f7990c32457a6876f23af3bb9aecb3cd5b1ba26d6005c'}, 'Exact parent policy ref')
    document = c.read_ref(ref)
    need(document['status'] == 'PARENT_ACCEPTED_IMPLEMENTATION_AND_QUALIFICATION_PREPARATION_NOT_FIT_GO', 'Preparation policy not a GO')
    validate_profile(document['policy'])
    return document['policy']


def expected_bindings(c):
    profile = policy(c)
    return dict(code_sha256=c.code_pins(),bindings_sha256=c.sha(c.HERE/'BINDINGS.json'),
                runtime_identity=dict(path=str(c.HERE/'RUNTIME_IDENTITY.json'),sha256=c.sha(c.HERE/'RUNTIME_IDENTITY.json')),
                runtime_policy=c.read(c.HERE/'POLICY_REF.json'),runtime_profile=profile,
                qualification_limits=dict(QUAL_LIMITS),
                fixture_spec_sha256=c.sha(c.HERE/'FIXTURE.json'),
                fixture_code_sha256=c.sha(c.HERE/'qualification_fixture.py'),
                qualified_compute_threads=profile['compute_library_threads'])


def observe_profile(profile):
    validate_profile(profile)
    from threadpoolctl import threadpool_info
    pools = threadpool_info()
    need(bool(pools) and all(type(p.get('num_threads')) is int and p['num_threads'] == 1 for p in pools),
         'Every observed compute pool must use exactly one thread')
    tasks = len(list(Path('/proc/self/task').iterdir()))
    affinity = sorted(os.sched_getaffinity(0))
    need(1 <= tasks <= profile['maximum_process_threads'] and len(affinity) == 1, 'Physical tasks/CPU affinity')
    return dict(threadpools=pools,physical_process_threads=tasks,affinity=affinity)


def pool_identity(pools):
    return sorted([{k:v for k,v in pool.items() if k != 'num_threads'} for pool in pools],
                  key=lambda item:item['filepath'])


def file_identity(path):
    requested = Path(path).absolute()
    resolved = requested.resolve(strict=True)
    before = resolved.stat()
    need(stat.S_ISREG(before.st_mode), 'Runtime file must be regular: '+str(requested))
    h = hashlib.sha256()
    with resolved.open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            h.update(block)
    after = resolved.stat()
    need((before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns) ==
         (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns),
         'Runtime file changed while hashing')
    return dict(path=str(requested), resolved=str(resolved), bytes=before.st_size,
                sha256=h.hexdigest())


def tree_identity(root):
    root = Path(root)
    need(root.is_dir() and not root.is_symlink(), 'Unlinked runtime tree')
    entries = {}
    for directory, dirs, files in os.walk(root, followlinks=False):
        for name in (*dirs, *files):
            need(not (Path(directory)/name).is_symlink(), 'Linked runtime tree entry')
        for name in sorted(files):
            p = Path(directory)/name
            # Bind bytecode too: -B prevents writes, not reads of installed pyc.
            item = file_identity(p)
            entries[str(p.relative_to(root))] = [item['bytes'], item['sha256']]
    return dict(root=str(root), files=len(entries),
                bytes=sum(x[0] for x in entries.values()), tree_sha256=digest(entries))


def capture_static():
    site = Path(sysconfig.get_path('purelib')).resolve(strict=True)
    out = dict(schema='NUMERICAL_RUNTIME_STATIC_IDENTITY_V1',
               interpreter=file_identity(sys.executable), python_version=sys.version,
               prefix=str(Path(sys.prefix).resolve()), base_prefix=str(Path(sys.base_prefix).resolve()),
               site_packages=str(site), packages={}, native_files={}, startup_files={},
               import_search_paths=[str(Path(p).resolve()) for p in sys.path[1:]],
               loader_environment={key: os.environ.get(key, '') for key in NATIVE_ENV})
    cfg = Path(sys.prefix)/'pyvenv.cfg'
    if cfg.exists():
        out['pyvenv_cfg'] = file_identity(cfg)
    for module, distribution in PACKAGES.items():
        root = site/module
        if root.is_dir():
            source = tree_identity(root)
        else:
            source = file_identity(site/(module+'.py'))
        metadata = sorted(site.glob(distribution+'-*.dist-info'))
        need(len(metadata) == 1, 'Exactly one installed distribution: '+distribution)
        lines = (metadata[0]/'METADATA').read_text().splitlines()
        version = [s[9:] for s in lines if s.startswith('Version: ')]
        need(len(version) == 1, 'Unambiguous installed version')
        bundled = site/(distribution+'.libs')
        out['packages'][module] = dict(version=version[0], source=source,
                                      distribution=tree_identity(metadata[0]),
                                      bundled=tree_identity(bundled) if bundled.exists() else None)
        for folder in (root, bundled):
            if folder.is_dir():
                for p in sorted(folder.rglob('*')):
                    if p.is_file() and ('.so' in p.name):
                        item = file_identity(p)
                        out['native_files'][item['resolved']] = item['sha256']
    for p in sorted(site.glob('*.pth')):
        out['startup_files'][str(p)] = file_identity(p)
    for name in ('sitecustomize.py', 'usercustomize.py'):
        p = site/name
        if p.exists():
            out['startup_files'][str(p)] = file_identity(p)
    return out


def same_identity(expected, actual):
    need(expected == actual, 'Runtime identity drift: qualification cannot be reused')


def verify_native_files(files):
    need(isinstance(files, dict) and bool(files), 'Nonempty exact loaded native inventory')
    for name, sha256 in files.items():
        p = Path(name)
        need(p.is_absolute() and p.resolve(strict=True) == p, 'Canonical loaded native path')
        need(file_identity(p)['sha256'] == sha256, 'Loaded native runtime drift: '+name)


def loaded_native_paths():
    paths = set()
    for line in Path('/proc/self/maps').read_text().splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) == 6 and fields[5].startswith('/'):
            name = fields[5]
            need(not name.endswith(' (deleted)'), 'Deleted mapped runtime file')
            if '.so' in Path(name).name or name == str(Path(sys.executable).resolve()):
                paths.add(str(Path(name).resolve(strict=True)))
    return paths


def validate_result(result, expected):
    need(result.get('status') == 'PASS_GENERATED_BASELINE_ADAPTER_EQUIVALENCE',
         'Actual successful generated equivalence result required')
    for key, value in expected.items():
        need(type(result.get(key)) is type(value) and result[key] == value,
             'Qualification binding mismatch: '+key)
    validate_profile(result['runtime_profile'])
    need(result['qualification_limits'] == QUAL_LIMITS and
         all(type(result['qualification_limits'][k]) is int for k in QUAL_LIMITS), 'Typed result limits')
    for key in ('real_count_reads', 'actual_fits', 'HTTP', 'exit_code'):
        need(type(result.get(key)) is int and result[key] == 0, 'Typed zero required: '+key)
    for key in ('prediction_array_equal', 'selected_genes_equal', 'explained_variance_array_equal',
                'original_block_executed', 'adapter_block_executed', 'metric_replay_equal',
                'pre_PCA_normalization_equal', 'negative_checks_passed'):
        need(result.get(key) is True, 'Exact generated equivalence required: '+key)
    for key in ('generated_PCA_fits','generated_classifier_fits','SVD_calls'):
        need(type(result.get(key)) is int and result[key] == 2, 'Two complete generated paths: '+key)


def _legacy_same_owner_admit(c, go, review):
    reference = go.get('runtime_qualification')
    need(isinstance(reference, dict) and reference == review.get('runtime_qualification'),
         'GO and independent review must bind the same qualification proof')
    proof = c.read_ref(reference)
    owner = c.HERE/'qualification01'
    need(c.ref_path(reference) == owner/'QUALIFICATION_PROOF.json', 'Exact qualification proof owner')
    for key,name in (('result','RESULT.json'),('process_exit','EXIT.json'),('command','COMMAND.json')):
        need(c.ref_path(proof[key]) == owner/name, 'Exact actual qualification artifact')
    need(not (owner/'FAILED.json').exists() and not (owner/'POSTPROCESS_FAILED.json').exists(), 'Failed qualification owner')
    expected = expected_bindings(c)
    identity_ref = expected['runtime_identity']
    for key in ('runtime_policy','runtime_profile'):
        need(go.get(key) == expected[key] and review.get(key) == expected[key], 'GO/review parent profile binding')
    validate_profile(go['runtime_profile']); validate_profile(review['runtime_profile'])
    validate_result(proof, expected)
    need(review.get('runtime_identity') == identity_ref, 'Independent review runtime binding')
    result = c.read_ref(proof['result'])
    terminal = c.read_ref(proof['process_exit'])
    validate_result(result, expected)
    need(type(terminal.get('exit_code')) is int and terminal['exit_code'] == 0 and
         'error' in terminal and terminal['error'] is None and terminal.get('result') == proof['result'] and
         terminal.get('command_sha256') == proof.get('command_sha256'), 'Actual qualification EXIT0 binding')
    command = c.read_ref(proof['command'])
    need(proof['command']['sha256'] == proof['command_sha256'] and
         command.get('code_sha256') == expected['code_sha256'] and
         command.get('fixture_code_sha256') == expected['fixture_code_sha256'] and
         command.get('fixture_spec_sha256') == expected['fixture_spec_sha256'] and
         command.get('runtime_identity') == identity_ref and
         command.get('runtime_policy') == expected['runtime_policy'] and
         command.get('runtime_profile') == expected['runtime_profile'] and
         command.get('qualification_limits') == QUAL_LIMITS and
         type(command.get('compute_threads')) is int and
         command['compute_threads'] == expected['qualified_compute_threads'],
         'Predeclared actual qualification command')
    validate_profile(command['runtime_profile'])
    need(all(type(command['qualification_limits'][k]) is int for k in QUAL_LIMITS), 'Typed qualification limits')
    need(result.get('loaded_native_files') == proof.get('loaded_native_files') and
         result.get('module_paths') == proof.get('module_paths') and
         result.get('threadpool_identity') == proof.get('threadpool_identity'), 'Actual runtime observations required')
    need(result.get('go') == command.get('go') == terminal.get('go') == proof.get('go'), 'Same actual qualification GO')
    c.read_ref(proof['go'])
    import device_guard
    for key,name in (('device_identity','DEVICE_IDENTITY.json'),('device_import','DEVICE_IMPORT_COMPLETE.json')):
        need(result.get(key) == proof.get(key) and c.ref_path(result[key]) == owner/name,
             'Exact qualification device receipt')
    device = c.read_ref(result['device_identity']); imported = c.read_ref(result['device_import'])
    need(imported['device_identity'] == result['device_identity'], 'Device import receipt binding')
    device_guard.validate_evidence(device,imported,command,proof['command_sha256'])
    for key in NATIVE_ENV:
        need(not os.environ.get(key), 'Unreviewed loader environment: '+key)
    identity = c.read_ref(identity_ref)
    same_identity(identity, capture_static())
    verify_native_files(proof['loaded_native_files'])
    return proof



def admit(c, go, review):
    # Reuse the original proof under its ORIGINAL owner/code; never relabel it v5.
    import importlib.util
    reuse_ref = {'path': str(c.HERE/'QUALIFICATION_REUSE.json'),
                 'sha256': c.sha(c.HERE/'QUALIFICATION_REUSE.json')}
    need(go.get('qualification_reuse') == review.get('qualification_reuse') == reuse_ref,
         'GO/current review must bind explicit legacy qualification reuse')
    reuse = c.read_ref(reuse_ref)
    need(reuse['status'] == 'STATIC_QUALIFICATION_REUSE_NOT_NEW_GENERATED_PASS'
         and reuse['new_generated_qualification_pass'] is False
         and reuse['qualification_reexecution_authorized'] is False, 'Honest qualification provenance')
    old = c.ROOT/'indonesia_reference_transfer_adapter_v4'
    for name, expected in reuse['old_code_sha256'].items():
        need(c.sha(old/name) == expected, 'Qualified v4 source drift: '+name)
    need(c.sha(old/'BINDINGS.json') == reuse['old_bindings_sha256'], 'Qualified v4 bindings')
    for name, expected in reuse['unchanged_files'].items():
        need(c.sha(c.HERE/name) == c.sha(old/name) == expected, 'Numerical/device source changed: '+name)
    need(c.sha(c.HERE/'RUNTIME_IDENTITY.json') == c.sha(old/'RUNTIME_IDENTITY.json') ==
         reuse['old_runtime_identity_sha256'], 'Unchanged static runtime bytes')
    old_go = c.read_ref(reuse['historical_GO'])
    old_review = c.read_ref(reuse['historical_review'])
    need(old_go['implementation_review'] == reuse['historical_review']
         and old_review['blocking_findings'] == [], 'Original reviewed qualification consumer')
    for key in ('runtime_qualification','runtime_identity','runtime_policy','runtime_profile'):
        need(go.get(key) == review.get(key) == reuse[key] == old_go[key],
             'Exact original qualification/runtime binding: '+key)
    def load(name, path):
        spec = importlib.util.spec_from_file_location(name,path)
        mod = importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod
    old_core = load('_qualified_v4_core',old/'core.py')
    old_runtime = load('_qualified_v4_runtime',old/'runtime_binding.py')
    # Validates full old result/EXIT/command/device chain and fresh static/native bytes.
    return old_runtime.admit(old_core,old_go,old_review)


def verify_loaded(proof, expected, phase):
    need(phase in ('fit', 'replay'), 'Exact runtime phase')
    paths = loaded_native_paths()
    need(paths <= set(proof['loaded_native_files']), 'Unqualified mapped native library')
    verify_native_files({p: proof['loaded_native_files'][p] for p in paths})
    required = set(PACKAGES) if phase == 'fit' else {'numpy', 'pandas', 'scipy', 'h5py'}
    for name in PACKAGES:
        module = sys.modules.get(name)
        if name not in required and module is None:
            continue
        need(module is not None and getattr(module, '__file__', None), 'Required numerical module origin')
        actual = str(Path(module.__file__).resolve(strict=True))
        need(actual == proof['module_paths'].get(name), 'Unqualified Python package origin: '+name)
        source = expected['packages'][name]['source']
        root = source.get('root', source.get('resolved'))
        need(actual == root or Path(actual).is_relative_to(root), 'Shadowed numerical package: '+name)
    state = observe_profile(proof['runtime_profile'])
    need(all(pool in proof['threadpool_identity'] for pool in pool_identity(state['threadpools'])),
         'Unqualified threadpool backend/version/architecture')
    return state


if __name__ == '__main__':
    import resource
    import signal
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    resource.setrlimit(resource.RLIMIT_AS, (16*1024**3,)*2)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    signal.alarm(60)
    print(json.dumps(capture_static(), indent=2, sort_keys=True))
