"""Serial raw-count baselines, gated on a bound external identity decision."""
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_new(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')


def main():
    authorization = ROOT / 'AUTHORIZED_EXECUTION.json'
    auth = json.loads(authorization.read_text())
    gate_path = Path(auth['external_identity_gate_path'])
    if sha(gate_path) != auth['external_identity_gate_sha256']:
        raise ValueError('External identity gate changed')
    gate = json.loads(gate_path.read_text())
    if gate.get('status') != 'PASS_FOR_RAW_COUNT_BASELINE':
        raise ValueError('External identity diagnostics have not passed')
    for item in gate['evidence']:
        if sha(item['path']) != item['sha256']:
            raise ValueError('Identity evidence changed')
    tests = json.loads((ROOT / 'UNIT_TEST_RECEIPT.json').read_text())
    if tests['status'] != 'PASS':
        raise ValueError('Unit tests not passing')
    for name in ['run_transfer.py', 'independent_verify.py', 'prepare_panels.py', 'reference_design.py']:
        if sha(ROOT / name) != tests['code_sha256'][name]:
            raise ValueError('Untested code version: ' + name)
    logs = ROOT / 'execution_logs'
    logs.mkdir(exist_ok=False)
    write_new(logs / 'STARTED.json', {'time': datetime.now(timezone.utc).isoformat(),
        'authorization_sha256': sha(authorization), 'batch_script_sha256': sha(Path(__file__)),
        'planned_pairs': 12, 'planned_fits': 24, 'encoder_training': False})
    env = dict(os.environ)
    for key in ['OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
        env[key] = '4'
    results = []
    try:
        for resolution in ['exact', 'coarse']:
            for panel in ['native', 'matched']:
                for budget in [3000, 6000, 12000]:
                    label = f'{resolution}_{panel}_{budget}'
                    command = [sys.executable, '-B', str(ROOT / 'run_transfer.py'),
                        '--authorization', str(authorization), '--resolution', resolution,
                        '--panel', panel, '--budget', str(budget)]
                    with (logs / (label + '.log')).open('x') as stream:
                        subprocess.run(command, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
                    folder = ROOT / 'results' / label
                    with (logs / (label + '_replay.log')).open('x') as stream:
                        subprocess.run([sys.executable, '-B', str(ROOT / 'independent_verify.py'),
                            'replay', '--result', str(folder)], env=env, stdout=stream,
                            stderr=subprocess.STDOUT, check=True)
                    results.append({'pair': label, 'complete_sha256': sha(folder / 'COMPLETE.json'),
                        'replay_sha256': sha(folder / 'INDEPENDENT_REPLAY.json')})
                    print('REPLAYED', label, flush=True)
        write_new(ROOT / 'BASELINE_BATCH_COMPLETE.json', {'time': datetime.now(timezone.utc).isoformat(),
            'authorization_sha256': sha(authorization), 'pairs': results,
            'status': 'EXECUTED_AND_NUMERICALLY_REPLAYED', 'scientific_closure': False})
    except Exception:
        import traceback
        write_new(logs / 'FAILED.json', {'time': datetime.now(timezone.utc).isoformat(),
            'traceback': traceback.format_exc(), 'completed_pairs': results,
            'retry_policy': 'Preserve all artifacts. No automatic retry, scope change or overwrite.'})
        raise


if __name__ == '__main__':
    main()
