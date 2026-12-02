"""Capture current synthetic unit-test execution and exact code identities."""
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

root = Path(__file__).resolve().parent
receipt = root / 'UNIT_TEST_RECEIPT.json'
if receipt.exists():
    raise FileExistsError(receipt)
env = dict(os.environ)
for name in ['OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
    env[name] = '1'
command = [sys.executable, '-B', '-m', 'unittest', 'discover', '-s', str(root), '-p', 'test_*.py', '-v']
result = subprocess.run(command, env=env, text=True, capture_output=True, timeout=120)
log = result.stdout + result.stderr
(root / 'unit_tests.log').write_text(log)
receipt.write_text(json.dumps({'status': 'PASS' if result.returncode == 0 else 'FAIL',
    'executed_at': datetime.now(timezone.utc).isoformat(), 'command': command,
    'exit_code': result.returncode, 'synthetic_only': True, 'actual_model_fit_run': False,
    'code_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in root.glob('*.py')},
    'log_sha256': hashlib.sha256(log.encode()).hexdigest()}, indent=2) + '\n')
print(log)
raise SystemExit(result.returncode)
