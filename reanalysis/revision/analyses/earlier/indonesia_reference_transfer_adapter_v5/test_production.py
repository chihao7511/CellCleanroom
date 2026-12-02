"""Non-numeric source, stat and namespace regressions only."""
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'indonesia_reference_transfer_adapter_v4'
sys.path.insert(0,str(HERE))
import core
import runtime_binding
import host_launch


def legacy_device_case():
    spec=importlib.util.spec_from_file_location('proven_device_tests',OLD/'test_device.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    module.HERE=HERE
    case=module.DeviceTests();case.setUp();return case


class Production(unittest.TestCase):
    def test_numeric_and_device_bytes_unchanged(self):
        reuse=json.loads((HERE/'QUALIFICATION_REUSE.json').read_text())
        for n,h in reuse['unchanged_files'].items():
            self.assertEqual((HERE/n).read_bytes(),(OLD/n).read_bytes(),n)
            self.assertEqual(hashlib.sha256((HERE/n).read_bytes()).hexdigest(),h,n)
        self.assertEqual((HERE/'RUNTIME_IDENTITY.json').read_bytes(),(OLD/'RUNTIME_IDENTITY.json').read_bytes())
        self.assertFalse(reuse['new_generated_qualification_pass'])

    def test_old_guard_red_new_namespace_green(self):
        case=legacy_device_case()
        case.test_original_guard_rejects_observed_namespace_projection()
        case.test_namespace_directory_owner_without_device_identity_relaxation()

    def test_mutated_device_and_namespace_rejected(self):
        legacy_device_case().test_negative_device_and_namespace_identity()

    def test_open_fstat_and_close_guards(self):
        legacy_device_case().test_safe_open_checks_before_fd_after_and_closes_mismatch()

    def test_fixed_namespace_and_production_wiring(self):
        cmd=host_launch.command('fit',Path('authority/GO.json'),'a'*64)
        self.assertEqual(cmd[cmd.index('--dev'):cmd.index('--dev')+5],['--dev','/dev','--ro-bind','/dev/null','/dev/null'])
        self.assertIn('--unshare-net',cmd);self.assertIn('--unshare-pid',cmd)
        self.assertIn('--proc',cmd)
        with self.assertRaises(ValueError):host_launch.command('qualify',Path('x'),'a'*64)
        with self.assertRaises(ValueError):host_launch.command('fit',Path('../x'),'a'*64)
        text=(HERE/'runner.py').read_text()
        self.assertNotIn('guard_runtime.import_guard(output)',text)
        self.assertIn('device_guard.guard_class()(output,host)',text)
        self.assertIn('guard.install()',text)
        self.assertIn("Path('/proc/self').resolve()",text)
        self.assertIn("'HOST_ADMISSION.json'",text)
        self.assertIn('pass_fds=(fd,)',text)

    def test_reuse_requires_current_GO_and_review_binding(self):
        with self.assertRaisesRegex(ValueError,'explicit legacy'):
            runtime_binding.admit(core,{}, {})

    def test_reuse_rejects_changed_numeric_bytes_before_runtime(self):
        ref={'path':str(HERE/'QUALIFICATION_REUSE.json'),'sha256':core.sha(HERE/'QUALIFICATION_REUSE.json')}
        fake=SimpleNamespace(HERE=HERE,ROOT=HERE.parent,read_ref=core.read_ref,
            sha=lambda p:'0'*64 if p==HERE/'baseline.py' else core.sha(p))
        with self.assertRaisesRegex(ValueError,'Numerical/device source changed'):
            runtime_binding.admit(fake,{'qualification_reuse':ref},{'qualification_reuse':ref})

    def test_no_numerical_operations_and_no_stale_owner(self):
        for name in ('core.py','runner.py','runtime_binding.py','host_launch.py'):
            compile((HERE/name).read_text(),name,'exec')
        text=(HERE/'host_launch.py').read_text()
        self.assertNotIn('qualify.py',text)
        self.assertNotIn('import numpy',text)
        self.assertIn('indonesia_reference_transfer_adapter_v5',text)
        self.assertIn('device_guard.snapshot()==',text)
        self.assertIn('supervisor.run_child(',text)
        self.assertFalse((HERE/'fit01').exists())
        self.assertFalse((HERE/'qualification01').exists())


if __name__=='__main__':unittest.main()
