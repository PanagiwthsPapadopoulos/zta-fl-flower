"""Regressions for macOS fork crashes, detached workers and repeated shutdown signals."""
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from src.shared.security import tpm_transport
from src.shared.utils import native_processes

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('launcher_execution', ROOT/'scripts/simulation/run_native_mps.py')
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)


class NativeExecutionTests(unittest.TestCase):
    @unittest.skipUnless(sys.platform == 'darwin', 'macOS spawn regression')
    def test_tpm_command_uses_spawn_without_fork(self):
        # Execute a stand-in CLI through the real subprocess implementation.
        with tempfile.TemporaryDirectory() as folder:
            cli = Path(folder)/'docker'
            cli.write_text('#!/bin/sh\ncat >/dev/null\nprintf \'{"result":true}\\n\'\n')
            cli.chmod(0o700)
            with patch.dict(os.environ, ZTA_TPM_CONTAINER_PREFIX='test-'), \
                 patch.object(tpm_transport.shutil, 'which', return_value=str(cli)), \
                 patch('subprocess._fork_exec', side_effect=AssertionError('unsafe fork')):
                self.assertTrue(tpm_transport.request_tpm('verify', 'edge_1_1', token={}, expected_nonce='nonce'))

    def test_rejected_quote_reason_is_visible_and_redacted(self):
        result = subprocess.CompletedProcess([], 0, stdout='{"result":false}', stderr='FRESHNESS CHECK FAILED nonce-secret')
        with patch.dict(os.environ, ZTA_TPM_CONTAINER_PREFIX='test-'), \
             patch.object(tpm_transport.subprocess, 'run', return_value=result), \
             self.assertLogs('src.shared.security.tpm_transport', level='WARNING') as logs:
            self.assertFalse(tpm_transport.request_tpm('verify', 'edge_1_1', expected_nonce='nonce-secret'))
        self.assertIn('FRESHNESS CHECK FAILED', logs.output[0])
        self.assertNotIn('nonce-secret', logs.output[0])

    def test_repeat_signals_cannot_interrupt_cleanup_status(self):
        with tempfile.TemporaryDirectory() as folder:
            def stop(_):
                os.kill(os.getpid(), signal.SIGTERM)
                os.kill(os.getpid(), signal.SIGINT)
            previous = signal.getsignal(signal.SIGTERM)
            with patch.object(launcher, 'stop_process', side_effect=stop), \
                 patch.object(launcher.subprocess, 'run', return_value=subprocess.CompletedProcess([],0)):
                self.assertTrue(launcher.cleanup_run([object()], ['docker'], Path(folder), {'status':'FAILED'}))
            self.assertEqual(signal.getsignal(signal.SIGTERM), previous)
            self.assertEqual(json.loads((Path(folder)/'native_status.json').read_text())['cleanup_errors'], [])

    def test_unconfirmed_workers_keep_tpm_containers(self):
        with tempfile.TemporaryDirectory() as folder, \
             patch.object(native_processes, 'stop_run_processes', side_effect=RuntimeError('worker alive')), \
             patch.object(launcher.subprocess, 'run', return_value=subprocess.CompletedProcess([],0)) as run:
            self.assertFalse(launcher.cleanup_run([], ['docker'], Path(folder), {'status':'FAILED','ray_logs':'/tmp/test-ray'}))
            self.assertFalse(any(c.args[0][-1]=='down' for c in run.call_args_list))

    def test_detached_worker_stopped_without_touching_other_run(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = str(Path(folder).resolve())
            env = dict(os.environ, ZTA_NATIVE_MPS='1', PROJECT_ROOT=folder)
            env.pop('PYTHONPATH',None)
            # Parent exits before cleanup; child starts an independent session.
            code = "import subprocess,sys; p=subprocess.Popen([sys.executable,'-c','import time; time.sleep(120)'],start_new_session=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL); print(p.pid)"
            pid = int(subprocess.check_output([sys.executable,'-c',code],env=env,text=True))
            other = subprocess.Popen([sys.executable,'-c','import time; time.sleep(120)'],env={**env,'PROJECT_ROOT':folder+'-other'})
            try:
                self.assertIn(pid, [p.pid for p in native_processes.run_processes(folder,folder+'/ray')])
                native_processes.stop_run_processes(folder,folder+'/ray')
                self.assertFalse(native_processes.run_processes(folder,folder+'/ray'))
                self.assertIsNone(other.poll())
            finally:
                from ray._private.services import psutil
                try:
                    p=psutil.Process(pid)
                    if p.environ().get('PROJECT_ROOT')==folder:p.kill()
                except psutil.NoSuchProcess:
                    pass
                other.terminate();other.wait(timeout=10)


if __name__ == '__main__':
    unittest.main()
