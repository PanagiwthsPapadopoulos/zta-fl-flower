"""Storage safety, actual tiny dataset builds, concurrent cache use and resume recovery."""
from concurrent.futures import ThreadPoolExecutor
import copy
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch
from contextlib import redirect_stdout, redirect_stderr

import torch
import yaml
from scripts.ops import batch_runs_mps as batch
from scripts.setup.build_artifacts import build_artifacts
from scripts.simulation.run_native_mps import wait_with_storage
from src.shared.data.artifact_cache import cache_identity, prepare_cached_artifacts
from src.shared.utils.storage import GIB, require_space, reserve_bytes, storage_root
from src.shared.utils.simulation_lifecycle import atomic_json


class CacheTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.source = self.root / 'source.csv'
        self.source.write_text('feature,label\n' + ''.join(
            f'{i},{label}\n' for label in ('Normal', 'DoS_TCP') for i in range(40)))
        self.cache = self.root / 'cache'
        self.config = dict(dataset='edge_iiotset', random_seed=42, simulate_global_leakage=False,
                           apply_smote=True, test_split=.15, val_split=.15, num_fogs=1,
                           uniform_edges_per_fog=2, dataset_fraction=1., n_classes_per=2,
                           power_law_a=.4, custom_fog_topology='[]')

    def config_for(self, name, **changes):
        raw = self.root / name / 'data/raw/input.csv'
        raw.parent.mkdir(parents=True)
        raw.symlink_to(self.source)
        return {**self.config, 'dataset_path': str(raw), **changes}

    def prepare(self, config, build=build_artifacts):
        prepare_cached_artifacts(config, self.cache, build, 1)
        return Path(config['dataset_path']).parent.parent / 'artifacts'

    def test_real_builder_reuses_identical_tensors_without_copy_or_mutation(self):
        first = self.prepare(self.config_for('one'))
        snapshot = {p.name: p.read_bytes() for p in first.iterdir()}
        build = Mock(side_effect=AssertionError('must not build again'))
        second = self.prepare(self.config_for('two', run_name='other', grad_manip_ratio=.3), build)
        build.assert_not_called()
        self.assertTrue(first.is_symlink() and second.is_symlink())
        self.assertEqual(first.resolve(), second.resolve())
        self.assertEqual(snapshot, {p.name: p.read_bytes() for p in second.iterdir()})
        self.assertTrue(all(p.stat().st_mode & 0o222 == 0 for p in second.iterdir()))
        x, y, n = torch.load(next(second.glob('*_test.pt')), weights_only=True)
        self.assertEqual((x.shape, len(y), n), (torch.Size([12, 40]), 12, 15))

    def test_builder_command_uses_cache_and_normal_consumers_can_load_it(self):
        from src.shared.data.data_loader import get_dataset
        repository = Path(__file__).resolve().parents[2]
        targets = []
        for name in ('one', 'two'):
            config = self.config_for(name)
            config_dir = self.root/name/'config'; config_dir.mkdir()
            (config_dir/'training.yaml').write_text(yaml.safe_dump(config))
            env = {**os.environ, 'CONFIG_PATH':str(config_dir),
                   'ZTA_ARTIFACT_CACHE':str(self.cache), 'ZTA_MIN_FREE_GIB':'0.001'}
            result = subprocess.run([sys.executable, str(repository/'scripts/setup/build_artifacts.py')],
                                    env=env, capture_output=True, text=True, timeout=45)
            self.assertEqual(result.returncode, 0, result.stderr)
            if name == 'two':
                self.assertIn('Reusing verified dataset artifacts', result.stdout)
                self.assertNotIn('Compiling new base artifacts', result.stdout)
            targets.append((Path(config['dataset_path']).parent.parent/'artifacts').resolve())
            x, y, n = get_dataset('edge_iiotset',config['dataset_path'],15,42,split='test')
            self.assertEqual(len(y),12)
        self.assertEqual(*targets)

    def test_seed_partition_source_and_library_changes_do_not_alias(self):
        a = self.config_for('one')
        key = cache_identity(a)[0]
        for delta in ({'random_seed':123}, {'test_split':.2}, {'apply_smote':False},
                      {'uniform_edges_per_fog':3}, {'dataset_fraction':.5}):
            self.assertNotEqual(key, cache_identity({**a, **delta})[0])
        with patch('src.shared.data.artifact_cache.importlib.metadata.version', return_value='changed'):
            self.assertNotEqual(key, cache_identity(a)[0])
        self.source.write_text(self.source.read_text() + '0,Normal\n')
        self.assertNotEqual(key, cache_identity(a)[0])

    def test_corruption_is_refused_and_not_rebuilt_under_existing_consumers(self):
        first = self.prepare(self.config_for('one'))
        tensor = next(first.glob('*_test.pt')); tensor.chmod(0o644); tensor.write_bytes(b'broken')
        build = Mock()
        with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
            self.prepare(self.config_for('two'), build)
        build.assert_not_called()
        self.assertEqual(tensor.read_bytes(), b'broken')

    def test_interrupted_build_is_not_published_and_retry_can_build(self):
        def fail(config):
            artifact = Path(config['dataset_path']).parent.parent / 'artifacts'
            artifact.mkdir(); (artifact / 'partial.pt').write_bytes(b'partial')
            raise KeyboardInterrupt()
        one = self.config_for('one')
        with self.assertRaises(KeyboardInterrupt):
            self.prepare(one, fail)
        self.assertFalse(list(self.cache.glob('.building-*')))
        self.assertFalse((Path(one['dataset_path']).parent.parent / 'artifacts').exists())
        self.prepare(one)

    def test_two_consumers_publish_only_one_build(self):
        calls = []
        def build(config):
            calls.append(config)
            build_artifacts(config)
        configs = [self.config_for('one'), self.config_for('two')]
        with ThreadPoolExecutor(max_workers=2) as pool:
            paths = list(pool.map(lambda c: self.prepare(c, build), configs))
        self.assertEqual(len(calls), 1)
        self.assertEqual(paths[0].resolve(), paths[1].resolve())

    def test_low_space_prevents_cache_build_and_large_planned_write(self):
        build = Mock()
        with patch('src.shared.utils.storage.shutil.disk_usage', return_value=Mock(free=0)):
            with self.assertRaisesRegex(OSError, 'Insufficient free space'):
                self.prepare(self.config_for('one'), build)
        build.assert_not_called()
        config = self.config_for('two')
        with patch.dict(os.environ, ZTA_MIN_FREE_GIB='1'), \
             patch('src.shared.utils.storage.shutil.disk_usage', return_value=Mock(free=GIB+1)), \
             patch('scripts.setup.build_artifacts.torch.save') as save, redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                build_artifacts(config)
        save.assert_not_called()


class StorageTests(unittest.TestCase):
    def test_reserve_includes_planned_bytes_and_rejects_invalid_thresholds(self):
        for value in (0, -1, float('inf'), float('nan')):
            with self.assertRaises(ValueError): reserve_bytes(value)
        with patch('src.shared.utils.storage.shutil.disk_usage', return_value=Mock(free=12*GIB)):
            require_space('/tmp', 10*GIB, 2*GIB)
            with self.assertRaises(OSError): require_space('/tmp', 10*GIB, 3*GIB)

    def test_missing_destination_and_unmounted_external_disk_fail_closed(self):
        with self.assertRaises(ValueError): storage_root('/does/not/exist/zta')
        with patch.object(Path, 'is_mount', return_value=False):
            with self.assertRaisesRegex(OSError, 'unavailable'):
                require_space('/Volumes/disconnected/zta/runtime', 1)

    def test_native_wait_detects_low_disk_before_waiting(self):
        process = Mock(); process.poll.return_value = None
        with patch('scripts.simulation.run_native_mps.require_space', side_effect=OSError('disk low')):
            with self.assertRaisesRegex(OSError, 'disk low'):
                wait_with_storage(process, Path('/tmp'), 10, 2)
        process.wait.assert_not_called()


class ResumeStorageTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name); self.session = self.root/'archive'; self.session.mkdir()
        self.external = self.root/'external'; self.external.mkdir()
        self.old = self.root/'native_old_abc123'; self.old.mkdir()
        (self.old/'compose.yaml').write_text(yaml.safe_dump({'name':'zta-mps-abc123','services':{}}))
        self.state = {'version':1,'runtime':'native-mps','settings':{'workers':4,'smoke_test':False},
                      'runs':[{'name':'done','status':'SUCCESS','run_dir':'/old/success'},
                              {'name':'failed','status':'FAILED','run_dir':str(self.old),'configs':{}},
                              {'name':'next','status':'PENDING','configs':{}}]}
        atomic_json(self.session/'batch.json',self.state)

    def test_resume_storage_override_preserves_success_and_frozen_workers(self):
        atomic_json(self.old/'native_status.json', {'status':'FAILED','cleanup_errors':[]})
        with patch.object(batch,'ROOT',self.root), patch.object(batch,'execute',return_value=0) as execute:
            self.assertEqual(batch.main(['--resume',str(self.session),'--retry-failed',
                                         '--storage-root',str(self.external)]),0)
        state = execute.call_args.args[2]
        self.assertEqual([r['status'] for r in state['runs']], ['SUCCESS','PENDING','PENDING'])
        self.assertEqual(state['runs'][0]['run_dir'], '/old/success')
        self.assertEqual(state['settings']['workers'],4)
        self.assertEqual(state['settings']['storage_root'],str(self.external.resolve()))
        with patch.object(batch,'ROOT',self.root), patch.object(batch,'execute',return_value=0) as execute:
            self.assertEqual(batch.main(['--resume',str(self.session)]),0)
        self.assertEqual(execute.call_args.args[2]['settings']['storage_root'],str(self.external.resolve()))

    def test_recovery_requires_no_live_processes_and_verified_container_removal(self):
        result = subprocess.CompletedProcess([],0,stdout='123 flower-superlink --simulation')
        with patch.object(batch.subprocess,'run',return_value=result) as run:
            with self.assertRaisesRegex(batch.BatchError,'active training'):
                batch.recover_cleanup(self.session,self.state)
        self.assertEqual(run.call_count,1)
        self.assertFalse((self.old/'native_status.json').exists())
        with patch.object(batch.subprocess,'run',side_effect=[
                subprocess.CompletedProcess([],0,stdout=''), subprocess.CompletedProcess([],0),
                subprocess.CompletedProcess([],0,stdout='container-id')]):
            with self.assertRaisesRegex(batch.BatchError,'Containers still exist'):
                batch.recover_cleanup(self.session,self.state)
        self.assertFalse((self.old/'native_status.json').exists())
        with patch.object(batch.subprocess,'run',side_effect=[
                subprocess.CompletedProcess([],0,stdout=''), subprocess.CompletedProcess([],0),
                subprocess.CompletedProcess([],0,stdout='')]) as run:
            batch.recover_cleanup(self.session,self.state)
        status = json.loads((self.old/'native_status.json').read_text())
        self.assertEqual(status['status'],'FAILED'); self.assertEqual(status['cleanup_errors'],[])
        self.assertIn('zta-mps-abc123',run.call_args_list[1].args[0])
        restored = batch.resume_state(self.session,True)
        self.assertEqual(restored['runs'][1]['previous_attempts'][0]['status'],'FAILED')

    def test_insufficient_disk_does_not_change_batch_or_start_recovery(self):
        before=(self.session/'batch.json').read_bytes()
        with patch.object(batch,'check_storage',side_effect=OSError('disk low')), \
             patch.object(batch,'recover_cleanup') as recover, patch.object(batch,'execute') as execute:
            self.assertEqual(batch.main(['--resume',str(self.session),'--recover-cleanup']),2)
        self.assertEqual(before,(self.session/'batch.json').read_bytes())
        recover.assert_not_called(); execute.assert_not_called()

    def test_external_attempt_paths_and_between_run_space_stop(self):
        state = copy.deepcopy(self.state)
        state['runs'] = state['runs'][1:]
        for entry in state['runs']:
            entry['status'] = 'PENDING'
        def success(root, folder, entry, settings, cancelled, update):
            self.assertTrue(Path(entry['run_dir']).is_relative_to(self.external/'runtime/native-mps'))
            return 'SUCCESS', 'fixture complete'
        with patch.object(batch,'check_storage',side_effect=[self.external,OSError('disk low')]), \
             patch.object(batch,'run_one',side_effect=success) as run:
            with self.assertRaisesRegex(OSError,'disk low'):
                batch.execute(self.root,self.session,state)
        run.assert_called_once()
        self.assertEqual([e['status'] for e in state['runs']],['SUCCESS','PENDING'])

    def test_supervisor_disk_stop_cleans_up_and_marks_retryable(self):
        run=self.root/'run'; atomic_json(run/'native_status.json',{'status':'FAILED','cleanup_errors':[]})
        child=Mock(returncode=1); child.poll.return_value=None
        settings={'workers':1,'tpm_image':'test','smoke_test':False,'run_timeout':30,'shutdown_timeout':3}
        with patch.object(batch.subprocess,'Popen',return_value=child), \
             patch.object(batch,'check_storage',side_effect=OSError('disk low')), \
             patch.object(batch,'stop_launcher') as stop:
            status,reason=batch.run_one(self.root,self.root/'attempt',{'run_dir':str(run),'configs':{}},
                                       settings,lambda:False,Mock())
        self.assertEqual(status,'DISK_FULL'); self.assertIn('disk low',reason)
        self.assertIn(status,batch.RETRYABLE);stop.assert_called_once_with(child,3)


if __name__ == '__main__':
    unittest.main()
