"""CPU tests for policy selection. Never download data or start the simulator."""
import hashlib
import io
import json
import os
import shlex
import sys
import unittest
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from evaluation import run
from evaluation.hb_eval import assets


class PolicySelection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tasks = run.load_tasks()
        cls.g1 = [s for s in cls.tasks.values() if s['robot'] == 'g1']

    def setUp(self):
        self.enterContext(patch.dict(os.environ, HB_OFFLINE='0', HB_PREVIEW_FIRST_FRAME=''))
        self.release = self.enterContext(patch.object(assets, 'install_release', return_value={}))
        self.sources = self.enterContext(patch.object(assets, 'install', return_value={}))
        self.enterContext(patch('socket.getaddrinfo', side_effect=AssertionError('Unexpected DNS')))
        self.enterContext(patch('socket.socket.connect', side_effect=AssertionError('Unexpected connection')))

    def cli(self, *argv):
        stream = io.StringIO()
        with patch.object(sys, 'argv', ['run.py', *argv]), patch.object(run, 'load_tasks', return_value=self.tasks), \
                redirect_stdout(stream), redirect_stderr(stream):
            try:
                status = run.main()
            except SystemExit as e:
                status = e.code
        return status, stream.getvalue()

    def test_all_g1_require_policy_before_launch(self):
        self.assertEqual(len(self.g1), 22)
        with patch('evaluation.hb_eval.assets.install') as install, patch.object(run, 'check_network') as probe:
            for spec in self.g1:
                self.assertNotIn('default_policy', spec)
                with self.subTest(task=spec['id']):
                    status, msg = self.cli('--task', spec['id'], '--category', 'plain')
                    self.assertEqual(status, 2)
                    self.assertIn('--policy Family/checkpoint', msg)
            self.assertEqual(self.cli('--all', '--robot', 'g1', '--dry-run')[0], 2)
            install.assert_not_called()
            probe.assert_not_called()

    def test_metadata_and_asset_only(self):
        self.assertEqual(self.cli('--list')[0], 0)
        with TemporaryDirectory() as folder:
            self.assertEqual(self.cli('--summary', '--results', folder)[0], 0)
        with patch('evaluation.hb_eval.assets.install', return_value={}) as install:
            for flag in ('--fetch', '--check'):
                status, _ = self.cli('--robot', 'g1', '--all', flag, '--from-sources')
                self.assertEqual(status, 0)
                groups = [name for call in install.call_args_list for name in call.args[0]]
                self.assertSetEqual(set(groups), {g for s in self.g1 for g in s['assets']})
                self.assertEqual(len(groups), len(set(groups)))
                for call in install.call_args_list:
                    self.assertFalse(any(g.startswith('ckpt:') for g in call.args[0]))
                install.reset_mock()
            status, _ = self.cli('--task', 'a20', '--policy', 'ACT/a20_b512_s4000', '--fetch')
            self.assertEqual(status, 0)
            self.assertIn('ckpt:ACT/a20_b512_s4000', install.call_args.args[0])

    def test_release_and_interface_alias(self):
        status, msg = self.cli('--robot', 'g1', '--all', '--check')
        self.assertEqual(status, 0, msg)
        self.assertEqual({c.args[0] for c in self.release.call_args_list}, {s['id'] for s in self.g1})
        self.assertTrue(all(c.kwargs['check_only'] for c in self.release.call_args_list))
        self.sources.assert_not_called()
        args = ('--task', 'b5', '--policy', 'ACT/interface_check')
        self.assertEqual(self.cli(*args, '--fetch')[0], 0)
        self.assertEqual(self.sources.call_args.args[0], ['ckpt:ACT/b1v2_b512_s4000'])
        self.assertEqual(self.cli(*args)[0], 2)
        with patch.object(run.subprocess, 'run') as proc:
            proc.return_value.returncode = 0
            status, msg = self.cli('--task', 'a8', '--policy', 'ACT/interface_check',
                                   '--category', 'plain', '--dry-run', '--n', '1')
            self.assertEqual(status, 0, msg)
            self.assertIn('ACT/interface_check', msg)

    def test_prepare_all_categories_without_a_rollout(self):
        with patch.object(run.subprocess, 'run') as proc, patch.object(run, 'check_network') as probe:
            proc.return_value.returncode = 0
            status, msg = self.cli('--task', 'b5', '--category', 'plain', '--prepare')
            self.assertEqual(status, 0, msg)
            self.assertEqual(proc.call_count, len(self.tasks['b5']['prepare']))
            self.assertTrue(all('eval_queue.py' not in str(call.args[0]) for call in proc.call_args_list))
            probe.assert_not_called()
            proc.side_effect = OSError('missing interpreter')
            status, msg = self.cli('--task', 'a11', '--prepare')
            self.assertEqual(status, 1)
            self.assertIn('cannot start preparation', msg)

    def test_retired_aliases_stop_before_installation(self):
        for task, policy in [('a8', 'ACT/g1_diagnostic_a12'), ('b5', 'ACT/g1_diagnostic_a20')]:
            status, msg = self.cli('--task', task, '--policy', policy, '--fetch')
            self.assertEqual(status, 2)
            self.assertIn('ACT/interface_check', msg)
        self.release.assert_not_called()
        self.sources.assert_not_called()

    def test_fixed_budget_rejected_before_any_task_launches(self):
        with patch.object(run, 'check_network') as probe, patch.object(run.subprocess, 'run') as proc:
            for task, category, seconds in (
                    ('a10', 'plain', '1'), ('a11', 'A', '1'), ('a12', 'plain', '1'),
                    ('b5', 'plain', '1'), ('a20', 'plain', '1'), ('a20', 'E', '1'),
                    ('a2', 'plain', '.001'),
                    ('c6', 'B', '1.25'), ('b8', 'plain', '.001')):
                with self.subTest(task=task):
                    status, msg = self.cli('--task', 'a5', '--task', task, '--policy', 'M/demo',
                                           '--category', category, '--budget-s', seconds)
                    self.assertEqual(status, 2, msg)
                    self.assertIn(task, msg)
                    self.assertIn('--budget-s', msg.split('error:')[-1])
            probe.assert_not_called()
            proc.assert_not_called()
            self.release.assert_not_called()
            self.sources.assert_not_called()

    def test_queue_budget_reaches_plain_and_generalization_once(self):
        with patch.object(run, 'seeds_for', return_value=[123]), patch.object(run.subprocess, 'run') as proc:
            proc.return_value.returncode = 0
            for task in ('a8', 'b6', 'b7a', 'b7b', 'b8'):
                for category in ('plain', 'A'):
                    with self.subTest(task=task, category=category):
                        args = ('--task', task, '--policy', 'M/demo', '--category', category, '--n', '1', '--dry-run')
                        status, msg = self.cli(*args, '--budget-s', '1.25')
                        self.assertEqual(status, 0, msg)
                        cmd = proc.call_args.args[0]
                        runner = shlex.split(cmd[cmd.index('--runner') + 1])
                        self.assertEqual(runner.count('--budget-s'), 1)
                        self.assertEqual(runner[runner.index('--budget-s') + 1], '1.25')
                        status, msg = self.cli(*args)
                        self.assertEqual(status, 0, msg)
                        cmd = proc.call_args.args[0]
                        key = 'plain' if category == 'plain' else 'generalization'
                        self.assertEqual(cmd[cmd.index('--runner') + 1], self.tasks[task]['runner'][key])

    def test_offline_checks_pinned_release_and_prebuilt_inputs(self):
        with patch('evaluation.offline_prepare.prepare') as local, patch.object(run.subprocess, 'run') as proc:
            status, msg = self.cli('--robot', 'g1', '--all', '--offline', '--check')
            self.assertEqual(status, 0, msg)
            expected = {spec['id'] for spec in self.g1 if spec.get('prepare')}
            self.assertEqual({c.args[0] for c in local.call_args_list}, expected)
            self.assertTrue(all(c.kwargs['check_only'] for c in local.call_args_list))
            calls = self.release.call_args_list
            self.assertEqual({c.args[0] for c in calls}, {spec['id'] for spec in self.g1})
            self.assertTrue(all(c.kwargs['check_only'] and c.kwargs['offline'] for c in calls))
            self.assertEqual(len({id(c.kwargs['verified_paths']) for c in calls}), 1)
            self.sources.assert_not_called()
            proc.assert_not_called()
            local.side_effect = FileNotFoundError('missing input')
            self.assertEqual(self.cli('--task', 'a2', '--check')[0], 1)

    def test_offline_preparation_checks_weights_separately(self):
        with patch('evaluation.offline_prepare.prepare') as local, patch.object(run.subprocess, 'run') as proc:
            args = ('--task', 'a8', '--offline', '--prepare', '--policy', 'ACT/interface_check')
            status, msg = self.cli(*args)
            self.assertEqual(status, 0, msg)
            self.assertTrue(self.release.call_args.kwargs['check_only'])
            self.assertTrue(self.release.call_args.kwargs['offline'])
            self.assertEqual(self.sources.call_args.args[0], ['ckpt:ACT/b1v2_b512_s4000'])
            self.assertTrue(self.sources.call_args.kwargs['check_only'])
            self.assertTrue(self.sources.call_args.kwargs['offline'])
            local.assert_called_once_with('a8', check_only=False)
            proc.assert_not_called()
            self.release.side_effect = FileNotFoundError('missing release archive')
            self.assertEqual(self.cli(*args)[0], 1)
            self.sources.assert_called_once()

    def test_legacy_offline_check_uses_source_groups(self):
        with patch('evaluation.offline_prepare.prepare') as local:
            status, msg = self.cli('--task', 'a8', '--check', '--offline', '--from-sources')
            self.assertEqual(status, 0, msg)
            self.release.assert_not_called()
            self.assertEqual(self.sources.call_args.args[0], self.tasks['a8']['assets'])
            self.assertTrue(self.sources.call_args.kwargs['check_only'])
            self.assertTrue(self.sources.call_args.kwargs['offline'])
            local.assert_called_once_with('a8', check_only=True)

    def test_dry_runs(self):
        for task in ('a1', 'a4', 'a8', 'a9', 'a30', 'a10'):
            with TemporaryDirectory() as folder, patch.object(run.subprocess, 'run') as proc:
                proc.return_value.returncode = 0
                status, text = self.cli('--task', task, '--out', folder, '--policy', 'MyPolicy/demo',
                                        '--dry-run', '--category', 'plain', '--n', '1')
                self.assertEqual(status, 0)
                if task == 'a8':
                    self.assertFalse((Path(folder) / 'runs.txt').exists())
                self.assertIn('MyPolicy/demo', text)
                self.assertNotIn('skipped', text)

    def test_invalid_names_and_alias(self):
        for value in ('', 'ACT', 'X/..', '../a', '/absolute', 'a/b/c', 'x/a b', 'x/model;'):
            self.assertEqual(self.cli('--task', 'a20', '--policy', value, '--dry-run')[0], 2)
        self.assertEqual(self.cli('--task', 'a10', '--policy', 'ode', '--category', 'plain',
                                  '--dry-run')[0], 0)

    def test_map_covers_every_selected_task(self):
        with TemporaryDirectory() as folder, patch('evaluation.hb_eval.assets.install') as install:
            p = Path(folder) / 'models.json'
            args = ('--task', 'a4', '--task', 'a9', '--policy-map', str(p), '--category', 'plain')
            for obj in ({'a4': 'M/a'}, {'a4': 'M/a', 'a9': None}, {'a4': 'M/a', 'a9': 'M/b', 'typo': 'M/c'}):
                p.write_text(json.dumps(obj))
                self.assertEqual(self.cli(*args)[0], 2)
            install.assert_not_called()
            p.write_text(json.dumps({'a4': 'M/a', 'a9': 'M/b'}))
            status, out = self.cli(*args, '--dry-run')
            self.assertEqual(status, 0)
            self.assertIn('--policy M/a', out)
            self.assertIn('--policy M/b', out)
            self.assertEqual(self.cli(*args, '--policy', 'M/b')[0], 2)

    def test_isolation_before_assets(self):
        with TemporaryDirectory() as output, patch.object(run, 'check_network', return_value=False) as network, \
                patch('evaluation.hb_eval.assets.install') as install:
            status, text = self.cli('--task', 'a11', '--task', 'a12', '--task', 'b5', '--policy', 'Example/model', '--results', output)
            self.assertEqual(status, 1)
            self.assertEqual(text.count('blocked by network isolation'), 3)
            network.assert_called_once()
            install.assert_not_called()

    def test_b5_reference_matches_release_and_rejects_corruption(self):
        lock = assets.load_lock()
        ref = json.loads((run.ROOT / 'configs/examples/b5_policy_evaluation/inputs.json').read_text())['checkpoint']
        files = {Path(lock['files'][k]['local']).name: lock['files'][k]['sha256']
                 for k in lock['groups']['ckpt:' + ref['policy']]}
        self.assertEqual({name: files[name] for name in ref['sha256']}, ref['sha256'])
        with TemporaryDirectory() as folder, patch('policy_client.resolve_policy',
                return_value={'checkpoint_path': folder}) as resolve:
            run.check_b5_reference('Example/model')
            resolve.assert_not_called()
            for name in ('model.pt', 'config.json', 'protocol.json'):
                (Path(folder) / name).write_bytes(b'different')
            with self.assertRaisesRegex(ValueError, 'differ from B5 inputs.json'):
                run.check_b5_reference('ACT/b5_b512_s4000')

    def test_custom_inputs_before_rollout(self):
        with TemporaryDirectory() as folder, patch('evaluation.hb_eval.assets.install', return_value={}):
            cfg = dict(python=sys.executable, checkpoint_path=folder, action_space='sonic_dfx6')
            with patch('policy_client.resolve_policy', return_value=cfg):
                for task in ('a11', 'a12'):
                    status, msg = self.cli('--task', task, '--policy', 'Custom/release', '--check')
                    self.assertEqual(status, 1)
                    self.assertIn('model.pt', msg)
                (Path(folder) / 'model.pt').write_bytes(b'placeholder')
                self.assertEqual(self.cli('--task', 'a11', '--policy', 'Custom/release', '--check')[0], 0)
                status, msg = self.cli('--task', 'a26', '--policy', 'Custom/release', '--check')
                self.assertEqual(status, 2)
                self.assertIn('not in the public G1 suite', msg)


class ReleaseValidation(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.files = {}
        for name in ('archive', 'shared', 'left', 'right'):
            data = name.encode()
            (self.root / name).write_bytes(data)
            self.files[name] = dict(size_bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
        lock = dict(repository=dict(revision='12345678'), files=self.files,
                    tasks=dict(runtime_g1=['archive'], a=['left', 'shared'], b=['right', 'shared']))
        self.enterContext(patch.object(assets, 'release_lock', return_value=lock))
        self.enterContext(patch.dict(sys.modules, {'huggingface_hub': None}))
        self.enterContext(patch('infra.assets.install_runtime_assets.load_manifest', return_value={}))
        self.runtime = self.enterContext(patch('infra.assets.install_runtime_assets.install', return_value={}))

    def test_shared_runtime_and_files_are_verified_once(self):
        for offline in (True, False):
            verified = set()
            self.runtime.reset_mock()
            with patch.object(assets, 'install_release_file', wraps=assets.install_release_file) as check:
                for task in ('a', 'b', 'a'):
                    assets.install_release(task, root=self.root, offline=offline, check_only=offline,
                                           verified_paths=verified)
                self.assertCountEqual([call.args[0] for call in check.call_args_list], self.files.keys())
                self.assertEqual(verified, set(self.files))
                self.runtime.assert_called_once_with({}, self.root, check_only=offline, offline=True)

    def test_failed_checks_do_not_cache_files(self):
        verified = set()
        self.runtime.side_effect = ValueError('runtime incomplete')
        with self.assertRaisesRegex(ValueError, 'runtime incomplete'):
            assets.install_release('a', root=self.root, check_only=True, verified_paths=verified)
        self.assertFalse(verified)
        self.runtime.side_effect = None
        assets.install_release('a', root=self.root, check_only=True, verified_paths=verified)
        (self.root / 'right').write_bytes(b'wrong')
        with self.assertRaisesRegex(ValueError, 'differs from the release lock'):
            assets.install_release('b', root=self.root, check_only=True, verified_paths=verified)
        self.assertEqual(verified, {'archive', 'shared', 'left'})
        self.assertEqual(self.runtime.call_count, 2)

    def test_local_checkpoint_checks_need_no_hub_client(self):
        files = {'left': dict(self.files['left'], local='left')}
        lock = dict(files=files, groups={'checkpoint': ['left']})
        with patch.object(assets, 'load_lock', return_value=lock):
            result = assets.install(['checkpoint'], root=self.root, offline=True, check_only=True)
            self.assertEqual(result['other_files'], 1)


if __name__ == '__main__':
    unittest.main()
