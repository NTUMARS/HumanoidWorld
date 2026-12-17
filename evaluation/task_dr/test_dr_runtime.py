"""CPU-only regression tests for the two persistent DR runners."""
from contextlib import nullcontext
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from evaluation.a10_dr import dr_fast as a10
from evaluation.task_dr import dr_fast as dr


class DrRuntime(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / ('long checkout ' * 7 + 'test')
        self.root.mkdir()
        self.enterContext(patch.dict(os.environ, HB_PREVIEW_FIRST_FRAME='', HB_DR_GPUS='0'))
        self.enterContext(patch.object(dr, 'log'))
        self.enterContext(patch.object(a10, 'log'))

    def test_private_servers_in_long_checkout(self):
        def ready(command, **kwargs):
            directory = Path(command[command.index('--serve-dir') + 1])
            (directory/'policy.sock').touch()
            (directory/'policy_server.json').write_text('{}')
            proc = MagicMock()
            proc.poll.return_value = None
            return proc

        servers = self.root/'servers'
        args = ('ACT_test', 'ACT/test', 'pickup', 0, servers)
        with patch.object(dr.subprocess, 'Popen', side_effect=ready), patch.object(dr, '_stop_group') as stop:
            with dr.policy_server(*args) as first:
                with dr.policy_server(*args) as second:
                    self.assertNotEqual(first, second)
                    for path in (first, second):
                        self.assertLess(len(os.fsencode(path/'policy.sock')), 108)
                        self.assertTrue((path/'policy.sock').exists())
                self.assertFalse(second.exists())
                self.assertTrue(first.exists())
            self.assertFalse(first.exists())
            self.assertEqual(stop.call_count, 2)
            self.assertEqual(len(list(servers.glob('*.log'))), 2)

    def test_startup_timeout_cleans_up(self):
        with patch.object(dr.subprocess, 'Popen') as launch, patch.object(dr, '_stop_group') as stop, \
                patch.dict(os.environ, HB_DR_SERVER_WAIT_S='0'):
            launch.return_value.poll.return_value = None
            with self.assertRaises(TimeoutError):
                with dr.policy_server('key', 'ACT/test', 'pickup', 0, self.root):
                    self.fail('unready server')
            stop.assert_called_once_with(launch.return_value)
            cmd = launch.call_args.args[0]
            self.assertFalse(Path(cmd[cmd.index('--serve-dir') + 1]).exists())

    def test_rollout_outcomes(self):
        dr.check_rollout(self.root, {'status': 'completed', 'success': False}, 0)
        for code, result in [(0, {}), (0, {'status': 'running'}), (0, {'status': 'infrastructure_error'}),
                             (1, {'status': 'completed'}), (75, {})]:
            with self.subTest(code=code, result=result), self.assertRaises(RuntimeError):
                dr.check_rollout(self.root, result, code)
        with patch.dict(os.environ, HB_PREVIEW_FIRST_FRAME='1'):
            stop = {'status': 'preview', 'success': None}
            with self.assertRaises(RuntimeError):
                dr.check_rollout(self.root, stop, 0)
            for camera in ('ego_view', 'chest'):
                (self.root/f'preview_{camera}.png').write_bytes(b'image')
            dr.check_rollout(self.root, stop, 0)
            for code, row in [(1, stop), (0, dict(stop, status='infrastructure_error')),
                              (0, dict(stop, finalization_error='failure'))]:
                with self.assertRaises(RuntimeError):
                    dr.check_rollout(self.root, row, code)

    def test_rollout_timeout_is_an_error(self):
        with patch.object(dr.subprocess, 'Popen') as launch:
            launch.return_value.wait.side_effect = [subprocess.TimeoutExpired('runner', 1), 0]
            with self.assertRaises(TimeoutError):
                dr.launch_rollout(['runner'], {}, nullcontext(), self.root/'run.log', 1)

    def test_cli_continues_but_fails_on_worker_error(self):
        config = self.root/'config.json'
        config.write_text('{"instruction":"pickup"}')
        jobs = self.root/'jobs.json'
        jobs.write_text(json.dumps([['j1', 3, 'config.json'], ['j2', 9, 'config.json']]))
        for module, extra in [(dr, ['--suite', 'demo']), (a10, [])]:
            argv = ['dr_fast', '--category', 'plain', '--models', 'ACT/test',
                    '--jobs-file', str(jobs), '--workers', '1', *extra]
            with self.subTest(module=module.__name__), patch.object(sys, 'argv', argv), \
                    patch.object(module, 'CONFIG', config, create=True), \
                    patch.object(module, 'policy_server', return_value=nullcontext(self.root)), \
                    patch.object(module, 'run_one', side_effect=[RuntimeError('bad rollout'), None]) as run:
                self.assertEqual(module.main(), 1)
                self.assertEqual(run.call_count, 2)
                run.side_effect = [None, None]
                self.assertEqual(module.main(), 0)

    def test_resume_skips_completed_rollouts_only(self):
        result = self.root/'ACT_test/j1/policy_result.json'
        result.parent.mkdir(parents=True)
        result.write_text('{"status":"completed","success":false}')
        args = (self.root, 'ACT_test', 'ACT/test', self.root, ('j1', 7, 'test.json', None), 0, None)
        with patch.object(dr, 'claim_rollout', side_effect=lambda _: nullcontext()), \
                patch.object(dr, 'lease_domain', return_value=(121, nullcontext())), \
                patch.object(dr, 'launch_rollout', return_value=0) as launch:
            dr.run_one(*args)
            launch.assert_not_called()
            result.write_text('{"status":"running"}')
            with self.assertRaises(RuntimeError):
                dr.run_one(*args)
            self.assertEqual(launch.call_count, 1)


if __name__ == '__main__':
    unittest.main()
