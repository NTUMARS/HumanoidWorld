"""CPU-only smoke tests for queue isolation, reporting and resume behavior."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import json
import os
from pathlib import Path
import socket
import tempfile
import sys
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from evaluation import eval_queue as eq


class QueueChecks(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.enterContext(patch.dict(os.environ, HB_PREVIEW_FIRST_FRAME='', HB_ROLLOUT_WRAPPER=''))
        self.enterContext(patch.object(eq, 'say'))
        self.enterContext(patch.object(eq, 'rollout_wrapper', return_value=[]))
        self.enterContext(patch.object(eq, 'STOP', threading.Event()))
        self.enterContext(patch.object(eq, 'CHILDREN', set()))

    def queue(self, label='a', rows=None, **kwargs):
        args = dict(out=self.root/label/'plain', work=self.root/'work', runs=None,
                    runs_json=['ACT/test 41 plain_41'] if rows is None else rows,
                    task='demo', task_for=[], runner='rollout {policy} {seed} {output}',
                    dry_run=False, workers=1, server_timeout_s=1., wait_empty_mb=0,
                    min_free_gpu_mb=0, min_avail_ram_gb=0, min_free_disk_gb=0, stagger_s=0, device='cuda:0')
        queue = eq.Queue(SimpleNamespace(**dict(args, **kwargs)))
        queue.gates = lambda card: True
        return queue

    @staticmethod
    def ready(command, **kwargs):
        directory = Path(command[command.index('--serve-dir')+1])
        (directory/'policy.sock').touch()
        (directory/'policy_server.json').write_text('{}')
        proc = MagicMock()
        proc.poll.return_value = None
        return proc

    def test_short_socket_when_repository_and_cache_are_long(self):
        with patch.object(sys, 'path', [str(eq.REPO / 'evaluation'), *sys.path]):
            from policy_client import client_socket_path
        owner = SimpleNamespace()
        # The caller's TMPDIR may itself be a deep path on a shared filesystem.
        ipc = Path(self.enterContext(tempfile.TemporaryDirectory(dir=eq.short_temp())))
        with patch.dict(os.environ, XDG_CACHE_HOME='x' * 140, HB_IPC_DIR=str(ipc)):
            sock = client_socket_path(self.root / ('r' * 140), owner=owner)
        self.addCleanup(owner._ipc_dir.cleanup)
        self.assertLess(len(os.fsencode(sock)), 104)
        self.assertEqual(sock.parent.parent, ipc)
        if os.name == 'posix':
            self.assertEqual(sock.parent.stat().st_mode & 0o777, 0o700)
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as server:
                server.bind(str(sock))
                self.assertTrue(sock.is_socket())
        owner._ipc_dir.cleanup()
        self.assertFalse(sock.parent.exists())

    def test_overlong_explicit_socket_directory_is_reported_and_cleaned(self):
        with patch.object(sys, 'path', [str(eq.REPO / 'evaluation'), *sys.path]):
            from policy_client import client_socket_path
        ipc = self.root / ('x' * 110)
        ipc.mkdir()
        with patch.dict(os.environ, XDG_CACHE_HOME=str(ipc), HB_IPC_DIR=str(ipc)):
            with self.assertRaisesRegex(ValueError, 'HB_IPC_DIR'):
                client_socket_path(ipc, owner=SimpleNamespace())
        self.assertEqual(list(ipc.iterdir()), [])

    def test_dry_run_touches_nothing(self):
        q = self.queue(dry_run=True, rows=['ACT/test 1 case1', 'ACT/test 2 case2'])
        with patch.object(eq.subprocess, 'Popen') as launch, patch.object(eq.shutil, 'rmtree') as remove, \
                patch.object(eq.tempfile, 'TemporaryDirectory') as temp, patch.object(eq, 'free_gpu_mb') as gpu:
            self.assertEqual(q.run(), 0)
            for action in (launch, remove, temp, gpu):
                action.assert_not_called()
        self.assertEqual(list(self.root.iterdir()), [])

    def test_queue_and_server_isolation(self):
        a, b = self.queue('a'), self.queue('b')
        barrier = threading.Barrier(2, timeout=5)
        active = []
        def step(run, server, worker):
            active.append(server)
            self.assertLess(len(os.fsencode(server/'policy.sock')), 108)
            barrier.wait()
        a.rollout = b.rollout = step
        with patch.object(eq.subprocess, 'Popen', side_effect=self.ready), patch.object(eq, 'stop_group') as stop, \
                ThreadPoolExecutor(2) as pool:
            self.assertEqual(list(pool.map(lambda q: q.run(), [a, b])), [0, 0])
            self.assertEqual(stop.call_count, 2)
        self.assertEqual(len(set(active)), 2)
        self.assertNotEqual(a.work, b.work)
        for folder in [a.work, b.work, *active]:
            self.assertFalse(folder.exists())

    def test_failed_server_stops_and_returns_nonzero(self):
        for code in (None, 1):
            q = self.queue(server_timeout_s=0)
            with self.subTest(exit=code), patch.object(eq.subprocess, 'Popen') as start, \
                    patch.object(eq, 'stop_group') as stop:
                start.return_value.poll.return_value = code
                self.assertEqual(q.run(), 1)
                stop.assert_called_once_with(start.return_value)
                self.assertEqual(start.call_count, 1)
                self.assertEqual(list(q.claims.iterdir()), [])

    def test_rollout_exit_and_resume(self):
        q = self.queue()
        q.server = lambda _: nullcontext('server')
        def runner(command, **kwargs):
            work = Path(command[-1])
            work.mkdir()
            (work/'policy_result.json').write_text('{"success":false}')
            proc = MagicMock()
            proc.wait.return_value = self.exit_code
            return proc
        with patch.object(eq.subprocess, 'Popen', side_effect=runner) as start:
            self.exit_code = 2
            self.assertEqual(q.run(), 1)
            self.assertTrue((q.out/'plain_41.failed').exists())
            self.assertFalse((q.out/'plain_41/policy_result.json').exists())
            self.assertEqual(list(q.claims.iterdir()), [])
            next_queue = self.queue()
            next_queue.server = q.server
            self.exit_code = 0
            self.assertEqual(next_queue.run(), 0)
            self.assertFalse((q.out/'plain_41.failed').exists())
            self.assertTrue((q.out/'plain_41/policy_result.json').exists())
            self.assertEqual(self.queue().run(), 0)
            self.assertEqual(start.call_count, 2)

    def test_gates_and_worker_exceptions_return_nonzero(self):
        for allowed in [False, True]:
            q = self.queue()
            q.server = lambda _: nullcontext('server')
            q.gates = lambda _: allowed
            q.rollout = MagicMock(side_effect=ValueError('worker failed'))
            self.assertEqual(q.run(), 1)
            self.assertEqual(q.rollout.call_count, int(allowed))
            self.assertEqual(list(q.claims.iterdir()), [])

    def test_completion_validation(self):
        for record in [{}, {'status':'running', 'success':False}, {'success':None},
                       {'status':'infrastructure_error'}, {'invalid':True, 'success':False}]:
            self.assertFalse(eq.completed(record))
        for verdict in [False, True]:
            self.assertTrue(eq.completed({'success':verdict}))
            self.assertTrue(eq.completed({'status':'completed', 'success':verdict}))

    def test_preview_images_not_scored(self):
        q = self.queue()
        work = self.root/'temp'
        work.mkdir()
        for image in ('chest', 'ego_view'):
            (work/f'preview_{image}.png').write_bytes(b'frame')
        (work/'policy_result.json').write_text('{"success":false}')
        with patch.dict(os.environ, HB_PREVIEW_FIRST_FRAME='1'):
            q.publish(q.runs[0], work, 0)
        self.assertFalse(q.failed.is_set())
        message = eq.say.call_args.args[1]
        self.assertIn('preview ready', message)
        self.assertIn('unscored', message)
        self.assertNotIn('success False', message)
        self.assertTrue((q.out/'plain_41/preview_chest.png').exists())
        self.assertFalse((q.out/'plain_41/policy_result.json').exists())

    def test_claims_are_linear(self):
        rows = [f'ACT/test {i} group/row_{i}' for i in range(100)]
        q = self.queue(rows=rows, workers=4)
        q.server = lambda _: nullcontext('server')
        q.rollout = MagicMock()
        with patch.object(eq, 'result_at', return_value={}) as read:
            self.assertEqual(q.run(), 0)
        self.assertEqual(q.rollout.call_count, len(rows))
        self.assertLessEqual(read.call_count, 2 * len(rows))

    def test_runs_interface(self):
        rows = ['ACT/test 2 group/run']
        path = self.root/'runs.txt'
        path.write_text(rows[0])
        self.assertEqual(eq.read_runs(path), eq.read_runs(None, json.loads(json.dumps(rows))))
        for bad in ['../escape', '/root', 'claims', 'run/../bad']:
            with self.assertRaises(SystemExit):
                eq.read_runs(path, [f'ACT/test 2 {bad}'])
        with self.assertRaises(SystemExit):
            eq.read_runs(path, rows + ['ACT/test 3 group_run'])


if __name__ == '__main__':
    unittest.main()
