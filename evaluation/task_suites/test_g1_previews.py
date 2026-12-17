"""CPU-only preview checks for the isolated G1 tasks. No rollout processes."""
from contextlib import redirect_stderr, redirect_stdout
import io
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from evaluation import eval_queue
from evaluation.task_suites import run_suite


class G1Previews(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, HB_PREVIEW_FIRST_FRAME='1'))
        self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(redirect_stderr(io.StringIO()))

    def test_kitchen_preflight_uses_first_rollout_gpu(self):
        self.enterContext(patch.dict(os.environ))
        from evaluation.task_suites import render_check

        for requested, visible, expected in [('2', '0,1,2', '2'), ('3,2', '2,3', '3'), ('', '1', '1')]:
            with (self.subTest(requested=requested),
                  patch.dict(os.environ, HB_ROLLOUT_GPUS=requested, CUDA_VISIBLE_DEVICES=visible),
                  patch.object(sys, 'argv', ['render_check', '--slots', '1']),
                  patch.object(render_check, 'ensure', return_value={}),
                  patch('importlib.metadata.version', return_value='test'),
                  patch.object(render_check.subprocess, 'run', return_value=SimpleNamespace(stdout='test')) as smi):
                self.assertEqual(render_check.main(), 0)
                self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'], expected)
                render_check.environment()
                self.assertEqual(smi.call_args.args[0][-2:], ['-i', expected])

    def publish(self, folder, row, *, b5=False, code=0):
        with patch.object(sys, 'path', [str(run_suite.REPO / 'evaluation'), *sys.path]):
            from policy_client import PolicyClient, PreviewStop

        queue = eval_queue.Queue(SimpleNamespace(out=folder, runs=None, runs_json=[row],
                                                 task_for=[], dry_run=False))
        work = self.root / 'attempt'
        # Use the real first-query path. It writes both PNGs before any IPC.
        client = object.__new__(PolicyClient)
        client.directory = work
        images = {name: np.zeros((4, 6, 3), dtype=np.uint8) for name in ('ego_view', 'chest')}
        with self.assertRaises(PreviewStop) as stop:
            client.predict(frame=0, history_frame=0, current=images, history=images,
                           state=None, past_actions=None, history_valid=None, seed=1)
        self.assertEqual(stop.exception.code, 0)
        if b5:
            # B5 writes a provisional result from its finally block.
            (work / 'policy_result.json').write_text('{"success": false}')
        queue.publish(queue.runs[0], work, code)
        return int(queue.failed.is_set())

    def suite(self, task, worker):
        out = self.root / task
        policy = 'ACT/a11_grasp' if task == 'A11' else 'ACT/a12_step5000'
        argv = ['run_suite', '--task', task, '--suite', 'ordinary', '--policy', policy,
                '--out', str(out), '--case-range', '1:1']
        with patch.object(sys, 'argv', argv), patch('evaluation.task_suites.runtime_receipt.build_receipt',
                                                  return_value={}), patch.object(run_suite.subprocess, 'call',
                                                  side_effect=worker):
            return run_suite.main()

    def test_fixed_suites_preview_without_scoring(self):
        def worker(command, **kwargs):
            folder = Path(command[command.index('--out') + 1])
            return self.publish(folder, (folder / 'runs.txt').read_text().strip())

        for task in ('A11', 'A12'):
            with self.subTest(task=task):
                self.assertEqual(self.suite(task, worker), 0)
                folder = self.root / task
                self.assertEqual(len(list(folder.rglob('preview_*.png'))), 2)
                self.assertFalse((folder / 'summary.json').exists())
                self.assertFalse(list(folder.rglob('policy_result.json')))

    def test_failed_worker_and_missing_preview_remain_errors(self):
        self.assertEqual(self.suite('A11', lambda *a, **kw: 17), 17)
        with self.assertRaises(SystemExit) as error:
            self.suite('A12', lambda *a, **kw: 0)
        self.assertEqual(error.exception.code, 2)

    def test_normal_run_still_requires_a_valid_score(self):
        with patch.dict(os.environ, HB_PREVIEW_FIRST_FRAME=''), self.assertRaises(SystemExit) as error:
            self.suite('A11', lambda *a, **kw: 0)
        self.assertEqual(error.exception.code, 2)

    def test_b5_preview_never_publishes_a_score(self):
        row = 'ACT/b5_b512_s4000 101 s101'
        for code in (0, 1):
            folder = self.root / f'b5-{code}'
            self.assertEqual(self.publish(folder, row, b5=True, code=code), code)
            self.assertFalse(list(folder.rglob('policy_result.json')))
            if not code:
                self.assertTrue((folder / 's101' / 'preview_result.json').exists())
                self.assertEqual(len(list((folder / 's101').glob('preview_*.png'))), 2)
