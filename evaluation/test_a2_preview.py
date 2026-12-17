"""CPU checks for A2 first-frame previews through the collection queue."""
from contextlib import nullcontext, redirect_stderr, redirect_stdout
import importlib.util
import io
import json
import os
from pathlib import Path
import queue
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from evaluation.task_suites import collection_queue, collection_startup, collection_tasks


class A2Preview(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, HB_PREVIEW_FIRST_FRAME='1'))
        self.case = next(c for c in collection_tasks.case_table('A2') if c['case_id'] == 'A004')
        self.out = self.root/'ACT/a2_reference50/A004'

    def queue(self, code):
        args = SimpleNamespace(out=self.root, task='A2', task_text='A2', task_protocol='unique350_v2',
                               budget_s=60, policy=['ACT/a2_reference50'], dry_run=False)
        row = f"ACT/a2_reference50 {self.case['scene_seed']} ACT/a2_reference50/A004"
        with patch.object(collection_queue.subprocess, 'call', return_value=code) as launch:
            status = collection_queue.run(args, [self.case], [row], [])
        launch.assert_called_once()
        self.assertFalse((self.root/'SUMMARY.json').exists())
        self.assertFalse((self.root/'invalid_attempts').exists())
        return status

    def test_missing_view_or_nonzero_exit_is_not_retried_or_scored(self):
        self.out.mkdir(parents=True)
        (self.out/'preview_chest.png').write_bytes(b'frame')
        self.assertEqual(self.queue(0), 2)
        (self.out/'preview_ego_view.png').write_bytes(b'frame')
        self.assertEqual(self.queue(2), 2)
        self.assertEqual(self.queue(-11), 2)
        self.assertEqual(self.queue(0), 0)

    def test_native_preview_publishes_both_cameras_without_actions(self):
        import numpy as np
        from PIL import Image
        from humanoid_newton.env.robot import close_simulation_channels

        mocks = {name: MagicMock() for name in (
            'humanoid_newton.cli.hb', 'humanoid_newton.collect.recorder', 'humanoid_newton.env.task_env',
            'humanoid_newton.tasks.a2_cup_to_tray', 'humanoid_newton.rendering.episode_render',
            'evaluation.a2.conditions', 'evaluation.a2.replay', 'policy_client', 'evaluation.live_cameras',
            'evaluation.a2.live_cameras', 'fcntl')}
        mocks['humanoid_newton.cli.hb'].real_robot_block.return_value = False
        mocks['humanoid_newton.collect.recorder'].write_json.side_effect = (
            lambda file, data: file.write_text(json.dumps(data, default=str)))
        mocks['humanoid_newton.env.task_env'].ExpertFailure = type('ExpertFailure', (RuntimeError,), {})
        mocks['evaluation.a2.conditions'].prepare.return_value = ({'episode': {}}, {})
        env = mocks['humanoid_newton.tasks.a2_cup_to_tray'].a2_cup_to_tray.return_value
        env.scene.metadata.return_value = {}
        closed = []
        hand, publisher = MagicMock(), MagicMock()
        env.robot.bridge = SimpleNamespace(inspire_hand_cmd_suber=hand, low_cmd_suber=None,
                                           low_state_puber=publisher, left_hand_cmd_suber=None)
        env.robot.low_cmd_reader = object()
        def close_environment():
            closed.append('environment')
            close_simulation_channels(env.robot.bridge)
        env.close.side_effect = close_environment
        hand.Close.side_effect = lambda: closed.append('hand')
        publisher.Close.side_effect = lambda: closed.append('publisher')
        images = {view: np.full((480, 640, 3), color, dtype=np.uint8) for view, color in
                  [('ego_view', (5, 20, 80)), ('chest', (98, 31, 7))]}
        cameras = mocks['evaluation.live_cameras'].LiveCameraProcess.return_value
        cameras.render.return_value = images
        cameras.process.exitcode = 0
        cameras.results.get_nowait.side_effect = queue.Empty
        argv = ['rollout', '--task-id', 'A2', '--case-id', 'A004', '--seed', str(self.case['scene_seed']),
                '--protocol', 'unique350_v2', '--policy', 'ACT/a2_reference50', '--task-text', 'A2',
                '--output', str(self.out)]
        with patch.dict(sys.modules, mocks), patch.object(sys, 'path', sys.path[:]), patch.object(sys, 'argv', argv):
            def load(path):
                name = 'evaluation.' + path.replace('/', '.')
                spec = importlib.util.spec_from_file_location(name, Path(__file__).parent/(path+'.py'))
                mod = sys.modules[name] = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                return mod
            native = load('a2/rollout')
            adapter = load('task_suites/collection_rollout')
            native.version = lambda _: '0.5.1.0'
            adapter.controller_endpoint = lambda: nullcontext({})
            with patch.object(collection_startup, 'prepare', return_value=(self.root, 'motion')), \
                    redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                self.assertEqual(adapter.main(), 0)
        mocks['policy_client'].PolicyClient.assert_not_called()
        env.control_period.assert_not_called()
        env.run_reward.assert_not_called()
        env.close.assert_called_once()
        self.assertEqual(closed[0], 'environment')
        self.assertCountEqual(closed, ['environment', 'publisher', 'hand'])
        hand.Close.assert_called_once_with()
        publisher.Close.assert_called_once_with()
        cameras.process.close.assert_called_once()
        cameras.frames.close.assert_called_once()
        cameras.results.close.assert_called_once()
        for view, expected in images.items():
            with Image.open(self.out/f'preview_{view}.png') as saved:
                np.testing.assert_array_equal(np.asarray(saved), expected)
        self.assertIsNone(json.loads((self.out/'preview_result.json').read_text())['success'])
        self.assertFalse((self.out/'result.json').exists())
        self.assertFalse((self.out/'policy_result.json').exists())
        self.assertEqual(self.queue(0), 0)

        for code, message in [(-11, 'code -11'), (None, 'did not shut down'), (0, 'failure in destroy')]:
            worker = MagicMock()
            worker.process.exitcode = code
            worker.results.get_nowait.return_value = ('error', None, 'failure in destroy')
            with self.subTest(code=code), self.assertRaisesRegex((RuntimeError, TimeoutError), message):
                native._close_cameras(worker)
            worker.frames.close.assert_called_once()
            worker.results.close.assert_called_once()
