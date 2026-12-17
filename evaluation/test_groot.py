"""CPU-only GR00T deployment and contract checks. Do not load model code or weights."""
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import yaml

from evaluation.policy.GR00T_N17 import model as adapter

with patch.object(sys, 'path', [str(adapter.REPO / 'evaluation'), *sys.path]):
    from evaluation.policy_client import resolve_policy


class GrootG1(unittest.TestCase):
    def setUp(self):
        self.cfg = resolve_policy('GR00T_N17/c6_b512_s8000')
        self.cfg['task'] = self.cfg['instruction']
        self.protocol = dict(robot='Unitree G1', task_dir='c6-bathroom-door-fetch/b512', global_step=8000)
        self.config = dict(model_type='Gr00tN1d7', model_name=adapter.COSMOS, action_horizon=40)
        self.groups = {
            'state': dict(modality_keys=list(dict(adapter.HB_STATE)), delta_indices=[0]),
            'action': dict(modality_keys=list(dict(adapter.HB_ACTION)), delta_indices=list(range(16)),
                           action_configs=[dict(rep='ABSOLUTE') for _ in range(3)]),
            'video': dict(modality_keys=['ego_view', 'chest'], delta_indices=[0]),
            'language': dict(modality_keys=['annotation.human.task_description'], delta_indices=[0])
        }
        self.kwargs = dict(modality_configs={adapter.HB_TAG: self.groups}, use_albumentations=True,
                           model_name=adapter.COSMOS, max_action_horizon=40, formalize_language=True,
                           use_percentiles=True, clip_outliers=True, letter_box_transform=False)

    def validate(self):
        return adapter.validate_metadata(self.cfg, self.protocol, self.config, self.kwargs, {adapter.HB_TAG: 10})

    def test_registered_tasks_and_interpreter(self):
        entries = self.cfg['checkpoints']
        self.assertEqual(len({entry['task_id'] for entry in entries.values()}), 16)
        lock = adapter.read_json(adapter.REPO / 'evaluation/assets/g1-models.lock.json')['families']['groot']
        self.assertEqual(lock['family'], 'GR00T_N17')
        self.assertEqual(set(lock['tasks']), {entry['task_id'] for entry in entries.values()})
        self.assertFalse(Path(self.cfg['runtime']).is_absolute())
        self.assertFalse(Path(self.cfg['config']['hf_hub_cache']).is_absolute())
        with self.assertRaises(KeyError):
            resolve_policy('GR00T_N17')
        with patch.dict(os.environ, HB_ENV_GROOT=str(adapter.REPO / '.venvs' / 'test' / 'bin' / 'python')):
            for name, row in entries.items():
                with self.subTest(name=name):
                    cfg = resolve_policy('GR00T_N17/' + name)
                    self.assertEqual(cfg['python'], os.environ['HB_ENV_GROOT'])
                    self.assertEqual(Path(cfg['checkpoint_path']), adapter.REPO / 'checkpoints' / 'GR00T_N17' / name)
                    self.assertEqual(cfg['action_space'], 'sonic_dfx6')
                    source = lock['tasks'][row['task_id']]
                    self.assertEqual(source['name'], name)
                    self.assertTrue(source['folder'].startswith(row['task_dir'] + '/'))
                    self.assertTrue(source['folder'].endswith(f"/step-{row['global_step']:06d}"))
                    self.assertEqual(set(source['files']), set(adapter.HB_FILES) | {'protocol.json'})
                    spec = yaml.safe_load((adapter.REPO / 'evaluation/tasks/g1' / (row['task_id']+'.yaml')).read_text())
                    text = spec.get('task_text') or yaml.safe_load((adapter.REPO / spec['task_config']).read_text())['instruction']
                    self.assertEqual(row['instruction'], ' '.join(text.split()))

    def test_commanded_protocol_without_trainer_state(self):
        self.cfg = resolve_policy('GR00T_N17/a4_cmd_s15000')
        self.cfg['task'] = self.cfg['instruction']
        self.protocol = dict(task_dir='a4-garment-off-rack-expert-v1', global_step=15000, hands='commanded')
        self.assertEqual(self.validate(), adapter.formalize(self.cfg['task']))

    def test_wrong_robot_task_step_and_instruction(self):
        self.assertTrue(self.validate())
        for key, value in [('robot', 'H2'), ('task_dir', 'a1-ground-object-pickup'), ('global_step', 7000),
                           ('action_chunk', 32), ('action_groups', {'joint': 47})]:
            with self.subTest(key=key), patch.dict(self.protocol, {key: value}), self.assertRaises(RuntimeError):
                self.validate()
        self.cfg['task'] = 'Use a different policy.'
        with self.assertRaises(RuntimeError):
            self.validate()

    def test_camera_order_and_chunk(self):
        for key, change in [('video', dict(modality_keys=['chest', 'ego_view'])),
                            ('video', dict(delta_indices=[-1, 0])), ('state', dict(modality_keys=['body'])),
                            ('action', dict(delta_indices=list(range(40)))),
                            ('action', dict(action_configs=[dict(rep='RELATIVE')]*3))]:
            with self.subTest(key=key), patch.dict(self.groups[key], change), self.assertRaises(RuntimeError):
                self.validate()

    def test_dimensions_and_input(self):
        norm = {k: {key: dict(dim=n) for key, n in groups}
                for k, groups in [('state', adapter.HB_STATE), ('action', adapter.HB_ACTION)]}
        adapter.validate_dimensions(norm)
        norm['action']['left_hand_joints']['dim'] = 7
        with self.assertRaises(RuntimeError):
            adapter.validate_dimensions(norm)
        obs = dict(state=np.zeros(44), images={k: np.zeros((3, 4, 3), np.uint8) for k in adapter.CAMERAS})
        self.assertEqual(adapter.validate_observation(obs).shape, (44,))
        for state in (np.zeros(78), np.full(44, np.nan)):
            with patch.dict(obs, state=state), self.assertRaises(RuntimeError):
                adapter.validate_observation(obs)
        obs['images']['chest'] = np.zeros((3, 4), np.uint8)
        with self.assertRaises(RuntimeError):
            adapter.validate_observation(obs)

    def test_decode_layout(self):
        parts = {key: np.full((1, 16, w), i, np.float32) for i, (key, w) in enumerate(adapter.HB_ACTION)}
        action = adapter.action_chunk(parts)
        self.assertEqual(action.shape, (16, 76))
        np.testing.assert_array_equal(action[:, :64], 0)
        np.testing.assert_array_equal(action[:, 64:70], 1)
        np.testing.assert_array_equal(action[:, 70:], 2)
        for bad in (np.full((1, 16, 6), np.inf), np.zeros((1, 16, 7)), np.zeros((1, 40, 6))):
            with patch.dict(parts, right_hand_joints=bad), self.assertRaises(RuntimeError):
                adapter.action_chunk(parts)
