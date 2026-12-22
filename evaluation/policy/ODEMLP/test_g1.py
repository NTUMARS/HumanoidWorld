"""Offline checks for the ODE-MLP registry and its two published G1 hand targets."""
from pathlib import Path
import unittest

import yaml

from evaluation.baselines.data import CONTRACTS
from evaluation.policy.ODEMLP.model import check_g1_config


def config(contract):
    return dict(contract=CONTRACTS[contract].to_dict(),
                policy=dict(policy='ode_mlp', ode_body_dim=64, n_cameras=2, state_dim=44, action_dim=76))


class ODEG1(unittest.TestCase):
    def test_registry(self):
        deployment = yaml.safe_load(Path(__file__).with_name('deploy.yml').read_text(encoding='utf-8'))
        self.assertEqual(deployment['env'], 'baselines')
        self.assertEqual(deployment['action_space'], 'sonic_dfx6')
        self.assertTrue(deployment['config'].get('check_task', True))
        self.assertIn('a10v3_b512_s5000', deployment['checkpoints'])
        for name, folder in deployment['checkpoints'].items():
            self.assertEqual(folder, 'checkpoints/ODEMLP/' + name)

    def test_g1_hand_targets_and_executed_history(self):
        for layout in ('g1_sonic_dfx6', 'g1_sonic_cmd'):
            checkpoint = config(layout)
            check_g1_config(checkpoint)
            checkpoint['contract']['history'] = checkpoint['contract']['action'][::-1]
            with self.assertRaises(ValueError):
                check_g1_config(checkpoint)

    def test_wrong_robot_or_token(self):
        with self.assertRaises(ValueError):
            checkpoint = config('g1_sonic_dfx6')
            checkpoint['contract']['robot'] = 'other'
            check_g1_config(checkpoint)
        checkpoint = config('g1_sonic_dfx6')
        checkpoint['policy']['ode_body_dim'] = 66
        with self.assertRaises(ValueError):
            check_g1_config(checkpoint)
