"""Independent task-checker counterexamples and protocol pairing invariants."""
from collections import Counter
from copy import deepcopy
import unittest

import numpy as np
from scipy.spatial.transform import Rotation
from humanoid_newton.tasks.a2_checker import A2Observation, check
from evaluation.a2.protocol import cases, smoke_cases, SCENES, E_LOCK


class CheckerTests(unittest.TestCase):
    def setUp(self):
        self.p = dict(center_half_extent_m=[.135, .095], target_tray_local_m=[-.07, .025, .0086],
                      surface_tol_m=.008, max_tilt_deg=8., max_speed_mps=.015, max_spin_radps=.15)
        self.h = .0463887966
        self.o = A2Observation([0, 0, self.h+.0086, 1, 0, 0, 0], [0, 0, 0, 1, 0, 0, 0],
                               [0, 0, 0], [0, 0, 0], True, False, 0., .79)

    def verdict(self, obs):
        return check(obs, self.p, cup_half_height_m=self.h)['success']

    def test_supported_released_cup(self):
        self.assertTrue(self.verdict(self.o))

    def test_contact_and_release_cannot_be_inferred_from_position(self):
        self.o.cup_supported = False
        self.assertFalse(self.verdict(self.o))
        self.o.cup_supported = True
        self.o.cup_robot_contact = True
        self.assertFalse(self.verdict(self.o))

    def test_failures_for_each_measured_boundary(self):
        for field, value in [('cup_linear_velocity', [.016,0,0]), ('cup_angular_velocity',[0,0,.16]),
                             ('tray_displacement_m', .006), ('pelvis_z_m', .59)]:
            o = deepcopy(self.o)
            setattr(o, field, value)
            self.assertFalse(self.verdict(o), field)
        for x, z in [(.136, self.h+.0086), (0, self.h+.02), (0, self.h-.01)]:
            o = deepcopy(self.o)
            o.cup_pose[:3] = [x, 0, z]
            self.assertFalse(self.verdict(o))

    def test_scene_yaw_translation_preserves_verdict(self):
        r = Rotation.from_euler('z', 73, degrees=True)
        shift = np.array([4., -3., 0.])
        o = deepcopy(self.o)
        x,y,z,w = r.as_quat()
        for name in ('cup_pose', 'tray_pose'):
            old = getattr(o, name)
            setattr(o, name, [*(r.apply(old[:3])+shift), w,x,y,z])
        self.assertTrue(self.verdict(o))

    def test_nonfinite_state_is_invalid(self):
        self.o.cup_pose[0] = float('nan')
        with self.assertRaises(ValueError):
            self.verdict(self.o)


class ProtocolTests(unittest.TestCase):
    def test_cross_scene_preserves_randomized_relative_geometry(self):
        from evaluation.a2.conditions import prepare
        from evaluation.a2.protocol import pick
        from humanoid_newton.env.seed import resolve_episode
        for name in (f'E{i:03d}' for i in range(50)):
            case = pick(name)
            source, _ = prepare(pick(case['paired_plain']))
            reference = resolve_episode(source, case['layout_seed'], ['L1','L3'])
            config, run = prepare(case)
            transformed = resolve_episode(config, case['layout_seed'], ['L1','L3'])
            delta = run['a2_scene_transform']['translation_m']
            np.testing.assert_allclose(transformed['robot_start']['position_xy_m'],
                np.array(reference['robot_start']['position_xy_m'])+delta[:2], atol=1e-10)
            np.testing.assert_allclose(transformed['free_bodies']['tumbler']['position_m'],
                np.array(reference['free_bodies']['tumbler']['position_m'])+delta, atol=1e-10)

            self.assertEqual(transformed['robot_start']['yaw_deg'], reference['robot_start']['yaw_deg'])
            self.assertEqual(transformed['free_bodies']['tumbler']['rotation_deg'],
                             reference['free_bodies']['tumbler']['rotation_deg'])
            for group in ['add_fixed_objects', 'add_instances']:
                for a, b in zip(config['layout'][group], source['layout'][group], strict=True):
                    self.assertEqual(a['asset_id'], b['asset_id'])
                    if b['name'] != 'tumbler':
                        np.testing.assert_allclose(a['position_m'], np.asarray(b['position_m'])+delta)
                        self.assertEqual(a['rotation_deg'], b['rotation_deg'])

    def test_e_placements_and_balanced_repetitions(self):
        rows = [r for r in cases() if r['category'] == 'E']
        self.assertEqual(len(SCENES), 10)
        self.assertEqual(Counter(r['kind'] for r in rows), {s:5 for s in SCENES})
        self.assertEqual(len({r['parameters']['environment'] for r in rows}), 10)
        self.assertEqual(len({r['policy_seed'] for r in rows}), 50)
        for name in SCENES:
            group = [r for r in rows if r['kind'] == name]
            self.assertEqual([r['parameters']['repeat'] for r in group], [1,2,3,4,5])
            self.assertEqual(len({r['layout_seed'] for r in group}), 5)
            spec = E_LOCK['scenes'][name]
            self.assertFalse(spec['environment'].startswith('01_'))
            self.assertGreaterEqual(spec['clearance_m'], .25)
            self.assertEqual(spec['floor_coverage'], 1.)
            for f in ('scene.usdc','background.usdz'):
                self.assertIn(f"environments/{spec['environment']}/{f}", E_LOCK['files'])

    def test_counts_pairing_and_hf_scene_constraint(self):
        rows = cases()
        self.assertEqual(len(rows), 350)
        self.assertEqual(len({r['id'] for r in rows}), 350)
        self.assertEqual(len(smoke_cases()), 22)
        for r in rows:
            if r['category'] == 'B':
                self.assertGreaterEqual(r['layout_seed'], 1050)
                self.assertIsNone(r['paired_plain'])
            elif r['category'] in 'ACDE':
                self.assertEqual(r['layout_seed'], 1000+r['index']%50)
            if r['category'] == 'E':
                self.assertIn(r['kind'], SCENES)
                self.assertEqual(r['parameters']['asset_repository'], 'humanoid-benchmark/kosmo_assets')


if __name__ == '__main__':
    unittest.main()
