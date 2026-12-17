"""CPU checks for B7 generalization coordinates, independent of simulation and rendering."""
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import b7_policy_eval as runner
import b7_gen_eval as generalization_runner
import b7_generalization as suite


class ControllerTransport(unittest.TestCase):
    def test_shared_domain_uses_one_relay_without_modifying_samples(self):
        sdk = SimpleNamespace(Write=Mock())
        sonic = SimpleNamespace(bridge=SimpleNamespace(low_state_puber=sdk))
        with patch('lowstate_relay.LowStateRelay') as make:
            self.assertIsNone(runner.connect_simulation_relay(sonic, 0, Path('test')))
            make.assert_not_called()
            relay = runner.connect_simulation_relay(sonic, 130, Path('test'))
            make.assert_called_once_with(130, Path('test/controller'))
            sample = object()
            sdk.Write(sample)
            relay.write.assert_called_once_with(sample)

    def test_cleanup_on_bind_error(self):
        with patch('lowstate_relay.LowStateRelay') as make, self.assertRaises(AttributeError):
            runner.connect_simulation_relay(object(), 101, Path('test'))
        make.return_value.close.assert_called_once()


class HamperCoordinates(unittest.TestCase):
    def test_both_garments_and_both_shifts(self):
        nominal = np.array([.371, -3.027, 0.])

        def measure(points):
            # A synthetic region smaller than either B2 translation.
            return float(np.mean(np.linalg.norm(points[:, :2] - nominal[:2], axis=1) < .10))

        for garment in ('black', 'green'):
            for variant in (0, 1):
                with self.subTest(garment=garment, variant=variant):
                    name, case = generalization_runner.pick_case(
                        ['--garment', garment, '--seed', '701020', '--gen-case', f'B/stand_hamper_position/{variant}'])
                    bag = {'name': suite.HAMPER, 'position_m': nominal.tolist()}
                    scene = {'instances': [bag]}
                    layout = suite.edit_layout(scene, case)
                    record = dict(case=case, garment=name, layout=layout)
                    score = runner.case_outline_share(measure, {'generalization': record})
                    inside = np.asarray(bag['position_m']) + [0., 0., .25]
                    old = nominal + [0., 0., .25]
                    vertices = np.stack((inside, inside, old, old))
                    before = vertices.copy()
                    self.assertEqual(measure(vertices[:2]), 0.)
                    self.assertEqual(score(vertices[:2]), 1.)
                    self.assertEqual(score(vertices[2:]), 0.)
                    self.assertEqual(score(vertices), runner.SHARE_MIN)
                    np.testing.assert_array_equal(vertices, before)

    def test_plain_and_every_unshifted_case_use_original_function(self):
        for garment in ('black', 'green'):
            nominal = lambda vertices: .75
            self.assertIs(runner.case_outline_share(nominal, {'garment': garment}), nominal)
            shifted = 0
            for index in range(suite.PIPELINE_SIZE):
                case = suite.suite_case(suite.SUITE_FIRST + index)
                wrapped = runner.case_outline_share(nominal, {'generalization': dict(garment=garment, case=case)})
                if case['kind'] == 'stand_hamper_position':
                    shifted += 1
                    self.assertIsNot(wrapped, nominal)
                else:
                    self.assertIs(wrapped, nominal)
            self.assertEqual(shifted, 25)


if __name__ == '__main__':
    unittest.main()
