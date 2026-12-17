"""Release checks runnable on CPU with unittest. No download or controller is required."""

import json
from pathlib import Path
from types import SimpleNamespace as NS
import unittest

from evaluation.run import load_tasks
from ..prepare_runs import inference_seed_for_case, select_cases
from .a12_impact import SceneImpact
from .cases import A12_SCENES
from .extend_cases import LISTS, a11_layout_seed, extended
from .live_start import a11_class, check_record, is_live


class ParcelRelease(unittest.TestCase):
    def test_fixed_suite(self):
        task = load_tasks()['a12']
        self.assertEqual(task['robot'], 'g1')
        self.assertEqual(task['runner']['task'], 'A12')
        self.assertEqual(task['budget_s'], 30)
        self.assertEqual(task['reference_policy'], 'ACT/a12_step5000')
        self.assertFalse(task.get('blocked'))
        cases = select_cases('A12', 'all')
        self.assertEqual(len({c['case_id'] for c in cases}), 350)
        self.assertEqual(len({c['scene_seed'] for c in cases}), 350)
        self.assertEqual(sum('start' not in c for c in cases), 100)  # the published cases, with a recorded start
        for case in cases:
            self.assertEqual(inference_seed_for_case('A12', case['case_id']), case['inference_seed'])
        for category, n in task['categories'].items():
            self.assertEqual(sum(c['category'] == category for c in cases), n)
        rooms = select_cases('A12', 'generalization', 'E')
        self.assertEqual(len(A12_SCENES), 5)
        for start in range(0, len(rooms), 5):
            block = rooms[start:start + 5]
            self.assertEqual([c['variant'] for c in block], list(A12_SCENES))
            self.assertEqual(len({c['layout_seed'] for c in block}), 1)
        for name in A12_SCENES:
            self.assertEqual(sum(c['variant'] == name for c in rooms), 10)
        for task in ('A3', 'A7'):
            case = select_cases(task, 'ordinary')[0]
            self.assertEqual(inference_seed_for_case(task, case['case_id']), 42)

    def test_generated_rows(self):
        for task, (path, *_) in LISTS.items():
            rows = json.loads(path.read_text())
            published = [row for row in rows if not is_live(row)]
            self.assertEqual(extended(task, published), rows)
            trials = {(c['category'], c['variant'], c['layout_seed'], c['inference_seed']) for c in rows}
            self.assertEqual(len(trials), 350)

    def test_published_a11_layouts_follow_the_region_rule(self):
        for row in json.loads(LISTS['A11'][0].read_text()):
            if not is_live(row):
                self.assertEqual(a11_layout_seed((row['layout_seed'] - 1120000) % 100), row['layout_seed'])

    def test_start_records(self):
        recorded = dict(sonic_history='live_settle', max_restored_state_error=0.0)
        settled = dict(sonic_history='live_settle', source='live', settle_s=1.2)
        live = dict(start='live')
        self.assertTrue(check_record(recorded, {}))
        self.assertTrue(check_record(settled, live))
        self.assertFalse(check_record(recorded, live))
        self.assertFalse(check_record(settled, {}))
        self.assertFalse(check_record(dict(settled, sonic_history='restored'), live))

    def test_a11_start_needs_five_still_seconds(self):
        try:
            import humanoid_newton.env.robot  # noqa: F401
        except ImportError as error:
            self.skipTest(str(error))
        speeds = [.2] * 30 + [0.] * 100 + [.2] + [0.] * 400  # one step after two still seconds restarts the count

        def env(values):
            values = iter(values)

            class Base:
                config = dict(qa=dict(min_pelvis_z_m=.68))
                scene = NS(dt_s=.005, definition={})
                speed = 0.

                def __init__(self):
                    self.robot = NS(reseed=lambda: None, command=lambda **_: None, set_hands=lambda *_: None,
                                    obs=dict(floating_base_pose=[0, 0, .79, 1, 0, 0, 0]),
                                    base_velocity=lambda: [self.speed, 0, 0, 0, 0, 0])

                def start_upper_body(self):
                    return None

                def start_hands(self):
                    return None, None

                def control_period(self):
                    self.speed = next(values)

            return a11_class(Base)()

        self.assertAlmostEqual(env(speeds)._settle_episode(0., {}), (131 + 250) * .02)
        with self.assertRaisesRegex(RuntimeError, 'No stable start'):
            env([.2] * 1000)._settle_episode(0., {})

    def test_room_sources(self):
        root = Path(__file__).resolve().parents[3]
        lock = json.loads((root / 'evaluation/assets/kosmo_assets.lock.json').read_text())
        spec = json.loads(Path(__file__).with_name('scenes.json').read_text())
        self.assertEqual(lock['repository']['id'], spec['repository'])
        for room in spec['scenes']:
            for name, digest in room['source_sha256'].items():
                path = room['folder'] + '/' + name
                self.assertIn(path, lock['groups']['task:a12'])
                self.assertEqual(lock['files'][path]['sha256'], digest)

    def test_scene_impact(self):
        impact = SceneImpact()
        scene = NS(model=NS(shape_label=['wall']), labels=['foot', 'wrist', 'parcel'], sim_time_s=0.005)
        contacts = NS(pairs=[NS(body_a=-1, body_b=i, shape_a=0) for i in range(3)],
                      points_a_local_m=[(0, 0, 0)] * 3, normals_world=[(0, 0, 1)] * 3,
                      spatial_forces_native=[(0, 0, 900), (700, 0, -45), (0, 0, 55)])
        env = NS(scene=scene, ground=0, contacts=contacts, feet={0}, robot_bodies={0, 1}, parcel=2,
                 period_reading={'scene_contact_shapes': ['wall']})
        impact.observe(env)
        self.assertEqual(impact.peak, 100)
        self.assertIsNone(impact.hit)
        scene.sim_time_s = 0.010
        contacts.spatial_forces_native[2] = (0, 0, 55.1)
        impact.observe(env)
        scene.sim_time_s = 0.015
        contacts.spatial_forces_native[2] = (0, 0, 1)
        impact.observe(env)
        self.assertEqual(env.first_scene_contact, 0.010)
        self.assertEqual(impact.ticks, 3)
