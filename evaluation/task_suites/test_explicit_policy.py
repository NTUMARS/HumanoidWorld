"""CPU-only checks for A11/A12 policy and checkpoint provenance."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from .a11 import assets as a11_assets, report as a11
from .parcel import report as a12


def digest(data):
    return hashlib.sha256(data).hexdigest()


def predicates(task):
    rows = {'standing': dict(pelvis_z_m=.75)}
    if task == 'A11':
        rows.update(parcel_on_window_table=dict(supported=True, footprint_overlap_fraction=.9,
                                                contact_shapes=['/window_table_top'],
                                                support_surface='/window_table_top'),
                    released={}, feet_planted=dict(max_unplanned_foot_drift_m=.01))
    else:
        rows.update(fully_in_bedroom=dict(rear_clearance_m=.1),
                    parcel_retained=dict(first_drop_s=None, stability=dict(
                        rule='a12_parcel_stability_v1', samples=2, max_slip_m=.01)),
                    scene_force_within_limit=dict(
                        rule='a12_scene_normal_sum_v1', limit_n=100, physics_ticks=50,
                        contact_samples_s_n=[], peak_normal_force_n=0, peak_at_s=None,
                        first_exceedance_s=None, contact=False),
                    carry_arm_posture=dict(stages={'carry': {s: dict(violations=0) for s in ('left', 'right')}}))
    return [dict(name=k, value=True, measured=v, args=dict(min_pelvis_z_m=.68)) for k, v in rows.items()]


class ExplicitPolicyReport(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.case = dict(case_id='plain-001', category='plain', variant='training_layout',
                         scene_seed=1, layout_seed=2, inference_seed=3)
        plan = self.root / 'official.json'
        plan.write_text(json.dumps([dict(case=self.case['case_id'], group='plain', variant='training_layout',
                                         seed=1, layout_seed=2, inference_seed=3,
                                         snapshot=digest(b'start'), config_sha256=digest(b'config'))]))
        # The synthetic plan is still read and hash-checked by the production verifier.
        self.enterContext(patch.object(a11_assets, 'PLAN_SHA', digest(plan.read_bytes())))
        self.releases = {'A11': ('ACT/a11_grasp', a11.MODEL_SHA), 'A12': ('ACT/a12_step5000', a12.MODEL_SHA)}

    def fixture(self, task, policy='UserPolicy/step1', sha=None):
        sha = sha or digest(b'custom model.pt')
        trial = dict(task=task, policy=policy, budget_s=60 if task == 'A11' else 30)
        receipt = dict(trial, cases=[self.case], checkpoint_sha256=sha)
        binding = dict(task=task, policy=policy, case=self.case['case_id'], checkpoint_sha256=sha,
                       task_config_sha256=digest(b'config'), seed=1, layout_seed=2, inference_seed=3)
        result = dict(trial, case_id=self.case['case_id'], category='plain', variant='training_layout',
                      seed=1, layout_seed=2, inference_seed=3, binding=binding, status='completed',
                      action_fps=30, sim_time_s=1, success=True, stop_reason='success',
                      start=dict(sonic_history='live_settle', max_restored_state_error=0),
                      execution=dict(queries=3, control_periods=50, control_rate_hz=50, replan_frames=12),
                      policy_queries=3, sonic_acknowledged_periods=50, predicates=predicates(task))
        if task == 'A11':
            result.update(model_sha256=sha, snapshot=digest(b'start'), **a11.score(result['predicates']))
        return receipt, result

    def summarize(self, receipt, result):
        policy = result['policy']
        folder = self.root / policy / self.case['case_id']
        folder.mkdir(parents=True, exist_ok=True)
        (folder / 'policy_result.json').write_text(json.dumps(result))
        if receipt is not None:
            (self.root / 'evaluation_protocol.json').write_text(json.dumps(receipt))
        if result['task'] == 'A11':
            return a11.summarize(self.root, [self.case], policy, source=self.root)
        return a12.summarize(self.root, [self.case], policy)

    def test_custom_and_published_checkpoints(self):
        for task, (official, sha) in self.releases.items():
            for data in (self.fixture(task), self.fixture(task, official, sha)):
                with self.subTest(task=task, policy=data[1]['policy']):
                    self.assertEqual(self.summarize(*data)['all'], dict(successes=1, total=1))

    def test_official_policy_stays_pinned_even_if_receipt_and_result_agree(self):
        for task, (official, _) in self.releases.items():
            with self.subTest(task=task), self.assertRaisesRegex(ValueError, 'published SHA-256'):
                self.summarize(*self.fixture(task, official))

    def test_missing_or_wrong_receipt(self):
        for task in self.releases:
            receipt, result = self.fixture(task)
            (self.root / 'evaluation_protocol.json').unlink(missing_ok=True)
            for bad in (None, {}, dict(receipt, task='other'), dict(receipt, policy='Other/step1'),
                        dict(receipt, cases=[]), dict(receipt, checkpoint_sha256=digest(b'other'))):
                with self.subTest(task=task, receipt=bad), self.assertRaises(ValueError):
                    self.summarize(bad, result)

    def test_missing_or_malformed_digest_cannot_match_itself(self):
        for task in self.releases:
            for value in (None, '', 'abcd', 'z' * 64):
                receipt, result = self.fixture(task)
                receipt['checkpoint_sha256'] = result['binding']['checkpoint_sha256'] = value
                if task == 'A11':
                    result['model_sha256'] = value
                with self.subTest(task=task, value=value), self.assertRaises(ValueError):
                    self.summarize(receipt, result)

    def test_worker_must_bind_the_selected_policy_case_and_digest(self):
        for task in self.releases:
            receipt, result = self.fixture(task)
            binding = result['binding']
            for bad in (None, {}, dict(binding, checkpoint_sha256=digest(b'other')),
                        dict(binding, policy='Other/step1'), dict(binding, case='plain-002'),
                        dict(binding, inference_seed=42)):
                with self.subTest(task=task, binding=bad), self.assertRaises(ValueError):
                    self.summarize(receipt, dict(result, binding=bad))

    def test_a11_model_and_plan_checks_remain_enforced(self):
        receipt, result = self.fixture('A11')
        with self.assertRaises(ValueError):
            self.summarize(receipt, dict(result, model_sha256=digest(b'other')))
        (self.root / 'official.json').write_text('[]')
        with self.assertRaisesRegex(ValueError, 'Unexpected SHA-256'):
            self.summarize(receipt, result)
