"""Native A2 evaluation task with the frozen collection layout and measured checker.

Expert planning is deliberately absent from policy execution. Recorded expert
commands and learned policies both execute through the shared SONIC interface.
"""
import numpy as np
from humanoid_newton.assets.household_props import CERAMIC_TUMBLER_HALF_EXTENTS_M
from humanoid_newton.env.robot import ARMS_DOWN_RAD, UPPER_BODY
from humanoid_newton.env.task_env import TaskEnv
from humanoid_newton.expert.hand_frames import OPEN_THUMB_OPPOSED
from humanoid_newton.tasks.a2_checker import A2Observation, check


class a2_cup_to_tray(TaskEnv):
    read_contacts = True

    def start_hands(self):
        return super().start_hands()[0], OPEN_THUMB_OPPOSED

    def start_upper_body(self):
        default = [ARMS_DOWN_RAD.get(name, 0.) for name in UPPER_BODY]
        value = np.asarray(self.run.get('a2_initial_upper', default), float)
        if value.shape != (len(UPPER_BODY),) or not np.isfinite(value).all():
            raise ValueError('A2 initial upper-body pose must match the registered joint order')
        return value.tolist()

    def _body(self, name):
        matches = [i for i, label in enumerate(self.scene.labels) if f'/objects/{name}' in label]
        if len(matches) != 1:
            raise ValueError(f'Expected one rigid {name} body, found {matches}')
        return matches[0]

    def measured_check(self):
        if self.contacts is None or self.contacts.overflow:
            raise RuntimeError('A2 checker requires a complete native contact snapshot')
        cup, tray = self._body('tumbler'), self._body('tray')
        bodies = self.scene.body_q()
        start = self.reward._start_body_q()
        contacts = {p.body_b if p.body_a == cup else p.body_a
                    for p in self.contacts.pairs if cup in (p.body_a, p.body_b)}
        def pose(name):
            p, q = self.scene.body_pose(name)
            return [*p, *q]
        velocity = self.scene.host('body_qd')[cup]
        obs = A2Observation(pose('tumbler'), pose('tray'), velocity[:3].tolist(), velocity[3:].tolist(),
            tray in contacts, any(i >= 0 and '/g1/' in self.scene.labels[i] for i in contacts),
            float(np.linalg.norm(bodies[tray,:3]-start[tray,:3])), float(self.robot.pelvis_pose()[0][2]))
        scale = float(self.run.get('a2_object_scale', 1.))
        return check(obs, self.config['success'], cup_half_height_m=float(CERAMIC_TUMBLER_HALF_EXTENTS_M[2])*scale)

    def run_reward(self):
        result = self.measured_check()
        self.last_a2_check = result
        return self.reward.check([self.reward.custom(k, v, **result['measured'])
                                  for k, v in result['predicates'].items()])
