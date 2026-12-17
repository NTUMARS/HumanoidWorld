"""B8 development stage: pick up the block proxy. Full wiping success remains unimplemented."""
import json

import numpy as np

from humanoid_newton.env.task_env import TaskEnv
from humanoid_newton.expert import hands_open
from humanoid_newton.expert.box_pick import measured_box, pick_box
from humanoid_newton.expert.grasp import hand_contacts, object_bodies, opposed
from humanoid_newton.expert.manipulation_object import manipulation_object


class b8(TaskEnv):  # noqa: N801 (class name == task id)
    read_contacts = True

    def reset(self, seed, levels=()):
        # Reward state belongs to reset, so it also works for an external policy without play_expert().
        self._pickup_start = None
        observation = super().reset(seed, levels)
        self._manipulation_objects = {}
        self._pickup_target_start = manipulation_object(self, self.config['expert']['object']).frame()[0].copy()
        self._pickup_start = self.scene.body_q().copy()
        self._pickup_props = [i for i, name in enumerate(self.scene.labels)
                              if '/g1/' not in name and self.config['expert']['object'] not in name.split('/')]
        self._pickup_prop_motion = dict(max_displacement_m=0., body=None)
        return observation

    def play_expert(self) -> None:
        self.grasp_record = {}
        try:
            self.stage = 'open_hands'
            hands_open(self)
            pick_box(self, self.config['expert'], self.grasp_record,
                     target=manipulation_object(self, self.config['expert']['object']))
        finally:
            self.grasp_record['props'] = dict(self._pickup_prop_motion)
            if self.out_dir is not None:
                (self.out_dir/'grasp_record.json').write_text(json.dumps(
                    self.grasp_record, indent=2, default=lambda value: value.tolist()
                    if isinstance(value, np.ndarray) else float(value)))

    def on_period(self) -> None:
        if getattr(self, '_pickup_start', None) is None:
            return
        displacement = np.linalg.norm(self.scene.body_q()[self._pickup_props, :3]
                                      - self._pickup_start[self._pickup_props, :3], axis=1)
        index = int(np.argmax(displacement))
        if displacement[index] > self._pickup_prop_motion['max_displacement_m']:
            self._pickup_prop_motion = dict(max_displacement_m=float(displacement[index]),
                                            body=self.scene.labels[self._pickup_props[index]])

    def _pickup_checks(self):
        expert = self.config['expert']
        target = manipulation_object(self, expert['object'])
        contacts = target.contacts(expert['hand'])
        props = self._pickup_prop_motion
        # A flipped bottom-centred box can raise its body origin while still resting on the table.
        # Compare collider centres instead, independently of the expert's telemetry.
        rise = float(target.frame()[0][2]-self._pickup_target_start[2])
        return [self.reward.custom('pickup_held', opposed(contacts), **contacts),
                self.reward.custom('pickup_raised', rise >= self.config['success']['pickup_lift_min_m'],
                                   center_rise_m=rise, min_rise_m=self.config['success']['pickup_lift_min_m']),
                self.reward.custom('pickup_props_unmoved', props.get('max_displacement_m') == 0., **props),
                self.reward.standing()]

    def run_reward(self) -> bool:
        return self.reward.check([*self._pickup_checks(), self.reward.custom(
            'cleaning_model_implemented', False, reason='Only the pickup development stage is implemented')])

    def get_score(self) -> float:
        return self.reward.score([(25., self._pickup_checks())])
