"""b1: put the rice ball into the microwave and close the door.

Configuration: ``configs/tasks/b1.yaml`` (the layout, randomization and physics of the simulated expert dataset v2).
The task builds the scene, places the robot and the rice ball for a seed (L1 + L3, equal to the v2 episodes' starts),
starts with both hands open and the arms in the v2 dataset's neutral standing pose, and judges success. It has no
scripted expert here (the v2 episodes came from a separate collection pipeline); policies run through
``evaluation/runners/b1_policy_eval.py``.

Success (run_reward): the rice ball's centre inside the microwave's cooking cavity, touched by neither hand, the door
closed (within ``success.closed_deg``), the desk unmoved, standing. The measurements behind it (``rice_local``,
``in_cavity``, ``hands_touching_rice``, ``door_deg``) are public for the evaluation runner's stage events.
"""
import math

import numpy as np
from scipy.spatial.transform import Rotation

from humanoid_newton.env.task_env import TaskEnv
from humanoid_newton.expert.grasp import hand_contacts, object_bodies

# The v2 dataset's neutral standing reference (29 body joints, MJCF order: legs, waist, left arm, right arm): every
# v2 episode's start (layout source.json neutral.reference.full_body_row); the arms hang slightly forward and out.
NEUTRAL_BODY = (-.1, 0., 0., .3, -.2, 0., -.1, 0., 0., .3, -.2, 0., 0., 0., 0.,
                .2, .15, 0., -.18, 0., 0., 0., .2, -.15, 0., -.18, 0., 0., 0.)


class b1(TaskEnv):  # noqa: N801 (RoboDojo rule: class name == task id)
    read_contacts = True

    def play_expert(self) -> None:
        raise NotImplementedError('b1 has no scripted expert in this repository; see configs/tasks/b1.yaml')

    def start_upper_body(self):
        return list(NEUTRAL_BODY)

    # measurements -------------------------------------------------------------------------------------------------

    def rice_row(self):
        return object_bodies(self, self.config['expert']['object'])[0]

    def rice_position(self):
        """The rice ball's body origin (its geometric centre), world metres."""
        return np.asarray(self.scene.body_q()[self.rice_row()][:3], float)

    def rice_local(self, position=None):
        """A world point (default the rice ball's centre) in the microwave's own frame (its fixed layout pose)."""
        item = next(i for i in self.config['layout']['add_fixed_objects'] if i['name'] == 'microwave')
        rotation = Rotation.from_euler('xyz', item['rotation_deg'], degrees=True)
        point = self.rice_position() if position is None else np.asarray(position, float)
        return rotation.inv().apply(point - np.asarray(item['position_m'], float))

    def in_cavity(self, local, margin_m=0.):
        """``local`` (microwave frame) inside the cooking cavity box, widened by ``margin_m`` on every side."""
        success = self.config['success']
        return all(success[f'cavity_{k}_m'][0] - margin_m <= local[i] <= success[f'cavity_{k}_m'][1] + margin_m
                   for i, k in enumerate('xyz'))

    def hands_touching_rice(self):
        """{side: bool}: the hand's thumb, fingers or palm in contact with the rice ball (this control period)."""
        rows = object_bodies(self, self.config['expert']['object'])
        out = {}
        for side in ('left', 'right'):
            c = hand_contacts(self, side, rows)
            out[side] = bool(c['thumb'] or c['fingers'] or c['palm'])
        return out

    def door_deg(self):
        return math.degrees(float(self.scene.joint_q(self.config['expert']['door_joint'])))

    # reward -------------------------------------------------------------------------------------------------------

    def rice_in_cavity(self):
        local = self.rice_local()
        return self.reward.custom('rice_in_cavity', self.in_cavity(local), local_m=local.round(4).tolist())

    def released(self):
        touching = self.hands_touching_rice()
        return self.reward.custom('released', not any(touching.values()), touching=touching)

    def door_closed(self):
        deg = self.door_deg()
        return self.reward.custom('door_closed', abs(deg) <= self.config['success']['closed_deg'], door_deg=round(deg, 3))

    def task_state(self) -> dict:
        return dict(door_deg=self.door_deg())

    def run_reward(self) -> bool:
        reward = self.reward
        return reward.check([self.rice_in_cavity(), self.released(), self.door_closed(),
                             reward.props_unmoved(['b3_desk']), reward.standing()])

    def get_score(self) -> float:
        """50: the rice ball in the cavity; 100: also released, the door closed, the desk unmoved, standing."""
        reward = self.reward
        return reward.score([(50., [self.rice_in_cavity()]),
                             (100., [self.rice_in_cavity(), self.released(), self.door_closed(),
                                     reward.props_unmoved(['b3_desk']), reward.standing()])])
