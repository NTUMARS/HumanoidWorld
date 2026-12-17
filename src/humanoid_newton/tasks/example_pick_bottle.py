"""example_pick_bottle: grasp the tea bottle on the counter with the right hand and lift it (skill test, v2 example).

Configuration: ``configs/tasks/example_pick_bottle.yaml``. The expert opens both hands, then runs ``expert.grasp``: the
mandatory INSPIRE sequence (open with the thumb rotated fully, cuRobo transit to the pre-grasp, straight
approach to the thumb-index web pose, stop, close, opposed contacts, lift check) and holds the bottle up for a second.
Success: the bottle held by opposed thumb and finger contacts, raised at least ``success.lift_min_m``, the fridge and
the counter's cabinets unmoved, standing.
"""
import json

import numpy as np

from humanoid_newton.env.robot import CONTROL_STEPS
from humanoid_newton.env.task_env import TaskEnv
from humanoid_newton.expert import hands_open
from humanoid_newton.expert.grasp import grasp, hand_contacts, object_bodies, opposed

HOLD_S = 1.  # holding the bottle up at the end, arm still streamed
NEARBY_PROPS = ('refrigerator', 'lower_cabinets_left_3')


def _plain(value):
    return value.tolist() if isinstance(value, np.ndarray) else float(value)


class example_pick_bottle(TaskEnv):  # noqa: N801 (RoboDojo rule: class name == task id)
    read_contacts = True  # the grasp is confirmed by opposed contacts

    def play_expert(self) -> None:
        expert = self.config['expert']
        self.grasp_record = {}
        try:
            self.stage = 'open_hands'
            hands_open(self)
            grasp(self, expert['object'], expert['hand'], object_radius_m=expert.get('object_radius_m'),
                  grasp_height_m=expert['grasp_height_m'], lift_m=expert['lift_m'], record=self.grasp_record)
            self.stage = 'hold'
            self.control_period(int(round(HOLD_S/(CONTROL_STEPS*self.scene.dt_s))))
        finally:  # evidence of the skill's steps, also when one fails
            if self.out_dir is not None:
                (self.out_dir/'grasp_record.json').write_text(json.dumps(self.grasp_record, indent=1, default=_plain))

    def run_reward(self) -> bool:
        expert, reward = self.config['expert'], self.reward
        contacts = hand_contacts(self, expert['hand'], object_bodies(self, expert['object']))
        return reward.check([reward.custom('held', opposed(contacts), **contacts),
                             reward.body_raised(expert['object'], self.config['success']['lift_min_m']),
                             reward.props_unmoved(list(NEARBY_PROPS)), reward.standing()])

    def get_score(self) -> float:
        """50: held by opposed contacts; 100: also lifted, nothing else moved, standing."""
        expert, reward = self.config['expert'], self.reward

        def held():
            contacts = hand_contacts(self, expert['hand'], object_bodies(self, expert['object']))
            return reward.custom('held', opposed(contacts), **contacts)
        return reward.score([(50., [held()]),
                             (100., [held(), reward.body_raised(expert['object'], self.config['success']['lift_min_m']),
                                     reward.props_unmoved(list(NEARBY_PROPS)), reward.standing()])])
