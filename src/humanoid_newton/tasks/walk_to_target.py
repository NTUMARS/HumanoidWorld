"""walk_to_target: walk from the start to a marked pose and stop (example and template v2 task).

Configuration: ``configs/tasks/walk_to_target.yaml`` (``expert.target_xy_m``, ``expert.target_yaw_deg``,
``expert.speed_mps``, ``success.radius_m``, ``success.yaw_tol_deg``). The expert walks empty-handed with both hands
open (verified), heads for the target with SONIC's slow walk, stops on the measured pelvis, turns to the target heading
and stands. Success: the pelvis within ``radius_m`` of the target, the heading within ``yaw_tol_deg``, standing.
"""
from humanoid_newton.env.task_env import TaskEnv
from humanoid_newton.expert import hands_open, stand, walk_to

FINAL_STAND_S = 1.  # standing still at the end, so the episode ends at rest


class walk_to_target(TaskEnv):  # noqa: N801 (RoboDojo rule: class name == task id)
    def play_expert(self) -> None:
        expert, success = self.config['expert'], self.config['success']
        self.stage = 'open_hands'
        hands_open(self)
        self.stage = 'walk'
        self.walk_result = walk_to(self, expert['target_xy_m'], expert['target_yaw_deg'], expert['speed_mps'],
                                   radius_m=success['radius_m'], yaw_tol_deg=success['yaw_tol_deg'])
        self.stage = 'stand'
        stand(self, FINAL_STAND_S)

    def run_reward(self) -> bool:
        expert, success, reward = self.config['expert'], self.config['success'], self.reward
        return reward.check([reward.body_within('pelvis', expert['target_xy_m'], success['radius_m']),
                             reward.heading_within(expert['target_yaw_deg'], success['yaw_tol_deg']),
                             reward.standing()])

    def get_score(self) -> float:
        """50: standing at the target; 100: also facing the target heading."""
        expert, success, reward = self.config['expert'], self.config['success'], self.reward

        def reached():
            return reward.body_within('pelvis', expert['target_xy_m'], success['radius_m'])
        return reward.score([(50., [reached(), reward.standing()]),
                             (100., [reached(), reward.heading_within(expert['target_yaw_deg'], success['yaw_tol_deg']),
                                     reward.standing()])])
