"""Independent trolley-to-box task with an experimental expert interface.

Displacement is measured in the trolley's initial forward frame, including
coasting. Unrelated dynamic bodies must retain their initial positions exactly.
"""
import numpy as np
from scipy.spatial.transform import Rotation

from humanoid_newton.env.task_env import TaskEnv
from humanoid_newton.env.robot import CONTROL_STEPS, UPPER_BODY, sonic_default_upper_body
from humanoid_newton.expert.trolley import TrolleyPushController
from humanoid_newton.runtime.project_catalog import asset_metadata
from .trolley_push_check import check_release, release_sample


class trolley_push(TaskEnv):  # noqa: N801
    read_contacts = True
    read_contact_impulses = True

    def __init__(self, config, run=None):
        run = dict(run or {})
        run.setdefault('arm_control','reference_pd')
        super().__init__(config, run)
        self._initial = None
        self.trolley_motion = None

    def start_upper_body(self):
        row = sonic_default_upper_body(self.robot)
        for side,sign in (('left',1.),('right',-1.)):
            for joint,value in self.config['expert'].get('start_arm_posture',{}).items():
                mirrored = joint in ('shoulder_roll','shoulder_yaw','wrist_roll','wrist_yaw')
                row[UPPER_BODY.index(f'{side}_{joint}_joint')] = value*(sign if mirrored else 1.)
        # A10 robot-state conditions (layout.robot_initial_joints_deg, degrees by joint name): hold them as the
        # reset's commanded arm posture, so the episode starts in that posture. Absent: unchanged.
        for name, degrees in self.config.get('layout', {}).get('robot_initial_joints_deg', {}).items():
            if name in UPPER_BODY:
                row[UPPER_BODY.index(name)] = np.radians(float(degrees))
        return row

    def reset(self, seed, levels=()):
        self._initial = None
        self.trolley_motion = None
        reset_obs = super().reset(seed, levels)
        cfg = self.config['expert']
        self.robot.set_swing_clearance(cfg.get('extra_swing_lift_m',0.),
            reference_height_m=cfg.get('swing_reference_height_m',.06),
            ramp_s=cfg.get('swing_reference_ramp_s',.08))
        self._frame = self.scene.body_index('objects/trolley/Frame')
        self._initial = np.array(self.scene.body_q(), float)
        self._forward = Rotation.from_quat(self._initial[self._frame, 3:]).apply([1., 0., 0.])
        self._alignment_body = self.scene.body_index('objects/'+cfg['alignment_reference'])
        self._alignment_position = self._initial[self._alignment_body,:3].copy()
        self._goal_distance_m = float((self._alignment_position-self._initial[self._frame,:3])@self._forward)
        self._alignment_reference_contact = False
        self._previous = self._initial[self._frame, :3].copy()
        self._prop_displacement = {}
        self._prop_rotation = {}
        self._interaction_joint_bounds = {}
        self._nonhand_contacts = set()
        self._speed = 0.
        self._forward_speed = 0.
        self._max_wrist = 0.
        self._pushed_by_hands = False
        self._active_hands_pushed = False
        self._bad_contact = False
        self._release_samples = []
        return dict(self.get_obs(), randomization=reset_obs['randomization'])

    def on_period(self):
        if self._initial is None:
            return
        lift = getattr(self.robot,'swing_clearance',None)
        fallback = (lift.last or {}).get('fallback') if lift is not None else None
        if fallback and fallback not in self.notices:
            self.notices.append(fallback)
        poses = np.array(self.scene.body_q(), float)
        position = poses[self._frame, :3]
        self._speed = float(np.linalg.norm(position-self._previous)/(self.scene.dt_s*CONTROL_STEPS))
        self._forward_speed = float((position-self._previous)@self._forward/(self.scene.dt_s*CONTROL_STEPS))
        self._previous = position.copy()
        for i, label in enumerate(self.scene.labels):
            if '/g1/' in label or '/objects/trolley/' in label:
                continue
            d = float(np.linalg.norm(poses[i, :3]-self._initial[i, :3]))
            self._prop_displacement[label] = max(self._prop_displacement.get(label, 0.), d)
            angle = (0. if np.array_equal(poses[i, 3:], self._initial[i, 3:]) else
                     (Rotation.from_quat(poses[i, 3:])*Rotation.from_quat(self._initial[i, 3:]).inv()).magnitude())
            self._prop_rotation[label] = max(self._prop_rotation.get(label, 0.), float(angle))
        values = dict(zip(self.robot.names, self.robot.obs['body_q']))
        self._max_wrist = max(self._max_wrist, *(abs(float(values[f'{s}_wrist_{j}_joint']))
                                               for s in ('left', 'right') for j in ('pitch', 'yaw')))
        if self.stage not in (None, 'open_hands', 'approach_sonic_default'):
            for name, value in values.items():
                if any(part in name for part in ('_shoulder_', '_elbow_', '_wrist_')):
                    bounds = self._interaction_joint_bounds.setdefault(name, [float(value), float(value)])
                    bounds[0], bounds[1] = min(bounds[0], float(value)), max(bounds[1], float(value))
        trolley = {i for i, label in enumerate(self.scene.labels) if '/objects/trolley/' in label}
        hands = set()
        for _, pair in self.contacts.force_bearing_pairs():
            if self._alignment_body in (pair.body_a,pair.body_b):
                other = pair.body_b if pair.body_a==self._alignment_body else pair.body_a
                if other>=0 and ('/g1/' in self.scene.labels[other] or other in trolley):
                    self._alignment_reference_contact = True
            if pair.body_a not in trolley and pair.body_b not in trolley:
                continue
            other = pair.body_b if pair.body_a in trolley else pair.body_a
            if other < 0 or '/g1/' not in self.scene.labels[other]:
                continue
            label = self.scene.labels[other]
            if '_hand_' not in label:
                self._bad_contact = True
                self._nonhand_contacts.add(label)
            else:
                hands.add('left' if '/left_' in label else 'right')
        self._pushed_by_hands |= len(hands) == 2 and self.stage == 'push'
        if self.contact_impulses is not None:
            self._alignment_reference_contact |= (
                self.contact_impulses['body_mean_force_n'].get(self.scene.labels[self._alignment_body],0.)>0.)
            for label in self.contact_impulses['body_mean_force_n']:
                if '/g1/' not in label:
                    continue
                if '_hand_' not in label:
                    self._bad_contact = True
                    self._nonhand_contacts.add(label)
                else:
                    hands.add('left' if '/left_' in label else 'right')
            self._pushed_by_hands |= len(hands) == 2 and self.stage == 'push'
        self._active_hands_pushed |= (set(self.config['expert'].get('hands',('left','right'))) <= hands
                                     and self.stage == 'push')
        forces = getattr(self.robot.arm_override,'last_forces',{}) or {}
        self._release_samples.append(release_sample(time_s=self.scene.sim_time_s, stage=self.stage,
            cart_pose=poses[self._frame], box_position=poses[self._alignment_body,:3],
            hand_commands=self.robot.hand_cmd(), hand_q_rad=self.robot.hand_q_rad(),
            mean_force_n=(self.contact_impulses or {}).get('mean_force_n',{}),
            arm_force_active=any(np.any(row['force_reference_world_n']) for row in forces.values())))

    def release_check(self):
        return check_release(self._release_samples, self._initial[self._frame], self.config['success'])

    def quality_summary(self):
        delta = np.asarray(self.scene.body_q()[self._frame, :3])-self._initial[self._frame, :3]
        return dict(forward_displacement_m=float(delta@self._forward),
                    alignment_reference=self.config['expert']['alignment_reference'],
                    alignment_reference_position_world_m=self._alignment_position.tolist(),
                    goal_forward_displacement_m=self._goal_distance_m,
                    alignment_error_m=float(delta@self._forward)-self._goal_distance_m,
                    alignment_reference_contact=self._alignment_reference_contact,
                    lateral_displacement_m=float(np.linalg.norm(delta[:2]-(delta@self._forward)*self._forward[:2])),
                    trolley_speed_mps=self._speed, trolley_forward_speed_mps=self._forward_speed,
                    max_wrist_pitch_yaw_rad=self._max_wrist,
                    both_hands_pushed=self._pushed_by_hands, nonhand_robot_contact=self._bad_contact,
                    active_hands_pushed=self._active_hands_pushed,
                    nonhand_robot_contact_links=sorted(self._nonhand_contacts),
                    interaction_joint_bounds_rad=self._interaction_joint_bounds,
                    prop_displacement_m=self._prop_displacement, prop_rotation_rad=self._prop_rotation)

    def task_state(self):
        if self._initial is None:
            return {}
        return dict(self.quality_summary(), natural_motion_review='pending', expert_qualified=False)

    def frame_state(self):
        result = super().frame_state()
        result['contact_impulses'] = self.contact_impulses
        if self._initial is not None:
            result['trolley_quality'] = self.quality_summary()
        result['trolley_control'] = dict(
            docking=getattr(self.trolley_motion,'docking_evidence',None),
            object_hand_interaction_active=getattr(self.trolley_motion,'object_hand_interaction_active',False),
            bias_frozen=getattr(self.trolley_motion,'bias_frozen',False),
            velocity_push_active=getattr(self.trolley_motion,'velocity_push_active',False),
            push_force_reference_n=getattr(self.trolley_motion,'push_force_reference',None),
            release=getattr(self.trolley_motion,'release_evidence',None))
        return result

    def run_reward(self):
        q, cfg = self.quality_summary(), self.config['success']
        return self.reward.check([
            self.reward.custom('alongside_box', abs(q['alignment_error_m']) <= cfg['distance_tolerance_m']),
            self.reward.custom('reference_clear', not q['alignment_reference_contact']),
            self.reward.custom('straight', q['lateral_displacement_m'] <= cfg['lateral_tolerance_m']),
            self.reward.custom('stopped', q['trolley_speed_mps'] <= cfg['stopped_speed_mps']),
            self.reward.custom('released_at_box', self.release_check()['passed']),
            self.reward.custom('active_hands_pushed', q['active_hands_pushed']),
            self.reward.custom('hands_only', not q['nonhand_robot_contact']),
            self.reward.custom('props_unmoved', all(v == 0. for v in q['prop_displacement_m'].values())
                               and all(v <= np.finfo(np.float32).eps for v in q['prop_rotation_rad'].values())),
            self.reward.standing(),
        ])

    def play_expert(self):
        instance = next(i for i in self.config['layout']['add_instances'] if i['name']=='trolley')
        self.trolley_motion = TrolleyPushController(self,frame_body=self._frame,
            initial_pose=self._initial[self._frame],asset=asset_metadata(instance['asset_id']),
            measure_cart=self.quality_summary,goal_distance_m=self._goal_distance_m)
        self.trolley_motion.play_expert()
