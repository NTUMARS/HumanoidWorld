"""Measured environment/evaluator for the unnumbered EAI door greeting task.

Development control lives in evaluation/runners/eai_door_greet_demo.py until a natural,
continuous physical demonstration has been reviewed. This module never imports
prototype control or assigns door state during an episode.
"""
from __future__ import annotations

import math
import numpy as np
from pxr import Usd, UsdGeom
from scipy.spatial.transform import Rotation

from humanoid_newton.env.task_env import ExpertFailure, TaskEnv
from humanoid_newton.expert.grasp import opposed
from humanoid_newton.expert.hand_frames import inspire_web, FINGERS
from humanoid_newton.runtime.project_catalog import asset_file


class eai_door_greet(TaskEnv):  # noqa: N801
    read_contacts = True

    def start_upper_body(self):
        """Hold the requested resting arms during reset settling as well."""
        cfg = self.config['expert']
        if not cfg.get('keep_free_arm_resting', False):
            return None
        from humanoid_newton.env.robot import UPPER_BODY, sonic_default_upper_body
        reference = dict(zip(UPPER_BODY, sonic_default_upper_body(self.robot)))
        reference.update(cfg.get('empty_walk_joints', {}))
        reference.update(cfg['free_hand_joints'])
        return np.array([reference[name] for name in UPPER_BODY])

    def right_handle_contacts(self, *, require_force=False):
        """Only the actual inner shaft qualifies; pane contacts are not a grasp."""
        leaf = self.scene.body_index('kitchen_door/leaf')
        shape_labels = self.scene.model.shape_label
        pairs = (p for _, p in self.contacts.force_bearing_pairs()) if require_force else self.contacts.pairs
        touching = set()
        for pair in pairs:
            for mine, other, shape in ((pair.body_a, pair.body_b, pair.shape_b),
                                       (pair.body_b, pair.body_a, pair.shape_a)):
                if other != leaf or mine < 0 or not shape_labels[shape].endswith('/handle_inner'):
                    continue
                name = self.scene.labels[mine]
                if '/g1/right_hand_' in name:
                    touching.add(next((d for d in ('thumb', *FINGERS) if f'_hand_{d}' in name), 'palm'))
        return dict(thumb='thumb' in touching, fingers=sorted(touching & set(FINGERS)), palm='palm' in touching)

    def __init__(self, config, run=None):
        super().__init__(config, run)
        self.events = []
        self._start_props = None
        self._open_hold_since = None
        self._open_hold_duration = 0.
        self._gesture_since = None
        self._gesture_duration = 0.
        self._max_prop_displacement = 0.
        self._sample = {}
        self._follow_origin = None
        self._follow_max_lag = 0.

    def reset(self, seed, levels=()):
        self._start_props = None
        self.events, self._sample = [], {}
        self._gesture_since, self._gesture_duration = None, 0.
        self._open_hold_since, self._open_hold_duration = None, 0.
        self._max_prop_displacement = 0.
        self._follow_origin, self._follow_max_lag = None, 0.
        reset_observation = super().reset(seed, levels)
        leaf = self.scene.body_index('kitchen_door/leaf')
        self._start_props = {i: p.copy() for i, p in enumerate(self.scene.body_q())
                             if '/g1/' not in self.scene.labels[i] and i != leaf}
        self._gesture_palm_h = inspire_web('left').palm_normal_h
        self._hinge = np.array(next(o for o in self.scene.definition['fixed_objects']
                                   if o['name'] == 'kitchen_door')['position_m'])
        source = Usd.Stage.Open(str(asset_file(self.config['expert']['door_asset_id'], 'newton_usd')))
        points = np.asarray(UsdGeom.Mesh(source.GetPrimAtPath('/glass_door/leaf/front')).GetPointsAttr().Get())
        free_y = float(points[np.argmax(np.abs(points[:, 1])), 1])
        self._leaf_width = abs(free_y)
        self._leaf_outward_local = np.array([0., np.sign(free_y), 0.])
        self.on_period()
        return dict(self.get_obs(), randomization=reset_observation['randomization'])

    def on_period(self):
        if self._start_props is None:
            return
        angle = float(self.scene.joint_q('kitchen_door/physics/hinge'))
        leaf = self.scene.body_index('kitchen_door/leaf')
        loaded = opposed(self.right_handle_contacts(require_force=True))
        pos, quat = self.scene.body_pose('g1/left_hand_base_link')
        palm = Rotation.from_quat(np.r_[quat[1:], quat[0]]).apply(self._gesture_palm_h)
        elbow, _ = self.scene.body_pose('g1/left_elbow_link')
        wrist, _ = self.scene.body_pose('g1/left_wrist_roll_link')
        shoulder, _ = self.scene.body_pose('g1/left_shoulder_roll_link')
        _, torso_q = self.scene.body_pose('g1/torso_link')
        torso_r = Rotation.from_quat(np.r_[torso_q[1:], torso_q[0]]).as_matrix()
        forearm = np.asarray(wrist)-elbow
        forearm /= np.linalg.norm(forearm)
        upper_arm = np.asarray(elbow)-shoulder
        upper_arm /= np.linalg.norm(upper_arm)
        right_cos = float(forearm@(-torso_r[:, 1]))
        tilt = float(np.degrees(np.arcsin(np.clip(forearm[2], -1., 1.))))
        bend = float(np.degrees(np.arccos(np.clip(upper_arm@forearm, -1., 1.))))
        base, _ = self.scene.body_pose('g1/pelvis')
        leaf_pos, leaf_quat = self.scene.body_pose('kitchen_door/leaf')
        outward = Rotation.from_quat(np.r_[leaf_quat[1:], leaf_quat[0]]).apply(self._leaf_outward_local)
        side_projection = float((np.asarray(base)-leaf_pos)@outward)
        beside_leaf = side_projection >= self._leaf_width
        offset = np.asarray(base)[:2]-self._hinge[:2]
        left_open = bool(np.max(np.abs(self.robot.hand_q_rad()['left'])) <= .1)
        body_q = self.scene.body_q()
        displacement = max((np.linalg.norm(body_q[i][:3] - p[:3])
                            for i, p in self._start_props.items()), default=0.)
        self._max_prop_displacement = max(self._max_prop_displacement, float(displacement))
        now = self.scene.sim_time_s
        grasp_phase = self.stage in ('close_right_hand_on_handle', 'pull_door_and_step_aside',
                                      'welcome_with_left_hand')
        if loaded and grasp_phase and not self.events:
            self.events.append(dict(event='right_handle_grasped', time_s=now))
            self._follow_origin = (offset.copy(), angle)
        progress, lag = 0., 0.
        if self._follow_origin is not None:
            start, closed_angle = self._follow_origin
            progress = float(np.degrees(np.arctan2(start[0]*offset[1]-start[1]*offset[0], start@offset)))
            lag = abs(math.degrees(angle-closed_angle)-progress)
            if self.stage in ('start_body_with_right_grip', 'pull_door_and_step_aside',
                              'settle_right_grip_for_walking',
                              'finish_step_to_door_side', 'settle_beside_open_door',
                              'raise_left_hand_for_welcome', 'welcome_with_left_hand', 'hold_open_door'):
                self._follow_max_lag = max(self._follow_max_lag, lag)
        if loaded and angle >= math.radians(self.config['success']['door_open_deg']) and len(self.events) == 1:
            self.events.append(dict(event='door_pulled_inward', time_s=now))
        perform_welcome = self.config['expert'].get('perform_welcome', True)
        holding_open = (not perform_welcome and self.stage == 'hold_open_door' and loaded
                        and beside_leaf and lag <= self.config['success']['body_door_follow_max_lag_deg']
                        and angle >= math.radians(self.config['success']['door_open_deg']))
        if holding_open:
            self._open_hold_since = now if self._open_hold_since is None else self._open_hold_since
            self._open_hold_duration = now-self._open_hold_since
        else:
            self._open_hold_since, self._open_hold_duration = None, 0.
        if (holding_open and self._open_hold_duration >= self.config['success'].get('open_hold_s', 1.5)
                and len(self.events) == 2):
            self.events.append(dict(event='door_open_held', time_s=now))
        presenting = (perform_welcome and self.stage == 'welcome_with_left_hand' and loaded and left_open
                      and palm[2] >= self.config['success']['palm_up_min_cos']
                      and right_cos >= self.config['success']['gesture_forearm_right_min_cos']
                      and abs(tilt) <= self.config['success']['gesture_forearm_max_tilt_deg']
                      and bend >= self.config['success']['gesture_elbow_min_bend_deg']
                      and beside_leaf
                      and lag <= self.config['success']['body_door_follow_max_lag_deg']
                      and angle >= math.radians(self.config['success']['door_open_deg']))
        if presenting:
            self._gesture_since = now if self._gesture_since is None else self._gesture_since
            self._gesture_duration = max(self._gesture_duration, now - self._gesture_since)
        else:
            self._gesture_since = None
        if self._gesture_duration >= self.config['success']['gesture_hold_s'] and len(self.events) == 2:
            self.events.append(dict(event='left_hand_welcome_held', time_s=now))
        self._sample = dict(door_angle_deg=math.degrees(angle), right_opposing_contacts=loaded,
                            left_hand_open=left_open, left_palm_world=palm.tolist(),
                            perform_welcome=perform_welcome, open_hold_duration_s=self._open_hold_duration,
                            left_hand_position_m=list(pos), gesture_duration_s=self._gesture_duration,
                            left_forearm_right_cos=right_cos, left_forearm_tilt_deg=tilt,
                            left_elbow_bend_deg=bend, body_follow_progress_deg=progress,
                            body_door_lag_deg=lag, max_body_door_lag_deg=self._follow_max_lag,
                            body_beside_leaf=beside_leaf, body_along_leaf_m=side_projection,
                            source_leaf_width_m=self._leaf_width,
                            max_non_target_prop_displacement_m=self._max_prop_displacement)

    def task_state(self):
        return dict(self._sample, events=list(self.events), natural_motion_review='pending')

    def play_expert(self):
        raise ExpertFailure('Use the independent eai_door_greet development demo')

    def run_reward(self):
        welcome = self.config['expert'].get('perform_welcome', True)
        expected = ['right_handle_grasped', 'door_pulled_inward',
                    'left_hand_welcome_held' if welcome else 'door_open_held']
        return self.reward.check([
            self.reward.custom('ordered_door_greeting' if welcome else 'ordered_door_pull',
                               [e['event'] for e in self.events] == expected, events=self.events),
            self.reward.custom('right_retains_handle', self._sample.get('right_opposing_contacts', False)),
            self.reward.custom('body_followed_door', self._follow_max_lag <=
                               self.config['success']['body_door_follow_max_lag_deg'],
                               max_lag_deg=self._follow_max_lag),
            self.reward.custom('non_target_props_unmoved', self._max_prop_displacement == 0.,
                               displacement_m=self._max_prop_displacement),
            self.reward.standing(),
        ])
