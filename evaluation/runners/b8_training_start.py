"""Restore the observed robot posture from frame 0 of a B8 training export."""

import hashlib
import json

import numpy as np
from scipy.spatial.transform import Rotation

from humanoid_newton.env.robot import INSPIRE_ORDER, inspire_to_sim
from humanoid_newton.env.scene import quat_wxyz_to_xyzw, quat_xyzw_to_wxyz

HAND_KEYS = {side: f'observation.inspire_{side}_hand_state' for side in ('left', 'right')}


class TrainingFrameZero:
    def __init__(self, dataset, episode):
        import pyarrow.parquet as pq

        info = json.loads((dataset / 'meta/info.json').read_text())
        self.episode = episode
        self.source = dataset / info['data_path'].format(episode_index=episode,
                                                        episode_chunk=episode // info['chunks_size'])
        columns = ['episode_index', 'frame_index', 'observation.state',
                   'observation.root_orientation', *HAND_KEYS.values()]
        batches = pq.ParquetFile(self.source).iter_batches(batch_size=1, columns=columns)
        frame = next(batches).to_pylist()[0]
        if (frame['episode_index'], frame['frame_index']) != (episode, 0):
            raise ValueError(f'Expected training episode {episode}, frame 0')
        features = info['features']
        self.joints = dict(zip(features['observation.state']['names'][:29],
                               frame['observation.state'][:29], strict=True))
        self.pelvis_wxyz = np.asarray(frame['observation.root_orientation'], dtype=float)
        self.hands = {}
        for side, key in HAND_KEYS.items():
            if features[key]['names'] != [f'{side}_{channel}' for channel in INSPIRE_ORDER]:
                raise ValueError(f'Unexpected training DFX6 order for {side}')
            self.hands[side] = np.asarray(frame[key], dtype=float)
        if (len(self.joints) != 29 or not np.isfinite(list(self.joints.values())).all()
                or self.pelvis_wxyz.shape != (4,) or not np.isclose(np.linalg.norm(self.pelvis_wxyz), 1.)
                or not all(hand.shape == (6,) and np.all((.99 <= hand) & (hand <= 1.))
                           for hand in self.hands.values())):
            raise ValueError('Expected a finite B8 training pose with both hands open')
        with self.source.open('rb') as stream:
            self.source_sha256 = hashlib.file_digest(stream, 'sha256').hexdigest()

    def restore(self, env):
        scene, robot = env.scene, env.robot
        q = scene.host('joint_q').copy()
        qd = scene.host('joint_qd').copy()
        pelvis = scene.body_index('g1/pelvis')
        start = int(scene._q_start[scene._free[pelvis]])
        world_xyz, old_wxyz = robot.pelvis_pose()
        np.testing.assert_allclose(q[start:start + 3], world_xyz, rtol=0, atol=1e-6)
        np.testing.assert_allclose(quat_xyzw_to_wxyz(q[start + 3:start + 7]), old_wxyz, rtol=0, atol=1e-6)
        pelvis_xyzw = quat_wxyz_to_xyzw(self.pelvis_wxyz)
        q[start + 3:start + 7] = pelvis_xyzw

        names = robot.view.groups['body']
        if set(names) != self.joints.keys():
            raise ValueError('Training and runtime body-joint names differ')
        targets = np.array([self.joints[name] for name in names])
        body_indices = [scene.joint_q_index(f'g1/{name}') for name in names]
        q[body_indices] = targets
        for side, values in self.hands.items():
            indices = [scene.joint_q_index(f'g1/{name}') for name in robot.view.groups[f'{side}_hand']]
            # Measured DFX6 includes compliance in the actuator.
            q[indices] = inspire_to_sim(values) - robot._drive.offset[side]

        scene.write_joint_state(q, qd)
        # Refresh the policy observation while retaining the warm-up command and controller state.
        robot.obs = robot.view.prepare_obs()
        robot._hand_state = None
        actual_xyz, actual_wxyz = robot.pelvis_pose()
        actual_body = robot.obs['body_q']
        actual_hands = robot.hand_state()
        target = Rotation.from_quat(pelvis_xyzw)
        actual = Rotation.from_quat(quat_wxyz_to_xyzw(actual_wxyz))
        orientation_error_deg = float(np.rad2deg((actual * target.inv()).magnitude()))
        hand_errors = {side: float(np.max(np.abs(actual_hands[side] - values)))
                       for side, values in self.hands.items()}
        np.testing.assert_array_equal(scene.host('joint_q'), q)
        np.testing.assert_array_equal(scene.host('joint_qd'), qd)
        np.testing.assert_allclose(actual_xyz, world_xyz, rtol=0, atol=1e-6)
        np.testing.assert_allclose(actual_body, targets, rtol=0, atol=1e-7)
        if orientation_error_deg > 1e-5 or max(hand_errors.values()) > 1e-6:
            raise ValueError('Restored training pose differs at the policy boundary')

        return dict(
            episode=self.episode, frame=0, parquet=str(self.source), parquet_sha256=self.source_sha256,
            preserved_standard_warmup_root_xyz=actual_xyz.tolist(), preserved_standard_warmup_velocities=True,
            preserved_passive_hand_joints=True, body_joint_names=names, body_joint_native_indices=body_indices,
            body_error_max_deg=float(np.max(np.abs(np.rad2deg(actual_body - targets)))),
            pelvis_wxyz=actual_wxyz.tolist(), pelvis_orientation_error_deg=orientation_error_deg,
            measured_dfx6={side: values.tolist() for side, values in actual_hands.items()},
            dfx6_error_max=hand_errors,
        )
