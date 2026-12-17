"""Adapter boundary around the delivered SONIC PICO manager.

Wrap its input factory: the upstream factory spawns an unowned system service.
Add body-content freshness, initialization gating, robust elbow decomposition
and a default grasp gesture. Preserve the delivered SMPL and hand protocols.
This module runs in a separate SDK/Pinocchio environment, never in Newton.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import signal
import socket
import threading
import time


class BodyFreshnessReader:
    """Track body content independently of the SDK's head/controller clock.

    The client may repeat a cached skeleton with new global timestamps. Require
    one observed pose change before calibration and reject bit-identical body
    data after one second. This is a freeze heuristic, not tracker calibration.
    """

    def __init__(self, reader):
        self.reader = reader
        self._lock = threading.Lock()
        self._poses = None
        self._changed_at = None
        self._has_changed = False

    def start(self):
        self.reader.start()

    def stop(self):
        self.reader.stop()

    def get_timestamp_ns(self):
        return self.reader.get_timestamp_ns()

    def get_latest(self):
        import numpy as np
        with self._lock:
            sample = self.reader.get_latest()
            if sample is None:
                return None
            poses = sample['body_poses_np']
            if not valid_sample(sample, time.monotonic()):
                self._poses = None
                self._has_changed = False
                return sample
            if self._poses is None:
                self._poses = poses.copy()
                self._changed_at = sample['timestamp_monotonic']
            elif not np.array_equal(poses, self._poses):
                self._has_changed = True
                self._poses = poses.copy()
                self._changed_at = sample['timestamp_monotonic']
            return dict(sample, body_changed_at=self._changed_at,
                        body_motion_observed=self._has_changed)


def gripper_hand_modes():
    """Initialize both INSPIRE hands for direct trigger-controlled grasping."""
    from gear_sonic.utils.teleop.solver.hand.inspire_hand_gestures import (
        ControllerHandModeState, HandGestureMode,
    )
    state = ControllerHandModeState()
    for side in ('left', 'right'):
        setattr(state, side + '_mode', HandGestureMode.POWER_GRASP)
        setattr(state, side + '_previous_mode', HandGestureMode.POWER_GRASP)
    return state


class ControllerReadyButtons:
    """Ignore early ABXY presses until SONIC is initialized and all buttons released."""

    def __init__(self, ready_file: Path, read_buttons):
        self.ready_file = ready_file
        self.read_buttons = read_buttons
        self.armed = False

    def __call__(self, reader=None):
        buttons = self.read_buttons(reader)
        if not self.armed:
            if self.ready_file.is_file() and not any(buttons):
                self.armed = True
                print('SONIC ready: align calibration pose, then press A+B+X+Y once', flush=True)
            return False, False, False, False
        return buttons


def decompose_elbow_rotation(rotation_aa, axis):
    """SONIC's twist-inverse * rotation convention, including identity rotations.

    Inputs are Nx3 rotation vectors in radians and a unit twist axis; outputs
    are Nx4 wxyz quaternions. Reject non-finite data instead of inventing poses.
    """
    import numpy as np
    from scipy.spatial.transform import Rotation
    rotation_aa = np.asarray(rotation_aa, dtype=float)
    axis = np.asarray(axis, dtype=float)
    if (rotation_aa.ndim != 2 or rotation_aa.shape[1] != 3 or
            not np.isfinite(rotation_aa).all() or axis.shape != (3,) or
            not np.isfinite(axis).all() or not np.isclose(np.linalg.norm(axis), 1)):
        raise ValueError('Invalid elbow rotation or twist axis')
    rotation = Rotation.from_rotvec(rotation_aa)
    q = rotation.as_quat()
    twist = np.column_stack(((q[:, :3] @ axis)[:, None] * axis, q[:, 3]))
    norm = np.linalg.norm(twist, axis=1)
    # A pi swing perpendicular to the twist axis has no unique twist.
    twist[norm < 1e-8] = (0., 0., 0., 1.)
    twist /= np.linalg.norm(twist, axis=1)[:, None]
    swing = (Rotation.from_quat(twist).inv() * rotation).as_quat()
    return twist[:, [3, 0, 1, 2]], swing[:, [3, 0, 1, 2]]


def valid_sample(sample: dict | None, now: float) -> bool:
    """Require fresh 24x7 body poses: metres and nonzero xyzw quaternions."""
    return sample_status(sample, now)['tracking_ready']


def sample_status(sample: dict | None, now: float) -> dict:
    """Expose why tracking is unavailable instead of labelling every failure a timeout."""
    import numpy as np
    age = now - sample['timestamp_monotonic'] if sample else None
    reason = None
    if sample is None:
        reason = 'No body sample received'
    elif not 0 <= age < .5:
        reason = f'Body sample age {age:.3f} s (limit 0.5 s)'
    elif sample['body_poses_np'].shape != (24, 7):
        reason = f'Unexpected body shape: {sample["body_poses_np"].shape}'
    elif not np.isfinite(sample['body_poses_np']).all():
        reason = 'Body sample contains non-finite values'
    elif (np.linalg.norm(sample['body_poses_np'][:, 3:], axis=1) <= 1e-6).any():
        reason = 'Body sample contains zero-norm quaternions'
    elif sample.get('body_motion_observed') is False:
        reason = 'Waiting for body pose changes; move arms/legs to verify Full Body tracking'
    elif now - sample.get('body_changed_at', now) > 1.:
        reason = 'Body poses frozen for over 1 s despite incoming packets; check Full Body tracking'
    return dict(monotonic_time=now, tracking_ready=reason is None,
                tracking_error=reason, sample_age_s=age,
                body_pose_age_s=now - sample['body_changed_at'] if sample and 'body_changed_at' in sample else None,
                headset_timestamp_ns=sample.get('timestamp_ns', 0) if sample else 0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--check-device', action='store_true')
    parser.add_argument('--status', type=Path)
    parser.add_argument('--controller-ready', type=Path)
    parser.add_argument('--hand', choices=('inspire',), default='inspire')
    args = parser.parse_args()
    from gear_sonic.scripts import pico_manager_thread_server as manager
    from gear_sonic.utils.teleop import input_readers
    from gear_sonic.utils.teleop.solver.hand.inspire_hand_controller import InspireHandController
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize
    import xrobotoolkit_sdk as xrt
    import torch
    # Construct FK before declaring the runtime ready; imports alone miss assets.
    model = manager.ThreePointPose()
    model.close()
    manager.process_smpl_joints(torch.zeros(1, 69), torch.zeros(1, 3), torch.zeros(1, 3))
    if args.check:
        print(json.dumps(dict(runtime_ready=True, hand_transport='dfx', device_checked=False)))
        return
    with socket.create_connection(('127.0.0.1', 60061), timeout=2):
        pass
    if not args.check_device and args.status is None:
        parser.error('--status is required for streaming')
    if not args.check_device and args.controller_ready is None:
        parser.error('--controller-ready is required for streaming')
    reader = None
    stop = threading.Event()
    monitor = None
    original_factory = manager._init_input_source
    original_decompose = manager.decompose_rotation_aa
    original_buttons = manager.get_abxy_buttons
    original_hand_modes = manager.ControllerHandModeState
    try:
        xrt.init()
        reader = BodyFreshnessReader(input_readers.PicoReader())
        reader.start()
        if args.check_device:
            deadline = time.monotonic() + 3
            while time.monotonic() < deadline and not valid_sample(reader.get_latest(), time.monotonic()):
                time.sleep(.05)
            print(json.dumps(dict(runtime_ready=True,
                **sample_status(reader.get_latest(), time.monotonic()))))
            return

        def heartbeat():
            previous_error = object()
            while not stop.wait(.1):
                now = time.monotonic()
                sample = reader.get_latest()
                packet = sample_status(sample, now)
                # Log readiness transitions, not every increment of sample age.
                if packet['tracking_ready'] != previous_error:
                    print(f'PICO tracking: {packet["tracking_error"] or "ready"}', flush=True)
                    previous_error = packet['tracking_ready']
                temporary = args.status.with_suffix('.tmp')
                temporary.write_text(json.dumps(packet))
                temporary.replace(args.status)

        def input_factory(source, buffer_size):
            if source != 'xrt':
                raise ValueError('This adapter supports PICO only')
            print('Waiting for fresh full-body tracking; enable Full Body and Send on PICO', flush=True)
            while not valid_sample(reader.get_latest(), time.monotonic()):
                time.sleep(.1)
            return reader

        monitor = threading.Thread(target=heartbeat, daemon=True)
        monitor.start()
        manager._init_input_source = input_factory
        manager.decompose_rotation_aa = decompose_elbow_rotation
        manager.get_abxy_buttons = ControllerReadyButtons(args.controller_ready, original_buttons)
        manager.ControllerHandModeState = gripper_hand_modes
        print('Waiting for SONIC initialization; release ABXY buttons while models load', flush=True)
        def interrupt(*_):
            raise KeyboardInterrupt
        signal.signal(signal.SIGTERM, interrupt)
        # The manager initializes INSPIRE DDS once, on lo because hand_sim=True.
        manager.run_pico_manager(hand_type=args.hand, hand_sim=True, inspire_transport='dfx',
                                 zmq_feedback_host='127.0.0.1')
    finally:
        manager._init_input_source = original_factory
        manager.decompose_rotation_aa = original_decompose
        manager.get_abxy_buttons = original_buttons
        manager.ControllerHandModeState = original_hand_modes
        stop.set()
        if monitor:
            monitor.join(timeout=1)
        if reader:
            reader.stop()
        xrt.close()


if __name__ == '__main__':
    main()
