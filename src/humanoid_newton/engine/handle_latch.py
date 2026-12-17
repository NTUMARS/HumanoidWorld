"""Measured-handle door latch for the Newton 1.5.1 / MuJoCo Warp backend.

The source Office runtime changes the hinge's limits after measuring handle
rotation. This adapter applies the same state machine to native solver limits
before each substep. It supplies no opening drive, object force or pose write.
"""
import math

import numpy as np
import warp as wp


FIELDS = {'kind', 'joint', 'handle_joint', 'closed_rad', 'handle_rest_rad',
          'unlatch_angle_rad', 'relatch_tolerance_rad', 'locked_slack_rad',
          'limits_rad', 'initial_latched', 'reference'}


def validate_handle_latch(spec):
    """Validate the SI-unit asset declaration before resolving model joint paths."""
    if (not isinstance(spec, dict) or set(spec) - FIELDS
            or not FIELDS - {'reference'} <= set(spec) or spec['kind'] != 'handle_latch'):
        raise ValueError(f'Handle latch needs fields {sorted(FIELDS)}: {spec}')
    for name in ('joint', 'handle_joint'):
        value = spec[name]
        if (not isinstance(value, str) or not value or value.startswith('/')
                or '..' in value.split('/')):
            raise ValueError(f'Handle latch requires relative joint paths: {spec}')
    limits = spec['limits_rad']
    scalars = [spec[k] for k in ('closed_rad', 'handle_rest_rad', 'unlatch_angle_rad',
                                'relatch_tolerance_rad', 'locked_slack_rad')]
    if (not isinstance(limits, list) or len(limits) != 2
            or any(type(v) not in (float, int) or not math.isfinite(v) for v in scalars + limits)
            or type(spec['initial_latched']) is not bool):
        raise ValueError(f'Handle latch requires finite numbers and an initial latch flag: {spec}')
    if not (limits[0] < limits[1] and limits[0] <= spec['closed_rad'] <= limits[1]
            and spec['unlatch_angle_rad'] > 0
            and 0 < spec['locked_slack_rad'] < spec['relatch_tolerance_rad']
            and spec['joint'] != spec['handle_joint']):
        raise ValueError(f'Handle latch parameters out of range: {spec}')


def handle_latch_state(hinge_rad, handle_rad, latched, spec):
    """Source-compatible reference: turn unlocks; returned handle at closed leaf locks."""
    if abs(handle_rad - spec['handle_rest_rad']) >= spec['unlatch_angle_rad']:
        return False
    if abs(hinge_rad - spec['closed_rad']) <= spec['relatch_tolerance_rad']:
        return True
    return bool(latched)


@wp.kernel
def _handle_latch(q: wp.array(dtype=wp.float32), q_indices: wp.array2d(dtype=wp.int32),
                  joint_ids: wp.array(dtype=wp.int32), params: wp.array2d(dtype=wp.float32),
                  latched: wp.array(dtype=wp.int32), ranges: wp.array2d(dtype=wp.vec2)):
    i = wp.tid()
    leaf = q[q_indices[i, 0]]
    handle = q[q_indices[i, 1]]
    locked = latched[i]
    if wp.abs(handle - params[i, 1]) >= params[i, 2]:
        locked = 0
    elif wp.abs(leaf - params[i, 0]) <= params[i, 3]:
        locked = 1
    latched[i] = locked
    bounds = wp.vec2(params[i, 5], params[i, 6])
    if locked == 1:
        bounds = wp.vec2(params[i, 0] - params[i, 4], params[i, 0] + params[i, 4])
    ranges[0, joint_ids[i]] = bounds


@wp.kernel
def _restore_handle_latches(joint_ids: wp.array(dtype=wp.int32), params: wp.array2d(dtype=wp.float32),
                            initial: wp.array(dtype=wp.int32), latched: wp.array(dtype=wp.int32),
                            ranges: wp.array2d(dtype=wp.vec2)):
    i = wp.tid()
    latched[i] = initial[i]
    bounds = wp.vec2(params[i, 5], params[i, 6])
    if initial[i] == 1:
        bounds = wp.vec2(params[i, 0] - params[i, 4], params[i, 0] + params[i, 4])
    ranges[0, joint_ids[i]] = bounds


class HandleLatches:
    """Single-world fixture latches, capture-safe and independent of robot controls.

    Newton's exported joint names replace ``/`` with ``_`` (versioned exporter
    ``solver_mujoco.py``). MuJoCo Warp stores ``jnt_range`` as world x joint vec2;
    changing that buffer is visible to a captured solver graph. The joint must
    already be compiled with finite unlocked limits so the limited-joint list
    contains it. Only the selected hinge range is ever modified.
    """

    def __init__(self, model, solver, specs):
        from newton import JointType

        if model.world_count != 1 or solver.use_mujoco_cpu:
            raise ValueError('Handle latch requires the single-world MuJoCo Warp backend')
        labels = list(model.joint_label)
        starts = model.joint_q_start.numpy()
        kinds = model.joint_type.numpy()
        rows, native, parameters, initial = [], [], [], []
        for spec in specs:
            ids = []
            for key in ('joint_path', 'handle_joint_path'):
                if labels.count(spec[key]) != 1:
                    raise ValueError(f'Handle latch joint must resolve exactly once: {spec[key]}')
                joint = labels.index(spec[key])
                if kinds[joint] != JointType.REVOLUTE or starts[joint + 1] - starts[joint] != 1:
                    raise ValueError(f'Handle latch requires scalar revolute joints: {spec[key]}')
                ids.append(int(starts[joint]))
            name = spec['joint_path'].replace('/', '_')
            native_joint = solver.mj_model.joint(name).id
            if not solver.mj_model.jnt_limited[native_joint] or native_joint in native:
                raise ValueError(f'Handle latch needs a unique compiled limited hinge: {name}')
            rows.append(ids)
            native.append(native_joint)
            parameters.append([spec['closed_rad'], spec['handle_rest_rad'], spec['unlatch_angle_rad'],
                               spec['relatch_tolerance_rad'], spec['locked_slack_rad'], *spec['limits_rad']])
            initial.append(int(spec['initial_latched']))
        device = model.device
        self.count = len(specs)
        self.joints = [s['joint_path'] for s in specs]
        self.q_indices = wp.array(np.asarray(rows, np.int32).reshape(-1, 2), dtype=wp.int32, device=device)
        self.joint_ids = wp.array(native, dtype=wp.int32, device=device)
        self.params = wp.array(np.asarray(parameters, np.float32).reshape(-1, 7), dtype=wp.float32, device=device)
        self.initial = wp.array(initial, dtype=wp.int32, device=device)
        self.state = wp.array(initial, dtype=wp.int32, device=device)
        self.ranges = solver.mjw_model.jnt_range
        self.reset()

    def reset(self):
        """Restore source initial latch flags/ranges after task start-state restoration."""
        if self.count:
            wp.launch(_restore_handle_latches, self.count,
                      inputs=[self.joint_ids, self.params, self.initial],
                      outputs=[self.state, self.ranges], device=self.params.device)

    def latched(self):
        return [bool(v) for v in self.state.numpy()]

    def apply(self, state):
        if self.count:
            wp.launch(_handle_latch, self.count,
                      inputs=[state.joint_q, self.q_indices, self.joint_ids, self.params],
                      outputs=[self.state, self.ranges], device=self.params.device)
