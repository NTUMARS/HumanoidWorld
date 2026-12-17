"""Agent input policy, independent of the evaluator's complete physics evidence.

This is an input contract for trusted local agents, not a process/file sandbox.
Native poses use metres and xyzw quaternions; proprioceptive IMU uses wxyz.
"""
import argparse
from copy import deepcopy

import numpy as np

from .task_predicates import rotation_xyzw, vector

PROPRIOCEPTION_FIELDS = {
    'body_q', 'body_dq', 'body_tau_est', 'left_hand_q', 'left_hand_dq',
    'left_hand_tau_est', 'right_hand_q', 'right_hand_dq', 'right_hand_tau_est',
    'secondary_imu_quat', 'time',
}
CHECKER_FIELDS = {
    'task_id', 'display_id', 'stage_id', 'current_stage', 'ready_stages',
    'current_count', 'target_count', 'historical_count', 'completed_stages',
    'success', 'reason', 'initialization_ready',
}


def add_agent_observation_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument('--privileged-info', action=argparse.BooleanOptionalAction, default=False,
                        help='Provide simulator poses and calibrated geometry to the agent (default: off)')
    parser.add_argument('--checker-feedback', action=argparse.BooleanOptionalAction, default=False,
                        help='Provide checker stage/progress/success labels to the agent (default: off)')
    parser.add_argument('--contact-feedback', action=argparse.BooleanOptionalAction, default=True,
                        help='Provide current-step native contacts to the agent (default: on; independent of geometry)')
    parser.add_argument('--visual-feedback', action=argparse.BooleanOptionalAction, default=True,
                        help='Provide one latest rendered JPEG thumbnail without waiting for a new frame (default: on)')


def observation_policy(task: dict) -> dict:
    """Read explicit policy; preserve the old contract for direct legacy callers."""
    policy = task.get('agent_observation')
    if policy is None:
        legacy = task.get('benchmark', {}).get('observation_privilege') == 'privileged'
        return dict(schema_version=1, privileged_info=legacy, checker_feedback=legacy,
                    contact_feedback=legacy, visual_feedback=False)
    required = {'schema_version', 'privileged_info', 'checker_feedback'}
    optional = {'contact_feedback', 'visual_feedback'}
    if (not isinstance(policy, dict) or policy.get('schema_version') != 1
            or not required <= set(policy) or set(policy) - required - optional
            or any(type(value) is not bool for key, value in policy.items() if key != 'schema_version')):
        raise ValueError('Invalid agent observation policy')
    # Old explicit policies included contacts with privileged geometry. Keep replay/direct
    # callers compatible; new CLI policies always select both modalities explicitly.
    return dict(deepcopy(policy), contact_feedback=policy.get('contact_feedback', policy['privileged_info']),
                visual_feedback=policy.get('visual_feedback', False))


def configure_agent_observation(task: dict, *, privileged_info: bool = False,
                                checker_feedback: bool = False, contact_feedback: bool = True,
                                visual_feedback: bool = True) -> None:
    """Freeze actual agent access in the runtime and episode configuration."""
    policy = observation_policy({'agent_observation': dict(schema_version=1,
        privileged_info=privileged_info, checker_feedback=checker_feedback,
        contact_feedback=contact_feedback, visual_feedback=visual_feedback)})
    configuration = task.get('household_evaluation', task.get('benchmark'))
    if configuration is None:
        raise ValueError('Agent observation policy requires an evaluator configuration')
    task['agent_observation'] = deepcopy(policy)
    mode = 'privileged' if privileged_info or contact_feedback else 'proprioceptive'
    execution = configuration.setdefault('agent_execution', {})
    execution.update(observation_policy=deepcopy(policy), observation_privilege=mode,
                     camera_observations=visual_feedback)
    if 'benchmark' in task:
        configuration['observation_privilege'] = mode


def public_task_description(task: dict) -> dict:
    """Instructions, symbolic bindings and targets, excluding native truth and grades."""
    configuration = task.get('household_evaluation', {})
    definition = configuration.get('task')
    if definition is None:
        return dict(task_id=task.get('benchmark', {}).get('task_id', task.get('id')))
    binding = configuration.get('binding', {})
    parameters = {key: deepcopy(definition.get('checker', {})[key])
                  for key in ('target_count', 'target_object_ids')
                  if definition.get('checker', {}).get(key) is not None}
    parameters.update(deepcopy(configuration.get('parameters', {})))
    return dict(task_id=definition['id'], name=definition['name'],
                instruction=definition['instruction'], roles=list(definition['required_roles']),
                role_bindings=deepcopy(binding.get('task_roles', {})),
                role_objects=deepcopy(binding.get('role_objects', {})),
                missing_roles=list(binding.get('missing_roles', {})),
                stages=[{key: deepcopy(stage[key]) for key in ('id', 'action', 'roles', 'instruction')
                         if key in stage} for stage in definition.get('stages', [])],
                parameters=parameters)


def filter_agent_observation(snapshot: dict, policy: dict, description: dict) -> dict:
    """Allowlist inputs before inference and agent-I/O logging; return detached data."""
    policy = observation_policy({'agent_observation': policy})
    result = {key: deepcopy(snapshot[key]) for key in ('step', 'sim_time_s', 'environment_id') if key in snapshot}
    result.update(task=deepcopy(description), observation_policy=deepcopy(policy))
    observed = snapshot.get('observation', {})
    if policy['privileged_info']:
        result['observation'] = deepcopy(observed)
        for key in ('body_labels', 'body_q', 'privileged_info'):
            if key in snapshot:
                result[key] = deepcopy(snapshot[key])
        context = snapshot.get('task_context') or {}
        result['task_context'] = {key: deepcopy(context[key]) for key in ('task_id', 'display_id',
            'approaches', 'geometry', 'initialization') if key in context}
    else:
        result['observation'] = {key: deepcopy(value) for key, value in observed.items()
                                 if key in PROPRIOCEPTION_FIELDS}
        # The torso gyro is body-local. Its linear velocity is simulator truth.
        if 'secondary_imu_vel' in observed:
            velocity = observed['secondary_imu_vel']
            if len(velocity) != 6:
                raise ValueError('Expected six-component torso inertial velocity')
            result['observation']['secondary_imu_angular_velocity_rad_s'] = deepcopy(velocity[3:])
    if policy['checker_feedback']:
        context = snapshot.get('task_context') or {}
        result.setdefault('task_context', {}).update(
            {key: deepcopy(value) for key, value in context.items() if key in CHECKER_FIELDS})
    for key in ('contact_feedback', 'visual_feedback'):
        if policy[key] and snapshot.get(key) is not None:
            result[key] = deepcopy(snapshot[key])
    return result


def native_contact_feedback(snapshot: dict, step: int) -> dict:
    """Applied rigid contacts from an existing completed-step snapshot, never candidates."""
    if snapshot['step'] != step:
        raise ValueError('Contact feedback does not match the agent observation step')
    if snapshot.get('contact_overflow') != 0:
        return dict(step=step, available=False, contacts=[], reason='contacts_unavailable_or_overflowed')
    pairs, forces = snapshot['contact_shape_pairs'], snapshot['contact_forces']
    if len(pairs) != len(forces):
        raise ValueError('Contact force and pair counts differ')
    rows = []
    for (a, b), force in zip(pairs, forces, strict=True):
        if any(type(index) is not int or not 0 <= index < len(snapshot['shape_labels']) for index in (a, b)):
            raise ValueError('Native contact shape index out of range')
        value = np.asarray(force, float)
        if value.shape != (6,) or not np.isfinite(value).all():
            raise ValueError('Invalid native spatial contact force')
        if np.linalg.norm(value[:3]) > 1e-6:
            rows.append(dict(shape_a=snapshot['shape_labels'][a], shape_b=snapshot['shape_labels'][b],
                             spatial_force=value.tolist()))
    return dict(step=step, sim_time_s=snapshot['sim_time_s'], available=True,
                force_convention='Newton world force on shape A by shape B; first three components in newtons',
                contacts=rows)


def household_privileged_information(configuration: dict, scene: dict, snapshot: dict) -> dict:
    """Expose measured poses and existing calibration without inferring missing grasps.

    Region rotations are 3x3 column-vector matrices in world coordinates. Local
    bounds/extent/grasp points retain their calibrated region/object frames.
    """
    binding = configuration['binding']
    missing = list(binding.get('calibration_gaps', []))

    def pose(body):
        if snapshot['body_labels'].count(body) != 1:
            missing.append('body pose unavailable: '+body)
            return None
        return np.asarray(snapshot['body_q'][snapshot['body_labels'].index(body)], float)

    def measured_body(entry):
        if 'body' not in entry:
            return None
        measured = pose(entry['body'])
        if measured is not None:
            entry['pose_world_xyz_xyzw'] = measured.tolist()
            if 'body_qd' in snapshot:
                entry['velocity_native'] = deepcopy(snapshot['body_qd'][snapshot['body_labels'].index(entry['body'])])
        return measured

    objects, operation_points = {}, {}
    for name, obj in binding.get('objects', {}).items():
        entry = {key: deepcopy(obj[key]) for key in ('body', 'source', 'representation',
            'extent_points_m', 'grasp_point_m', 'grasp_axis_m', 'shapes') if key in obj}
        measured = measured_body(entry)
        calibrated = 'grasp_axis_m' in obj or 'grasp_point_m' in obj
        operation = dict(kind='grasp', available=calibrated and measured is not None,
                         body=obj.get('body'), calibration_source='registered_binding')
        if not calibrated:
            missing.append('grasp calibration unavailable: '+name)
            operation['reason'] = 'grasp_calibration_unavailable'
        elif measured is None:
            operation['reason'] = 'body_pose_unavailable'
        for source, local, world in (('grasp_point_m', 'position_local_m', 'position_world_m'),
                                     ('grasp_axis_m', 'axis_local_m', 'axis_world_m')):
            if source not in obj:
                continue
            points = ([vector(obj[source], 3)] if source == 'grasp_point_m' else
                      [vector(point, 3) for point in obj[source]])
            if source == 'grasp_axis_m' and len(points) != 2:
                raise ValueError('Grasp axis requires two calibrated endpoints: '+name)
            operation[local] = deepcopy(obj[source])
            if measured is not None:
                transformed = [(measured[:3] + rotation_xyzw(measured[3:]) @ point).tolist() for point in points]
                operation[world] = transformed[0] if source == 'grasp_point_m' else transformed
        operation_points['objects/'+name] = operation
        objects[name] = entry
    regions = {}
    for name, region in binding.get('regions', {}).items():
        entry = {key: deepcopy(region[key]) for key in ('body', 'lower_m', 'upper_m', 'support_shapes') if key in region}
        if 'position_m' in region and 'quaternion_xyzw' in region:
            position = np.asarray(region['position_m'], float)
            rotation = rotation_xyzw(region['quaternion_xyzw'])
            measured = pose(region['body']) if 'body' in region else None
            if 'body' not in region or measured is not None:
                if measured is not None:
                    parent_rotation = rotation_xyzw(measured[3:])
                    position = measured[:3] + parent_rotation @ position
                    rotation = parent_rotation @ rotation
                entry.update(position_world_m=position.tolist(), rotation_world=rotation.tolist())
        else:
            missing.append('region geometry unavailable: '+name)
        regions[name] = entry
    fixtures = {}
    for name, fixture in binding.get('fixtures', {}).items():
        entry = {}
        for key in ('joint', 'pedal_joint'):
            if key not in fixture:
                continue
            joint = fixture[key]
            if snapshot['joint_labels'].count(joint) != 1:
                missing.append('joint position unavailable: '+joint)
                continue
            index = snapshot['joint_labels'].index(joint)
            coordinate = snapshot['joint_q_start'][index]
            end = snapshot['joint_q_start'][index+1] if index+1 < len(snapshot['joint_q_start']) else len(snapshot['joint_q'])
            if end-coordinate != 1:
                raise ValueError('Fixture requires one scalar joint coordinate: '+joint)
            entry[key] = dict(label=joint, position_rad=snapshot['joint_q'][coordinate])
        fixtures[name] = entry
        # A joint/link pose is not a calibrated handle, push or pedal contact point.
        operation_points['fixtures/'+name] = dict(kind='fixture_contact', available=False,
                                                  reason='operation_calibration_unavailable')
        missing.append('fixture operation calibration unavailable: '+name)
    native_roles = {}
    for name, role in binding.get('native_roles', {}).items():
        entry = {key: deepcopy(role[key]) for key in ('body', 'shapes', 'joint') if key in role}
        measured_body(entry)
        native_roles[name] = entry
    hands = {}
    for side, hand in binding.get('hands', {}).items():
        entry = {key: deepcopy(hand[key]) for key in
                 ('body', 'shapes', 'thumb_shapes', 'finger_shapes') if key in hand}
        if 'grasp_center_m' in hand.get('proximity', {}):
            entry['grasp_center_local_m'] = deepcopy(hand['proximity']['grasp_center_m'])
        hands[side] = entry
    randomization = deepcopy(scene.get('task_episode'))
    if randomization is None:
        randomization = dict(schema_version=1, task_id=configuration['task']['id'],
                             scene_id=configuration['scene_id'], seed=None, levels=[],
                             combination='none', values={})
    elif (randomization['task_id'] != configuration['task']['id']
          or randomization['scene_id'] != configuration['scene_id']):
        raise ValueError('Episode randomization/task/scene identity mismatch')
    return dict(schema_version=1, available=True, step=snapshot['step'], sim_time_s=snapshot['sim_time_s'],
                body_pose_convention='xyz_xyzw', body_velocity_convention=snapshot.get('body_velocity_convention'),
                objects=objects, regions=regions, fixtures=fixtures, native_roles=native_roles,
                hands=hands, robot=deepcopy(binding.get('robot', {})),
                operation_points=operation_points, episode_randomization=randomization,
                task_roles=deepcopy(binding.get('task_roles', {})),
                role_objects=deepcopy(binding.get('role_objects', {})),
                missing_roles=deepcopy(binding.get('missing_roles', {})), missing_information=missing,
                native_state={key: deepcopy(snapshot[key]) for key in ('body_labels', 'body_q', 'body_qd',
                    'joint_labels', 'joint_q_start', 'joint_qd_start', 'joint_q', 'joint_qd') if key in snapshot},
                obstacles=[{key: deepcopy(item[key]) for key in ('name', 'position_m', 'size_m', 'yaw_deg') if key in item}
                           for item in scene.get('primitives', []) if item.get('collision') is True])
