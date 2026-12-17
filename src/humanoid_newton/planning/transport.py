"""Ordered, state-bound JSON exchange with the pinned SIMPLE cuRobo worker."""
import hashlib
import json
import math
from pathlib import Path
import time


def encode(value):
    if isinstance(value, dict): return {str(k): encode(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [encode(v) for v in value]
    if hasattr(value, 'detach'): return value.detach().cpu().tolist()
    if hasattr(value, 'tolist'): return value.tolist()
    return value


def json_bytes(value):
    # Original G1 control slices target_qpos keys by position: never sort them.
    return json.dumps(encode(value), separators=(',', ':'), allow_nan=False).encode()


def request_digest(state):
    return hashlib.sha256(json_bytes(state)).hexdigest()


def write_atomic(path, value):
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    temporary.write_bytes(json_bytes(value))
    temporary.replace(path)


def wait_json(path, timeout=900):
    deadline = time.monotonic() + timeout
    while not Path(path).exists():
        if time.monotonic() >= deadline: raise TimeoutError(f'Planner exchange timed out: {path}')
        time.sleep(.1)
    return json.loads(Path(path).read_text())


def validate_state(state, joint_names, actor_names):
    if state.get('schema') != 1 or state.get('phase_id', 0) < 1 or state.get('physics_ticks', -1) < 0:
        raise ValueError('Invalid planning state identity')
    if list(state['joint_qpos']) != list(joint_names) or set(state['poses']) != set(actor_names):
        raise ValueError('Planning state joint/actor identity mismatch')
    def finite(values, count):
        return len(values) == count and all(isinstance(v, (int, float)) and not isinstance(v, bool)
                                           and math.isfinite(v) for v in values)
    if not finite(list(state['joint_qpos'].values()), len(joint_names)):
        raise ValueError('Invalid joint positions')
    for pose in state['poses'].values():
        if not finite(pose['position'], 3) or not finite(pose['quaternion'], 4):
            raise ValueError('Invalid source pose')
        if sum(v*v for v in pose['quaternion']) == 0: raise ValueError('Zero quaternion')


def validate_response(state, response):
    if any(response.get(k) != state[k] for k in ('phase_id', 'physics_ticks')) or \
            response.get('request_sha256') != request_digest(state):
        raise ValueError('Planner response does not match the paused Newton state')
    if response.get('synthesis') is False or response.get('error'):
        raise RuntimeError('Original cuRobo synthesis failed: ' + str(response.get('error', 'no solution')))
    if response.get('synthesis') not in (True, 'phase_break') or not response.get('actions'):
        raise ValueError('Invalid or empty original action queue')
    json_bytes(response)  # Reject NaN/Infinity before any action is executed.
    for action in response['actions']:
        if action.get('type') not in ('loco_command', 'move_qpos', 'open_eef') or not isinstance(action.get('parameters'), dict):
            raise ValueError('Unsupported original MP action')
    return response['actions']


def snapshot(env, phase_id, environment_config):
    state = encode(dict(schema=1, phase_id=phase_id, physics_ticks=env.physics_ticks,
                        task_id=env.adapter.task_id, environment_config=environment_config,
                        joint_qpos=dict(zip(env.task.robot.joint_names, env.state_view.joint_qpos())),
                        poses={key: dict(position=actor.pose.position, quaternion=actor.pose.quaternion)
                               for key, actor in env.task.layout.actors.items()}))
    validate_state(state, env.task.robot.joint_names, env.task.layout.actors)
    return state


def plan_phase(env, phase_id, config, exchange):
    state = snapshot(env, phase_id, config)
    write_atomic(Path(exchange)/f'request-{phase_id:03}.json', state)
    response = wait_json(Path(exchange)/f'response-{phase_id:03}.json')
    # Check again against the current environment, not only the saved request.
    actions = validate_response(snapshot(env, phase_id, config), response)
    return response['synthesis'], actions
