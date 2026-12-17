"""Validated simulation-agent commands for existing SONIC and INSPIRE transports.

No sockets, DDS participants or threads are started here. The session owns
loopback isolation, periodic refresh and shutdown. Sending does not acknowledge
that SONIC consumed an action; the physics host records applied commands.
"""
import math
from numbers import Real

UPPER_BODY_JOINT_NAMES = (
    'waist_yaw_joint', 'waist_roll_joint', 'waist_pitch_joint',
    *(f'{side}_{joint}_joint' for side in ('left', 'right')
      for joint in ('shoulder_pitch', 'shoulder_roll', 'shoulder_yaw', 'elbow',
                    'wrist_roll', 'wrist_pitch', 'wrist_yaw')),
)
BODY_JOINT_NAMES = (
    *(f'{side}_{joint}_joint' for side in ('left', 'right')
      for joint in ('hip_pitch', 'hip_roll', 'hip_yaw', 'knee', 'ankle_pitch', 'ankle_roll')),
    *UPPER_BODY_JOINT_NAMES,
)
# The public agent order remains waist/left/right. The delivered C++ Gather
# consumes upper_body_joint_isaaclab_order_in_mujoco_index, interleaving sides.
SONIC_UPPER_BODY_WIRE_NAMES = (
    *UPPER_BODY_JOINT_NAMES[:3],
    *(f'{side}_{joint}_joint' for joint in ('shoulder_pitch', 'shoulder_roll',
        'shoulder_yaw', 'elbow', 'wrist_roll', 'wrist_pitch', 'wrist_yaw')
      for side in ('left', 'right')),
)


def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f'{name} must be a finite number')
    return float(value)


def _vector(value, count, name):
    if not isinstance(value, (list, tuple)) or len(value) != count:
        raise ValueError(f'{name} must contain {count} values')
    return [_number(v, name) for v in value]


def prepare_action(action):
    """Build planner bytes and six-axis normalized hand targets without side effects.

    Agent closure fractions are 0=open, 1=closed, in INSPIRE hardware order.
    Direction vectors follow the pinned SONIC planner convention; speed is m/s,
    upper-body values are the pinned 17-joint position order in radians.
    Standing idle, slow walk and stationary squat use the delivered modes.
    No hidden clipping is applied.
    """
    required = {'mode', 'movement', 'facing', 'speed_m_s', 'left_closure', 'right_closure'}
    optional = {'upper_body_position', 'height_m'}
    if not isinstance(action, dict) or not required <= action.keys() or action.keys() - required - optional:
        raise ValueError('Action fields do not match the SONIC agent contract')
    if type(action['mode']) is not int or action['mode'] not in (0, 1, 4):
        raise ValueError('Only idle (0), slow walk (1) and stationary squat (4) are supported')
    movement = _vector(action['movement'], 3, 'movement')
    facing = _vector(action['facing'], 3, 'facing')
    if movement[2] != 0 or facing[2] != 0 or math.hypot(*facing[:2]) < 1e-8:
        raise ValueError('Planar directions and a nonzero facing direction are required')
    speed = _number(action['speed_m_s'], 'speed_m_s')
    if not 0 <= speed <= .8:
        raise ValueError('speed_m_s must be in [0, 0.8]')
    if action['mode'] in (0, 4) and (speed != 0 or any(movement)):
        raise ValueError('Stationary modes require zero movement and speed')
    if action['mode'] == 1 and (speed < .1 or math.hypot(*movement[:2]) < 1e-8):
        raise ValueError('Slow walk requires a direction and speed in [0.1, 0.8]')
    hands = []
    for key in ('left_closure', 'right_closure'):
        closure = _vector(action[key], 6, key)
        if any(not 0 <= v <= 1 for v in closure):
            raise ValueError(f'{key} must be in [0, 1]')
        hands.append([1-v for v in closure])
    upper = (_vector(action['upper_body_position'], 17, 'upper_body_position')
             if 'upper_body_position' in action else None)
    if upper is not None:
        named_upper = dict(zip(UPPER_BODY_JOINT_NAMES, upper))
        upper = [named_upper[name] for name in SONIC_UPPER_BODY_WIRE_NAMES]
    height = -1.
    if action['mode'] == 4:
        height = _number(action.get('height_m'), 'height_m')
        if not .5 <= height <= .8:
            raise ValueError('Stationary squat height_m must be in [0.5, 0.8]')
    elif 'height_m' in action:
        raise ValueError('height_m requires stationary squat mode (4)')
    from gear_sonic.utils.teleop.zmq.zmq_planner_sender import build_planner_message
    packet = build_planner_message(mode=action['mode'], movement=movement, facing=facing,
                                   speed=speed, height=height, upper_body_position=upper)
    return packet, hands[0], hands[1]


def dispatch_action(action, *, planner_sender, inspire_controller):
    """Dispatch a prevalidated action using caller-owned transports.

    A transport failure propagates; two transports cannot provide atomic receipt.
    The caller must stop stepping physics on failure and record the interruption.
    This function does not start SONIC control or select its input mode.
    """
    packet, left, right = prepare_action(action)
    inspire_controller.update_normalized_commands(left, right)
    planner_sender.send(packet)


class ActionRefresh:
    """Caller-ticked refresh with optional expiry and explicit identity.

    The owning transport thread calls submit/refresh/check; this class is not
    thread-safe and never starts a worker. It cannot itself pause physics. The
    host must call check before advancing and stop on errors. Refreshes preserve
    the submitted sequence and must not create new action/evidence records.
    """
    def __init__(self, *, planner_sender, inspire_controller, interval_s=.1):
        self.interval_s = _number(interval_s, 'interval_s')
        if not 0 < self.interval_s < .5:
            raise ValueError('Refresh interval must be positive and below 0.5 s')
        self.sender, self.hands = planner_sender, inspire_controller
        self.sequence = -1
        self.packet = None
        self.deadline = self.last_sent = None

    def submit(self, action, *, sequence, now_s, lease_s=None):
        now = _number(now_s, 'now_s')
        lease = None if lease_s is None else _number(lease_s, 'lease_s')
        if type(sequence) is not int or sequence <= self.sequence or (lease is not None and lease <= 0):
            raise ValueError('Increasing action sequence and optional positive lease required')
        packet, left, right = prepare_action(action)
        # Invalidate the old command before either transport can fail.
        self.packet = None
        self.sequence = sequence
        self.hands.update_normalized_commands(left, right)
        self.sender.send(packet)
        self.packet, self.last_sent = packet, now
        self.deadline = None if lease is None else now+lease

    def hold(self):
        """Retain the current command while physics waits for a new decision."""
        self.deadline = None

    def check(self, now_s):
        now = _number(now_s, 'now_s')
        if self.packet is None:
            raise RuntimeError('No active agent command; physics must remain paused')
        if now < self.last_sent:
            raise ValueError('Wall clock must be monotonic')
        if self.deadline is not None and now >= self.deadline:
            self.packet = None
            raise TimeoutError('Agent action lease expired; stop advancing physics; '
                               f'sequence={self.sequence}, overdue_s={now-self.deadline:.6f}, '
                               f'last_refresh_age_s={now-self.last_sent:.6f}')

    def refresh(self, now_s):
        self.check(now_s)
        if now_s-self.last_sent < self.interval_s:
            return False
        try:
            self.sender.send(self.packet)
        except BaseException:
            self.packet = None
            raise
        self.last_sent = now_s
        return True
