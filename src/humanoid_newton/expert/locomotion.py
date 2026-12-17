"""Walking primitives on SONIC's planner, closed loop on the measured pelvis (RoboTwin-style expert building blocks).

Natural walking: the first walk faces the travel direction (full strides with SONIC's own arm swing), stops on the
measured pelvis, then the robot turns in place to the goal heading. Values come from measured SONIC behaviour; position
and heading acceptance come from the task (``success.radius_m``, ``success.yaw_tol_deg`` or explicit arguments).
"""
import math

import numpy as np

from humanoid_newton.env.robot import CONTROL_STEPS, HAND_OPEN, heading_vector, wrap_angle

MIN_SPEED_MPS = .2  # SONIC's slow walk stands still below 0.2 m/s (natural full strides at >= 0.2)
SIDE_MIN_SPEED_MPS = .25  # sideways or backwards (corrections): at 0.2 SONIC stood 9 s short of the stance
AHEAD_DEG = 30.  # a walk within this of the facing counts as forward (MIN_SPEED_MPS floor)
MAX_SPEED_MPS = .8  # top of SONIC's slow-walk mode (1)
SLOWDOWN_PER_S = 1.2  # commanded speed at most this times the remaining distance
COAST_S = .5  # SONIC keeps stepping ~0.5 s after a stop: the stop is predicted from the approach speed
SETTLE_S = .5  # standing after a stop before measuring again (25 periods)
# SONIC regenerates its gait on every planner command change: hold the command unless the direction turns by more
# than RESEND_DEG, the speed changes by RESEND_SPEED or RESEND_S passed.
RESEND_DEG, RESEND_SPEED_MPS, RESEND_S = 3., .05, 1.
# In-place turn: SONIC's turn stops short of small heading errors; every TURN_STEP_S the commanded facing moves on by
# TURN_GAIN of the remaining error (at most TURN_STEP_MAX_RAD) while outside the tolerance. Done when within tolerance
# and still (STILL_SPEED_MPS) for CALM_S.
TURN_STEP_S, TURN_GAIN, TURN_STEP_MAX_RAD = 1., .7, .25
CALM_S, STILL_SPEED_MPS = .5, .03
TURN_TIMEOUT_S = 6.
VIA_RADIUS_M = .2  # walk_to's via points count as passed within this


def _periods(env, seconds) -> int:
    return max(1, int(round(seconds/(CONTROL_STEPS*env.scene.dt_s))))


def _notice(env, text):
    env.notices.append(text)
    print('NOTICE', text, flush=True)


def _tolerances(env, radius_m, yaw_tol_deg):
    success = env.config.get('success') or {}
    radius = radius_m if radius_m is not None else success.get('radius_m')
    yaw_tol = yaw_tol_deg if yaw_tol_deg is not None else success.get('yaw_tol_deg')
    if radius is None or yaw_tol is None:
        raise ValueError('walk_to needs the task tolerances: radius_m and yaw_tol_deg, or success.radius_m and '
                         'success.yaw_tol_deg in the task config')
    return float(radius), float(yaw_tol)


def _held_upper_body(robot, holding) -> dict:
    """Command arguments that keep the streamed upper body while a hand holds an object (empty when none holds or
    nothing was streamed): SONIC's own arm swing would otherwise swing the holding arm."""
    rows = getattr(robot, 'held_command', lambda: {})().get('upper_body') if holding else None
    return {} if rows is None else dict(upper_body=rows[0].copy(), upper_body_velocity=np.zeros_like(rows[0]))


class _PlannerWalk:
    """Mode-1 commands with gait hysteresis and independently streamed posture."""

    def __init__(self, env, upper=None, facing_rate_deg_s=None, *, min_update_s=0., mode=1, refresh_held_upper=False):
        self.env, self.sent, self.upper = env, None, upper or {}
        self.rate, self.ramp = facing_rate_deg_s, None
        self.min_update_s = float(min_update_s)
        self.mode = int(mode)  # the delivered native walking mode (default 1; carrying experiments use 21)
        # Opt-in (trolley expert): re-read the robot's held streamed upper body every period instead of keeping the
        # row given at construction. Default False: keep that row.
        self.refresh_held_upper = bool(refresh_held_upper)

    def __call__(self, direction, facing, speed, upper=None, *, upper_body=None, upper_body_velocity=None):
        now = self.env.scene.sim_time_s
        changed_upper = upper is not None or upper_body is not None or upper_body_velocity is not None
        if self.rate:
            if self.ramp is None:
                self.ramp = (self.env.robot.yaw(), now)
            step = math.radians(self.rate)*(now - self.ramp[1])
            yaw = self.ramp[0] + float(np.clip(wrap_angle(math.atan2(facing[1], facing[0]) - self.ramp[0]), -step, step))
            self.ramp = (yaw, now)
            facing = heading_vector(yaw)[:2]
        if upper is not None:
            self.upper = dict(upper)
        elif self.refresh_held_upper and self.upper and upper_body is None and upper_body_velocity is None:
            self.upper = _held_upper_body(self.env.robot, ('left', 'right')) or self.upper
        if upper_body is not None:
            self.upper['upper_body'] = upper_body
        if upper_body_velocity is not None:
            self.upper['upper_body_velocity'] = upper_body_velocity
        update_gait = True
        if self.sent is not None:
            d0, f0, s0, t0 = self.sent
            cosine = math.cos(math.radians(RESEND_DEG))
            if (now-t0 < self.min_update_s or
                    (direction @ d0 >= cosine and facing @ f0 >= cosine
                     and abs(speed-s0) < RESEND_SPEED_MPS and now-t0 < RESEND_S)):
                if not changed_upper:
                    return
                direction, facing, speed = d0, f0, s0
                update_gait = False
        self.env.robot.command(mode=self.mode, movement=(*direction, 0.), facing=(*facing, 0.), speed=float(speed),
                               **self.upper)
        if update_gait:
            self.sent = (direction, facing, speed, now)


def stand(env, seconds: float) -> None:
    """Stand still (planner idle, the held facing, SONIC's own upper body) for ``seconds``."""
    env.robot.command(mode=0)
    env.control_period(_periods(env, seconds))


def quadratic_walk_path(start_xy, control_xy, end_xy):
    """Sample a continuous planar bend and its arc length; the control is not a stop."""
    points = np.asarray([start_xy, control_xy, end_xy], float)
    if points.shape != (3, 2) or not np.isfinite(points).all():
        raise ValueError('Walking curve requires three finite planar points')
    t = np.linspace(0., 1., 201)[:, None]
    path = (1.-t)**2*points[0]+2.*t*(1.-t)*points[1]+t*t*points[2]
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    if arc[-1] <= 0.:
        raise ValueError('Walking curve must have positive length')
    return path, arc


def walk_curve(env, control_xy, xy, yaw_deg, speed, *, radius_m, lookahead_m,
               yaw_rate_deg_s, final_heading_blend_m, command_interval_s, holding=(), timeout_s=None,
               path_facing_weight=1., stop_prediction_s=COAST_S):
    """Follow one bend without waypoint stops or a final in-place turn.

    Look ahead by arc length, slew facing while stepping, then coast/settle once.
    Hand retention and measured-pose holding remain owned by the caller. No
    foot/body pose is imposed; all movement uses the existing SONIC planner.
    ``stop_prediction_s`` changes anticipatory braking only; the default and
    final coast/settle interval retain their existing values.
    """
    robot = env.robot
    if not np.isfinite(stop_prediction_s) or stop_prediction_s < 0.:
        raise ValueError('Stop prediction must be finite and nonnegative')
    if set(holding)-{'left', 'right'}:
        raise ValueError('Unknown holding hand')
    speed = float(np.clip(speed, MIN_SPEED_MPS, MAX_SPEED_MPS))
    if min(radius_m, lookahead_m, yaw_rate_deg_s, final_heading_blend_m, command_interval_s) <= 0.:
        raise ValueError('Walking curve geometry and timing must be positive')
    if not 0. <= path_facing_weight <= 1.:
        raise ValueError('Path facing weight must lie between zero and one')
    robot.set_hands(**{side: HAND_OPEN for side in ('left', 'right') if side not in holding})
    path, arc = quadratic_walk_path(robot.pelvis_pose()[0][:2], control_xy, xy)
    target, progress = path[-1], 0.
    start_s, facing_yaw = env.scene.sim_time_s, robot.yaw()
    initial_yaw = facing_yaw
    goal_yaw = math.radians(yaw_deg)
    budget = 2.*arc[-1]/speed+10. if timeout_s is None else timeout_s
    command = _PlannerWalk(env, min_update_s=command_interval_s)
    dt = CONTROL_STEPS*env.scene.dt_s
    while env.scene.sim_time_s-start_s < budget:
        position = robot.pelvis_pose()[0][:2]
        nearest = int(np.argmin(np.linalg.norm(path-position, axis=1)))
        progress = max(progress, float(arc[nearest]))
        remaining = arc[-1]-progress
        ahead = min(arc[-1], progress+lookahead_m)
        aim = np.array([np.interp(ahead, arc, path[:, axis]) for axis in range(2)])
        error = target-position
        distance = float(np.linalg.norm(error))
        final_direction = error/max(distance, 1e-9)
        approach = max(0., float(robot.base_velocity()[:2]@final_direction))
        if remaining <= lookahead_m and distance <= max(radius_m, stop_prediction_s*approach):
            break
        direction = aim-position
        direction /= max(np.linalg.norm(direction), 1e-9)
        travel_yaw = math.atan2(direction[1], direction[0])
        blend = np.clip(1.-remaining/final_heading_blend_m, 0., 1.)
        blend = blend**3*(10.-15.*blend+6.*blend**2)
        path_yaw = initial_yaw+path_facing_weight*wrap_angle(travel_yaw-initial_yaw)
        desired = path_yaw+blend*wrap_angle(goal_yaw-path_yaw)
        facing_yaw += float(np.clip(wrap_angle(desired-facing_yaw),
                                   -math.radians(yaw_rate_deg_s)*dt, math.radians(yaw_rate_deg_s)*dt))
        facing = heading_vector(facing_yaw)[:2]
        floor = SIDE_MIN_SPEED_MPS if direction@facing < math.cos(math.pi/4.) else MIN_SPEED_MPS
        held = robot.held_command().get('upper_body')
        posture = {} if held is None else dict(upper_body=held[0], upper_body_velocity=held[1])
        command(direction, facing, float(np.clip(SLOWDOWN_PER_S*max(remaining, distance),
                                                 floor, max(speed, floor))), **posture)
        env.control_period(1)
    held = robot.held_command().get('upper_body')
    stop_facing = heading_vector(facing_yaw) if command.sent is None else np.r_[command.sent[1], 0.]
    robot.command(mode=0, facing=stop_facing,
                  **({} if held is None else dict(upper_body=held[0], upper_body_velocity=held[1])))
    env.control_period(_periods(env, COAST_S+SETTLE_S))
    position = robot.pelvis_pose()[0][:2]
    distance = float(np.linalg.norm(target-position))
    if distance > radius_m:
        _notice(env, f'walk_curve: {distance:.2f} m left; returning measured pose without a stop/turn retry')
    return dict(distance_m=distance, yaw_error_deg=math.degrees(wrap_angle(goal_yaw-robot.yaw())),
                walks=1, seconds=env.scene.sim_time_s-start_s, pelvis_xy_m=position.tolist(),
                path_xy_m=path.tolist(), path_length_m=float(arc[-1]), progress_m=progress,
                intermediate_stops=0, final_in_place_turn=False,
                stop_prediction_s=float(stop_prediction_s))


def turn_to(env, yaw_deg: float, tol_deg: float, *, timeout_s: float = TURN_TIMEOUT_S, holding=(),
            rate_deg_s: float | None = None, step_s: float = TURN_STEP_S, calm_s: float = CALM_S,
            max_lead_deg: float | None = None, keep_upper: bool = False, upper_body=None,
            duration_s: float | None = None) -> float:
    """Turn in place to ``yaw_deg`` (world) until within ``tol_deg`` and still; returns the remaining error (deg).

    A hand in ``holding`` keeps the streamed upper body (see walk_to). Not converged after ``timeout_s``: a notice,
    and the caller's success check decides. ``rate_deg_s`` (default None: the goal heading at once) moves the
    commanded heading from the measured one towards the goal at that rate: given the whole turn, SONIC's planner
    turned 96 deg with a 191 deg/s peak. ``step_s`` and ``calm_s`` (default TURN_STEP_S, CALM_S): the
    correction period and the standing that ends the turn. ``keep_upper`` keeps the streamed upper body as a holding
    hand does, with no hand holding (default False: SONIC's own arm swing). Optional ``duration_s`` first ramps the
    shortest turn with a minimum-jerk time law, then uses the normal settling loop. ``max_lead_deg`` (default None:
    unbounded) keeps the corrected command within that much of ``yaw_deg``: the corrections led it 15 deg past the goal
    while SONIC lagged and the robot overshot 6 deg, then crept back."""
    robot = env.robot
    upper = (_held_upper_body(robot, holding or keep_upper) if upper_body is None else
             dict(upper_body=upper_body, upper_body_velocity=np.zeros_like(upper_body)))
    goal = math.radians(yaw_deg)
    if duration_s is not None:
        if not math.isfinite(duration_s) or duration_s <= 0.:
            raise ValueError('turn duration_s must be finite and positive')
        start = robot.yaw()
        delta = wrap_angle(goal-start)
        periods = _periods(env, duration_s)
        for k in range(periods+1):
            t = k/periods
            u = t**3*(10.-15.*t+6.*t*t)
            robot.command(mode=0, facing=heading_vector(start+u*delta), **upper)
            env.control_period(1)
    ramp = math.radians(rate_deg_s)*CONTROL_STEPS*env.scene.dt_s if rate_deg_s else None
    if duration_s is not None:
        ramp = None
    commanded = goal if ramp is None else robot.yaw()
    robot.command(mode=0, facing=heading_vector(commanded), **upper)
    step, calm_needed, calm = _periods(env, step_s), _periods(env, calm_s), 0
    for i in range(_periods(env, timeout_s)):
        env.control_period(1)
        error = wrap_angle(goal - robot.yaw())
        inside = abs(error) <= math.radians(tol_deg)
        if ramp is not None:  # the ramp to the goal heading first, the corrections after it
            left = wrap_angle(goal - commanded)
            commanded, ramp = (goal, None) if abs(left) <= ramp else (commanded + math.copysign(ramp, left), ramp)
            robot.command(mode=0, facing=heading_vector(commanded), **upper)
            continue
        if (i + 1) % step == 0 and not inside:
            commanded += float(np.clip(TURN_GAIN*error, -TURN_STEP_MAX_RAD, TURN_STEP_MAX_RAD))
            if max_lead_deg is not None:
                lead = math.radians(max_lead_deg)
                commanded = goal + float(np.clip(wrap_angle(commanded - goal), -lead, lead))
            robot.command(mode=0, facing=heading_vector(commanded), **upper)
        still = np.linalg.norm(robot.base_velocity()[:2]) < STILL_SPEED_MPS
        calm = calm + 1 if inside and still else 0
        if calm >= calm_needed:
            break
    else:
        _notice(env, f'turn_to {yaw_deg:.1f} deg: {math.degrees(wrap_angle(goal - robot.yaw())):.1f} deg left after '
                     f'{timeout_s:.0f} s')
    return math.degrees(wrap_angle(goal - robot.yaw()))


def walk_to(env, xy, yaw_deg: float, speed: float, *, radius_m: float | None = None, yaw_tol_deg: float | None = None,
            holding=(), max_walks: int = 3, timeout_s: float | None = None, face_travel: bool = True,
            facing_rate_deg_s: float | None = None,
            coast_s: float = COAST_S, slowdown_per_s: float | None = SLOWDOWN_PER_S, arm=None, coast_m=None,
            slow_from_m: float | None = None, slow_speed_mps: float | None = None, turn_timeout_s: float = TURN_TIMEOUT_S,
            settle_s: float = SETTLE_S, final_turn: bool = True, via=(), lead_deg: float = 0., lead_m: float = 0.,
            lead_fade_m: float = 0., face_goal_within_m: float | None = None, face_goal_turn_m: float = 0.,
            open_cmd=None, hold_facing=None,
            arm_on_turn: bool = False, upper_body=None, face_goal: bool = False,
            stop_prediction_s: float | None = None, arm_during_settle: bool = False,
            turn_between_walks: bool = False, mode: int = 1, forward_first: bool = True,
            straight_segment: bool = False, speed_floor_from_facing: bool = False,
            refresh_held_upper: bool = False, coast_after_s: float = 0., until=None, target_xy=None,
            stall_s: float | None = None, stall_m: float = 0.05) -> dict:
    """Walk the pelvis to ``xy`` (world, m) and turn to ``yaw_deg`` with SONIC's slow walk at up to ``speed`` m/s.

    Closed loop on the measured pelvis: the first walk heads for the target facing the travel direction; it stops when
    the approach speed will coast the pelvis onto the target (COAST_S) or when the pelvis passes the target within
    ``radius_m``. After SETTLE_S standing, a pelvis still outside ``radius_m`` walks the rest facing the goal heading
    (at most ``max_walks`` walks in all); then the robot turns in place to ``yaw_deg`` within ``yaw_tol_deg``. The
    tolerances default to the task's ``success.radius_m`` / ``success.yaw_tol_deg``.

    ``upper_body`` holds a caller-owned reference through walking, stopping and turning.
    ``face_goal`` keeps the goal heading during the first walk. ``stop_prediction_s`` is an optional alias
    for the anticipatory ``coast_s`` horizon; it does not alter the post-stop settling time.

    ``coast_s`` predicts SONIC's steps after the stop (a short slow walk next to furniture coasts longer).
    ``coast_m`` (default None) stops the first walk at that remaining distance instead: the prediction from the
    measured speed follows the gait's sway (0.46-0.71 m/s at the stop), while SONIC coasted 0.22-0.27 m in five of
    seven stops from about 0.5 m/s. ``slow_from_m`` and ``slow_speed_mps`` (default
    None) walk the first walk's last ``slow_from_m`` at ``slow_speed_mps`` (one speed change, so one regenerated gait):
    a slow arrival coasts less and more evenly. ``turn_timeout_s`` bounds the final in-place turn (turn_to).
    ``via`` (world xy points, default none): the first walk heads for each in turn and goes on to the next, without
    stopping, once within VIA_RADIUS_M of it (a path round furniture); the stop is judged on ``xy``.
    ``lead_deg`` (default 0) turns the first walk's commanded direction and facing by that angle (counter-clockwise
    positive) for its first ``lead_m`` of travel, fading out over the last ``lead_fade_m`` of it: walking off from a
    standstill, SONIC's travel followed its heading about 20 deg to the right whatever direction it was commanded, for
    about the first 0.7 m (the pelvis came 4-17 cm off, mean 9.4 cm; via points round an obstacle swung the walk
    0.2 m out and into the stance sideways).
    ``slowdown_per_s`` caps the commanded speed at that times the remaining distance; None keeps ``speed`` up to the
    stop. Each slower command regenerates SONIC's gait: on a 0.32 m walk to a bed the 0.3-0.25-0.2 m/s slowdown
    stalled the robot swaying in place for 3-5 s.
    ``face_travel=False`` keeps every walk facing ``yaw_deg`` instead (a step back or aside, e.g. away from a table
    before turning with an object in hand). ``face_goal_within_m`` (default None: off): a walk facing its travel faces
    ``yaw_deg`` once the pelvis is that close to ``xy`` (no via point left): near the goal the direction to it swings
    sideways at an overshoot and the robot turned 70 deg towards it at the stop.
    The speed floor follows this actual facing, so turning sideways near the goal retains the sideways minimum.

    ``mode`` selects the delivered native walking mode (default 1; carrying experiments use 21).
    ``forward_first=False`` keeps the goal heading on the first correction as well.
    ``straight_segment=True`` holds the initial direction and stops at the target plane, including coasting;
    the returned distance remains the measured Euclidean error. Via/lead paths retain their usual behavior
    when ``straight_segment`` is false.
    ``face_goal_turn_m`` (default 0: at once): with ``face_goal_within_m``, the facing turns from the travel
    direction to ``yaw_deg`` over that much more of the walk (smoothstep in the remaining distance), a turn while
    walking: switched at 0.25 m SONIC swung 75 deg in 1 s and stopped 16 deg short, which it then closed at ~5 deg/s
    standing.
    ``until`` (default None): a callable checked every period of a walk; True stops that walk at once (e.g. a
    turning step that ends when its first foot lands: walked on to its target SONIC added a 30 cm lunge of the other
    foot). ``coast_after_s`` (default 0): each walk's stop on the predicted coast (``coast_s``/``coast_m``) only after that
    long walking (the stop within ``radius_m`` still at once): a short step started while the pelvis still swayed
    from an in-place turn stopped on that sway before a foot lifted.

    ``speed_floor_from_facing`` (default False: the forward floor for a first walk facing its travel or a walk with
    the goal ahead) takes the speed floor from the commanded facing itself, so a walk that turned to the goal heading
    near the goal (``face_goal_within_m``) and now steps sideways keeps the sideways minimum (the trolley expert's
    approach). ``refresh_held_upper`` (default False) re-reads the held streamed upper body every walking
    period and before the stop, instead of keeping the row the walk started with (trolley expert).

    ``hold_facing`` (default None), called every period of the first walk: while it returns True the walk keeps the
    facing it started with (latched off at the first False): a walk-off that turned 43 deg in 0.66 s swept an object
    held 0.5 m out 10 cm sideways onto a nearby handle.

    ``facing_rate_deg_s`` (default None: the walk's facing commanded at once) turns the commanded facing of each walk
    from the measured heading towards the facing asked (the goal heading, the travel direction, or ``hold_facing``'s)
    at most that fast: given a 17 deg turn at once as it walked off, SONIC's first step was a pivot with the foot
    dragged 20 cm along the floor (lift under 2 cm), and a 25 deg turn released by ``hold_facing`` mid-walk left the
    next step landing beside the other foot instead of ahead (a shuffling walk); given the travel direction at once
    after a step back, SONIC spun 80 deg at up to 170 deg/s, the held roll bouncing 8-9 cm.

    Hands not in ``holding`` are commanded open (``open_cmd``, default HAND_OPEN: empty-hand walking with both hands open); a holding hand keeps its
    command, and while one holds, the streamed upper body (the arm pose the grasp left) is kept instead of SONIC's
    arm swing. ``arm`` (default None), called every period of the walks with the remaining distance (m), returns the
    upper body to send with the walking command (29 body joints in MJCF order) or None to keep the present one: an arm
    that moves while the robot walks (a person raising the hand on the way to an object); its last row is held
    through the stop, and with ``arm_on_turn`` through the final in-place turn too.
    ``arm_during_settle`` also calls it during the existing coast and settle interval.
    ``settle_s`` is the standing after each stop; ``final_turn=False`` ends without the in-place
    turn (whose calm check stands at least CALM_S). The walking budget (``timeout_s``, default twice the distance at ``speed`` plus 10 s) ends the walks with
    a notice instead of failing; the task's success check judges the result. Returns the measured outcome.

    ``target_xy`` (default None) is a read-only callback returning the current world-XY pelvis goal.
    It is sampled during walking, feedback settling and final reporting; ``xy`` remains the static
    fallback. This lets a task compensate a held object's changing offset without changing speed,
    stop prediction, holding commands or walking budget. The callback must not advance simulation.

    ``stall_s`` (default None: off) ends a walk with a notice when the pelvis came less than ``stall_m`` closer to the
    goal over the last ``stall_s`` seconds: SONIC sometimes steps in place from a standstill without travelling
    (up to 12 s at 0.86 m). The result then carries ``stalled=True`` and the
    caller decides whether to walk again from standing.
    """
    if stop_prediction_s is not None:
        if not np.isfinite(stop_prediction_s) or stop_prediction_s < 0.:
            raise ValueError('Stop prediction must be finite and nonnegative')
        coast_s = float(stop_prediction_s)
    robot = env.robot
    radius, yaw_tol = _tolerances(env, radius_m, yaw_tol_deg)
    coast_s = float(coast_s)
    if not math.isfinite(coast_s) or coast_s < 0.:
        raise ValueError('coast_s must be finite and non-negative')
    speed = float(speed)
    if speed < MIN_SPEED_MPS or speed > MAX_SPEED_MPS:
        _notice(env, f'walk_to speed {speed} m/s outside SONIC slow walk {MIN_SPEED_MPS}-{MAX_SPEED_MPS} m/s; clamped')
        speed = float(np.clip(speed, MIN_SPEED_MPS, MAX_SPEED_MPS))
    free = [side for side in ('left', 'right') if side not in holding]
    if set(holding) - {'left', 'right'}:
        raise ValueError(f'holding names left and/or right: {holding}')
    upper = (_held_upper_body(robot, holding) if upper_body is None else
             dict(upper_body=upper_body, upper_body_velocity=np.zeros_like(upper_body)))
    commanded = robot.hand_cmd()
    open_cmd = HAND_OPEN if open_cmd is None else np.asarray(open_cmd, float)  # e.g. the thumb opposed, as the real teleop hand
    if any(not np.array_equal(commanded[side], open_cmd) for side in free):
        robot.set_hands(**{side: open_cmd for side in free})
    def current_target():
        return np.asarray(xy if target_xy is None else target_xy(),float)[:2].copy()
    target = current_target()
    goal_yaw = math.radians(yaw_deg)
    start_s = env.scene.sim_time_s
    if timeout_s is None:
        timeout_s = 2.*float(np.linalg.norm(target - robot.pelvis_pose()[0][:2]))/speed + 10.
    budget_s = timeout_s
    walks, budget_left, yaw_error = 0, True, None
    for walks in range(1, max_walks + 1):
        target = current_target()
        distance = float(np.linalg.norm(target - robot.pelvis_pose()[0][:2]))
        if distance <= radius and yaw_error is None and final_turn and turn_between_walks:
            yaw_error = turn_to(env, yaw_deg, yaw_tol, holding=holding, timeout_s=turn_timeout_s,
                                upper_body=upper.get('upper_body') if arm is not None else upper_body)
            distance = float(np.linalg.norm(target - robot.pelvis_pose()[0][:2]))
        if distance <= radius or not budget_left:
            walks -= 1
            break
        forward = forward_first and walks == 1 and face_travel and not face_goal  # later walks keep the goal heading
        command = _PlannerWalk(env, upper, facing_rate_deg_s, mode=mode, refresh_held_upper=refresh_held_upper)
        segment_axis = (target-robot.pelvis_pose()[0][:2])/max(distance, 1e-9)
        points = [np.asarray(p, float)[:2] for p in via] if walks == 1 else []
        walk_from = robot.pelvis_pose()[0][:2].copy()
        walk_start_s = env.scene.sim_time_s
        hold = hold_facing if walks == 1 else None
        start_facing = heading_vector(robot.yaw())[:2]
        progress = []  # (time, distance) for the stall check
        while True:
            target = current_target()
            pelvis = robot.pelvis_pose()[0][:2]
            while points and float(np.linalg.norm(points[0] - pelvis)) <= VIA_RADIUS_M:
                points.pop(0)
            error = target - pelvis
            distance = float(np.linalg.norm(error))
            heading = (points[0] - pelvis) if points else error
            direction = segment_axis if straight_segment else heading/max(float(np.linalg.norm(heading)), 1e-9)
            if lead_deg and walks == 1 and not straight_segment:
                travelled = float(np.linalg.norm(pelvis - walk_from))
                lead = math.radians(lead_deg)*float(np.clip((lead_m - travelled)/max(lead_fade_m, 1e-9), 0., 1.))
                c, s = math.cos(lead), math.sin(lead)
                direction = np.array([c*direction[0] - s*direction[1], s*direction[0] + c*direction[1]])
            stop_axis = segment_axis if straight_segment else error/max(distance, 1e-9)
            approach = float(robot.base_velocity()[:2] @ stop_axis)
            remaining = float(error@segment_axis) if straight_segment else distance
            coast = coast_m if coast_m is not None and walks == 1 else coast_s*max(approach, 0.)
            coasting = env.scene.sim_time_s - walk_start_s >= coast_after_s
            if (coasting and remaining <= coast) or (distance <= radius and approach <= 0.):
                break
            if until is not None and until():
                break
            if stall_s is not None:
                now = env.scene.sim_time_s
                progress.append((now, distance))
                while len(progress) > 1 and now - progress[1][0] >= stall_s:
                    progress.pop(0)
                if now - progress[0][0] >= stall_s and progress[0][1] - distance < stall_m:
                    _notice(env, f'walk_to: stalled, {distance:.2f} m left ({stall_m*100:.0f} cm in {stall_s:.1f} s)')
                    stalled, budget_left = True, False
                    break
            if env.scene.sim_time_s - start_s > budget_s:
                _notice(env, f'walk_to: {distance:.2f} m left after the {budget_s:.0f} s walking budget')
                budget_left = False
                break
            near = face_goal_within_m is not None and not points and distance <= face_goal_within_m
            facing = direction if forward and not near else heading_vector(goal_yaw)[:2]
            if forward and not near and face_goal_within_m is not None and face_goal_turn_m > 0. and not points:
                frac = float(np.clip((face_goal_within_m + face_goal_turn_m - distance)/face_goal_turn_m, 0., 1.))
                if frac > 0.:
                    travel = math.atan2(direction[1], direction[0])
                    frac = frac*frac*(3. - 2.*frac)
                    facing = heading_vector(travel + frac*wrap_angle(goal_yaw - travel))[:2]
            if hold is not None:
                if hold():
                    facing = start_facing
                else:
                    hold = None
            # the sideways/backwards floor only for those: a walk facing the goal heading with the goal ahead is a
            # forward walk (at 0.25 m/s a 0.26 m step to a table overshot it by 8 cm)
            if speed_floor_from_facing:
                ahead = float(direction @ facing[:2]) >= math.cos(math.radians(AHEAD_DEG))
            else:
                ahead = forward or float(direction @ heading_vector(goal_yaw)[:2]) >= math.cos(math.radians(AHEAD_DEG))
            floor = MIN_SPEED_MPS if ahead else SIDE_MIN_SPEED_MPS
            top = max(speed, floor)
            if slow_from_m is not None and walks == 1 and distance <= slow_from_m:
                top = max(float(slow_speed_mps), floor)
            row = arm(distance) if arm is not None else None
            if row is not None:
                upper = dict(upper_body=np.asarray(row, float), upper_body_velocity=np.zeros(len(row)))
            command(direction, facing, top if slowdown_per_s is None else float(np.clip(slowdown_per_s*distance, floor,
                                                                                         top)),
                    upper=upper if row is not None else None)
            env.control_period(1)
        if refresh_held_upper:
            upper = _held_upper_body(robot, holding) or upper
        facing = heading_vector(goal_yaw)
        robot.command(mode=0, facing=facing, **upper)  # stop, turning towards the goal heading
        settle_periods = _periods(env, settle_s)
        if arm_during_settle and arm is not None:
            # Finish the same arm transition while native balance decelerates,
            # rather than freezing it halfway through the existing settle time.
            for _ in range(settle_periods):
                distance = float(np.linalg.norm(target - robot.pelvis_pose()[0][:2]))
                row = arm(distance)
                if row is not None:
                    upper = dict(upper_body=np.asarray(row, float), upper_body_velocity=np.zeros(len(row)))
                    robot.command(mode=0, facing=facing, **upper)
                env.control_period(1)
        else:
            env.control_period(settle_periods)
        if final_turn and turn_between_walks:
            yaw_error = turn_to(env, yaw_deg, yaw_tol, holding=holding, timeout_s=turn_timeout_s,
                                upper_body=upper.get('upper_body') if arm is not None else upper_body)
    if final_turn and (not turn_between_walks or yaw_error is None):
        yaw_error = turn_to(env, yaw_deg, yaw_tol, holding=holding, timeout_s=turn_timeout_s,
                            keep_upper=arm_on_turn and arm is not None, upper_body=upper_body)
    if yaw_error is None:
        yaw_error = math.degrees(wrap_angle(goal_yaw - robot.yaw()))
    position = robot.pelvis_pose()[0][:2]
    target = current_target()
    return dict(distance_m=float(np.linalg.norm(target - position)), yaw_error_deg=yaw_error, walks=walks,
                seconds=env.scene.sim_time_s - start_s, pelvis_xy_m=position.tolist(),
                stop_prediction_s=float(coast_s))
