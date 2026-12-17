"""Grasp skill: the mandatory INSPIRE hand sequence with cuRobo reaches.

``grasp(env, object_label, hand)`` grasps an upright object with a grasp axis (a bottle) and lifts it a little:

1. ``open_hand``: fingers open and the thumb rotated fully into opposition (INSPIRE command 1 1 1 1 1 0), verified on
   the measured joints before anything moves; the other hand open.
2. ``plan_grasp``: the web frame of ``expert.hand_frames`` for the object's radius, ranked candidates of
   ``expert.grasp_pose`` around the measured object axis; per candidate a cuRobo transit to the pre-grasp (the object
   in the world, obstacles padded by the transit clearance) and a straight approach to the grasp (IK along the line,
   checked against the scene without the object, whose slide-in the web window screen covers). Candidates are tried
   in rank order until one has both plans.
3. ``orient_hand``: the transit; the hand arrives oriented and open near the pre-grasp before the approach. Where it
   measurably settles is recorded (a notice when it misses the planner profile's final limits), not a stop.
4. ``approach_object``: the straight slide, planned again from the measured hand pose to the grasp pose, without a
   settle.
5. ``settle_hand``: evidence before closing: the measured object axis lies in the thumb-index window of the measured
   hand (``HandWeb.window_contains``); otherwise the attempt fails instead of closing on a missed object.
6. ``close_hand``: fingers and thumb close (the real hand's actuator response) for ``close_s``.
7. ``confirm_grasp``: opposed contacts on the object: the thumb and at least one finger (``env.contacts``; the task sets
   ``read_contacts = True``).
8. ``lift_check``: a straight lift by ``lift_m``, a short hold, and the opposed contacts again (retained).

Every failed step raises ExpertFailure with the measured reason: the checks (hand open with the thumb
rotated, object axis in the thumb-index window, opposed contacts, retained after the lift) and the steps with nothing
to execute (no candidate plans, the approach or the lift not planned). No centimetre gates of its own. The arm stays
streamed after the skill, so the hand keeps holding the object.
"""
import math
from dataclasses import replace

import numpy as np

from humanoid_newton.env.robot import CONTROL_STEPS, HAND_OPEN, inspire_to_sim
from humanoid_newton.env.task_env import ExpertFailure

from .grasp_pose import PREGRASP_BACK_M, cylinder_grasp_candidates, quat_xyzw_to_rotation
from .hand_frames import OPEN_THUMB_OPPOSED, THUMB_OPPOSED_RAD, inspire_web, web_frame
from .hands import OPEN_TOLERANCE_RAD
from .reach import (APPROACH_CLEARANCE_M, APPROACH_SPEED_MPS, CORRECT_EVERY, CORRECT_GAIN, TRANSIT_CLEARANCE_M,
                    collision_shapes, execute_reach, plan_line, plan_reach, pose7, plan_joints)

CLOSED = np.zeros(6)  # INSPIRE_ORDER, 0 = closed: fingers and thumb bend closed, thumb kept fully rotated
FINGERS = ('index', 'middle', 'ring', 'pinky')
OPEN_TIMEOUT_S = 1.5  # expert.hands_open's budget (the real hand takes ~0.3 s)
CLOSE_S = 1.0  # the simulated hand closes fully in ~0.85 s (0.11 s dead time, fingers 2.4 /s, thumb 1.36 /s)
HOLD_S = .5  # after the lift, before the retention check
LIFT_M = .05
# approach_pause_m: the settle short of the object (the profile's final limits are 20 mm / 0.10 rad; 0.10 rad turns
# the thumb tip ~10 mm, more than the 7 mm window margin of an 84 mm can)
PAUSE_POSITION_M, PAUSE_ROTATION_RAD, PAUSE_SETTLE_S = .004, .03, 3.  # 3 s: three 1 s correction updates
# the web point's correction weighs the hand rotation 0.3 against its metres: equally weighted, steps of 0.14 rad went
# mostly to the wrist's 0.07 rad error and swung the web point 2-3 cm
PAUSE_ROT_WEIGHT = .3
# reaim_steps: a slide that stopped short goes on by the measured miss while the object moved at most REAIM_PUSH_M and
# the miss is at most REAIM_MAX_M.
REAIM_PUSH_M, REAIM_MAX_M = .015, .06  # at .005 a 0.5-1.5 cm brush backed off and grasped again
# A re-aim by the whole measured miss overshot it (11 mm across became 11 mm the other way): REAIM_GAIN of it.
REAIM_GAIN = .6


def _periods(env, seconds) -> int:
    return max(1, int(round(seconds/(CONTROL_STEPS*env.scene.dt_s))))


def _notice(env, text):
    env.notices.append(text)
    print('NOTICE', text, flush=True)


def object_bodies(env, label: str) -> list:
    """Body indices of an object: an exact body label, a label suffix or an instance name (a path segment)."""
    labels = list(env.scene.labels)
    if label in labels:
        return [labels.index(label)]
    rows = [i for i, name in enumerate(labels) if name.endswith('/' + label)]
    rows = rows or [i for i, name in enumerate(labels) if f'/{label}/' in name]
    if not rows:
        raise ValueError(f'no body labelled {label!r}')
    return rows


def object_geometry(env, label: str, shapes=None, axis: str = 'vertical') -> dict:
    """The object's measured grasp axis from its collision shapes: the first body's axis nearest the world vertical
    (its z axis for a z-up asset; +y for the imported beverage bottle), pointing up, through the centre of its boxed
    shapes; base point (lowest point on the axis), height, inscribed radius (half the smaller box extent across the
    axis) and circumscribed radius, world frame.

    ``axis='longest'`` (task a1's bread roll lying on a desk) takes the body axis along the boxed shapes' longest
    extent instead, through their centre; ``base`` is then its end on the axis' negative side, ``height_m`` the length
    along it. ``support_z`` (both modes) is the lowest point of the boxed shapes: the surface the object rests on."""
    if axis not in ('vertical', 'longest'):
        raise ValueError(f"axis must be 'vertical' or 'longest': {axis!r}")
    shapes = shapes if shapes is not None else collision_shapes(env.scene.model)
    bodies = object_bodies(env, label)
    body = bodies[0]
    rows = [i for i in range(len(shapes.labels)) if int(shapes.body[i]) == body]
    if not rows:
        raise ValueError(f'{label!r} has no colliding shape on body {env.scene.labels[body]}')
    corners = []
    signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
    for i in rows:
        r = quat_xyzw_to_rotation(shapes.quat_xyzw[i])
        corners.append(shapes.center[i] + (signs*shapes.half[i]) @ r.T)
    corners = np.vstack(corners)
    lo, hi = corners.min(0), corners.max(0)
    pose = np.asarray(env.scene.body_q()[body], float)
    r_body = quat_xyzw_to_rotation(pose[3:7])
    if axis == 'longest':
        k = int(np.argmax(hi - lo))  # the body axis along the longest extent
        sign = 1.
    else:
        k = int(np.argmax(np.abs(r_body[2])))  # the body axis nearest the world vertical
        sign = 1. if r_body[2, k] > 0 else -1.
    across = [j for j in range(3) if j != k]
    centre = (lo + hi)/2
    centre[k] = lo[k] if sign > 0 else hi[k]
    half = (hi - lo)/2
    world_corners = pose[:3] + corners @ r_body.T
    return dict(body=body, label=env.scene.labels[body], axis=sign*r_body[:, k],
                base=pose[:3] + r_body @ centre, height_m=float(hi[k] - lo[k]),
                half_extents_m=half.copy(), radius_m=float(min(half[across])),
                circumscribed_radius_m=float(np.hypot(*half[across])), support_z=float(world_corners[:, 2].min()))


def hand_contacts(env, hand: str, bodies, *, loaded_only=False, shapes=None, require_force=False) -> dict:
    """Contact digits, optionally requiring nonzero native linear force.

    Native collision buffers can contain zero-load candidate pairs. Those are
    useful geometry evidence but do not establish a loaded grasp. Optional shape
    indices restrict evidence to a grip region on a compound body.
    ``require_force`` is the same switch as ``loaded_only`` (the name the trolley,
    small-box and sculpture-parcel callers use).
    """
    snapshot = env.contacts
    if snapshot is None:
        raise ValueError('grasp needs contacts: set read_contacts = True on the task')
    forces = getattr(snapshot, 'spatial_forces_native', None)
    loaded_only = loaded_only or require_force
    if loaded_only and forces is None:
        raise ValueError('Loaded hand contacts require native contact forces')
    labels = env.scene.labels
    bodies = set(bodies)
    shapes = None if shapes is None else set(shapes)
    touching = set()
    for index, pair in enumerate(snapshot.pairs):
        if loaded_only and not any(value != 0. for value in forces[index][:3]):
            continue
        for mine, other, field in ((pair.body_a, pair.body_b, 'shape_b'),
                                   (pair.body_b, pair.body_a, 'shape_a')):
            if other in bodies and mine >= 0 and (shapes is None or getattr(pair, field) in shapes):
                name = labels[mine]
                if f'/g1/{hand}_hand_' not in name:
                    continue
                digit = next((d for d in ('thumb', *FINGERS) if f'_hand_{d}' in name), 'palm')
                touching.add(digit)
    return dict(thumb='thumb' in touching, fingers=sorted(touching & set(FINGERS)), palm='palm' in touching)


def hand_contact_center(env, hand: str, bodies):
    """Pressure centre of actual loaded hand contacts, in world coordinates.

    Uses the native body-local point convention, including contacts where the
    object is shape B. Returns None without applied hand load; proximity rows
    and contacts on the other hand cannot create a support point.
    """
    from scipy.spatial.transform import Rotation
    if hand not in ('left', 'right'):
        raise ValueError(f'Unknown hand: {hand}')
    snapshot = env.contacts
    if snapshot is None or snapshot.points_a_local_m is None or snapshot.points_b_local_m is None:
        return None
    poses = np.asarray(env.scene.body_q(), float)
    bodies = set(bodies)
    points, weights = [], []
    for index, pair in snapshot.force_bearing_pairs():
        if pair.body_a in bodies:
            other, local = pair.body_b, snapshot.points_b_local_m[index]
        elif pair.body_b in bodies:
            other, local = pair.body_a, snapshot.points_a_local_m[index]
        else:
            continue
        if other < 0 or f'/g1/{hand}_hand_' not in env.scene.labels[other]:
            continue
        pose = poses[other]
        points.append(pose[:3] + Rotation.from_quat(pose[3:]).apply(local))
        weights.append(np.linalg.norm(snapshot.spatial_forces_native[index][:3]))
    return np.average(points, axis=0, weights=weights) if points else None


def opposed(contacts: dict) -> bool:
    return bool(contacts['thumb'] and contacts['fingers'])


def _hand_open_check(env, hand, target, timeout_s):
    robot = env.robot
    goal = inspire_to_sim(target)
    worst = math.inf
    for _ in range(_periods(env, timeout_s)):
        env.control_period(1)
        worst = float(np.abs(robot.hand_q_rad()[hand] - goal).max())
        if worst <= OPEN_TOLERANCE_RAD:
            return worst
    raise ExpertFailure(f'{hand} hand not open with the thumb rotated after {timeout_s} s: a joint is {worst:.3f} rad '
                        f'from the preshape')


def grasp(env, object_label: str, hand: str = 'right', *, object_radius_m: float | None = None,
          grasp_height_m: float | None = None, lift_m: float = LIFT_M, pregrasp_back_m: float = PREGRASP_BACK_M,
          transit_clearance_m: float = TRANSIT_CLEARANCE_M,
          approach_clearance_m: float = APPROACH_CLEARANCE_M, approach_speed_mps: float = APPROACH_SPEED_MPS,
          close_s: float = CLOSE_S, approach_pause_m: float | None = None, correct_gain: float = CORRECT_GAIN,
          correct_every: int = CORRECT_EVERY, push_stop_m: float | None = None, pause_settle_s: float = PAUSE_SETTLE_S,
          lift_speed_mps: float | None = None, lift_settle_s: float | None = None,
          approach_hint=None, slide_settle_s: float = 0., pregrasp_up_m: float = 0.,
          transit_settle_s: float | None = None, slide_from_plan: bool = False, reaim_steps: int = 0,
          hold_s: float = HOLD_S, transit_line_mps: float | None = None, slide_path_gain: float | None = None,
          transit_seed=None, rebias_slide: bool = False, open_loop: bool = False, deep_m: float = 0.,
          close_cmd=None, transit_min_s: float | None = None, approach_min_s: float | None = None,
          still: dict | None = None, lift_natural: bool = False, slide_still: dict | None = None,
          grasp_axis: str = 'vertical', axis_up_m: float = 0., allow_curobo: bool = True,
          aim_offset_m=None, retry: dict | None = None, close_ramp_s: float = 0.,
          other_open_cmd=None, record: dict | None = None) -> dict:
    """Grasp the upright object ``object_label`` (instance name or body label) with ``hand`` and lift it ``lift_m``.

    ``object_radius_m`` (default the inscribed radius of its collision boxes) selects the web frame;
    ``grasp_height_m`` is the grasp point above the object's base on its axis (default half its height).
    ``approach_pause_m`` (default None: one straight slide) stops the approach that far before the grasp pose and
    settles the hand there (PAUSE_POSITION_M, PAUSE_ROTATION_RAD) before the rest of the slide, planned again from the
    measured hand, which settles on the grasp pose too: a light object then enters a still, aligned window.
    ``correct_gain`` and ``correct_every`` (control periods between updates) set the measured-hand correction of every
    reach (execute_reach's gain and update period). ``push_stop_m`` (default None) ends the slide onto the object where
    it has been moved that far, as a hand stops on touching, and the enclosure check follows (the last 5 cm of a slide
    can drift 8-9 mm and push a light object out of the window).
    ``pause_settle_s`` caps each of those settles (default PAUSE_SETTLE_S); ``lift_speed_mps`` is the lift's (default
    the approach speed) and ``lift_settle_s`` its settle (default execute_reach's). ``approach_hint`` (world unit
    vector, or an (approach, thumb axis) pair; default None) tries the candidates nearest it first (the one an arm
    raised on the way in is already oriented for; with the approach alone, a candidate with the thumb the other way
    can turn the wrist 2.5 rad in the transit). ``slide_settle_s`` (default 0) settles the single slide (no
    ``approach_pause_m``) on the grasp pose that long before the enclosure check: SONIC's arm trails a moving command.
    ``pregrasp_up_m`` (default 0) raises the pre-grasp that far: the transit settles there, clear of a support's rim
    under the sagging arm, and the slide runs down along a straight line onto the grasp. ``transit_settle_s`` caps the
    transit's settle (default execute_reach's). ``slide_from_plan`` (default False: from the measured hand) plans the
    single slide on from the transit's planned end pose and joints with its bias, as the paused slides are.
    ``reaim_steps`` (default 0): after the slide, while the object axis is outside the window, the object moved at most
    REAIM_PUSH_M and the miss is at most REAIM_MAX_M, the hand moves straight by the measured miss and settles again
    (a person's hand going on the last centimetres), at most that many times; the enclosure check then decides.
    ``hold_s`` is the hold after the lift before the retention check (default HOLD_S). ``approach_min_s`` (default
    None: reach.MIN_LINE_S) is the shortest duration of the pause's and the grasp pose's slides (a 1.5 cm slide
    otherwise takes 0.5 s). ``still`` (default None) is execute_reach's still settle for the transit's, the pause's and
    the grasp pose's settles: the arm rests still between single smooth corrections instead of the periodic updates.
    ``slide_still`` (default None) overrides keys of ``still`` for the single slide (no pause) and the re-aims, which
    then also rest: e.g. ``corrections: 0``, the window check and the re-aims deciding; False: no still rest there
    (slide_settle_s's periodic settle, none at 0). ``transit_min_s`` (default None: reach.MIN_LINE_S, 0.5 s) is the
    straight transit's shortest duration: an arm raised to the pre-grasp on the way in moves 0.06-0.18 rad in it, and
    the 0.5 s holds the hand nearly still. ``transit_line_mps`` (default None: a cuRobo transit) moves the hand to the
    pre-grasp along a straight line at that speed from the commanded arm, when the line is clear (else the cuRobo
    transit): an arm raised to the pre-grasp on the way in needs only its last centimetres, and cuRobo's shortest
    transit takes 1 s. ``slide_path_gain`` (default None: ``correct_gain``) is the single slide's correction gain while
    it moves (0: corrected only in its settle; the error of a moving arm is mostly SONIC's lag, and the bias it
    integrates overshoots once the arm catches up). ``transit_seed`` (nominal arm joints {name: rad}, joint-space bias
    in arm_joint_names order; default None): with ``transit_line_mps``, the straight transit starts from those nominal
    joints with that bias (an offset learned while the arm held them) and is corrected at ``correct_gain`` every
    ``correct_every`` instead of execute_reach's defaults. ``rebias_slide`` (default False): the single slide
    (``slide_from_plan``) starts with the transit's correction carried as the same hand displacement at the slide's end
    joints (_rebias), not as the same joint offsets (a joint bias learned with the elbow bent and carried onto the
    extended arm put the hand 10 cm off). ``open_loop`` (default False): the transit, the slide, the re-aims and the
    lift stream their plans without execute_reach's measured-hand correction; the re-aims then correct by the measured
    miss: once SONIC's arm has come to rest it holds the commanded joints, and corrections that integrate the arm's lag
    as an offset left the hand 2-7 cm off the grasp where the uncorrected arm stood 14-16 mm off.
    ``deep_m`` (default 0) commands the grasp pose that far further along the approach: the open-loop extended arm
    stops 5-20 mm short of it. ``close_cmd`` (default CLOSED) is the INSPIRE closing command: the simulated setpoint
    winds on to it past the contact and on opening must wind back first, so a finger stopped far from its command lets
    go late. ``close_ramp_s`` (default 0: at once) moves the command from the open hand to ``close_cmd`` smoothly over
    that long, inside ``close_s``. ``grasp_axis`` (default 'vertical'): object_geometry's axis; 'longest' grasps round
    the object's longest axis (a bread roll lying on a desk), the open hand kept above the surface it rests on
    (``support_z``). ``axis_up_m`` (default 0) plans and checks the window round the grasp axis raised that far (world
    up): a lying object lower than the window's radius is closed on from above without the fingers reaching under its
    support. ``allow_curobo`` (default True): False skips a candidate whose straight transit does not plan instead of
    planning a cuRobo transit (a task without the optional cuRobo environment). ``aim_offset_m`` (default None) is an
    (along the approach, across the window) offset in the web frame's approach_h / normal_h by which the commanded
    pre-grasp and grasp poses move together (the slide stays parallel), the enclosure still measured on the object: a
    task's calibrated mean of SONIC's systematic hand error at the grasp. ``retry`` (default None: off),
    {across_m, offset_m}: an axis outside the window and more than across_m (default 0) across it (+normal_h) after the
    slide backs the open hand along the slide to the pre-grasp and slides once more to the grasp pose moved by
    offset_m (along, across, web frame), then the window check again (the thumb can catch on the near side of a lying
    object); its optional pushed_m also retries a slide that moved the object more than pushed_m, inside the window or
    not. Returns the measured record of every step (also filled into ``record`` as the steps go, so it survives a
    failure); raises ExpertFailure at the first failed step (see the module docstring)."""
    if hand not in ('left', 'right'):
        raise ValueError(f'hand must be left or right: {hand!r}')
    robot, scene = env.robot, env.scene
    other = 'left' if hand == 'right' else 'right'
    record = record if record is not None else {}
    record.update(object=object_label, hand=hand)
    shapes = getattr(env, '_collision_shapes', None)
    if shapes is None:
        shapes = env._collision_shapes = collision_shapes(scene.model)

    env.stage = 'open_hand'
    # other_open_cmd (default HAND_OPEN): the other, free hand's open command (e.g. the thumb kept opposed the whole
    # episode, as the real teleop hand)
    robot.set_hands(**{hand: OPEN_THUMB_OPPOSED, other: HAND_OPEN if other_open_cmd is None else np.asarray(other_open_cmd, float)})
    record['open_residual_rad'] = _hand_open_check(env, hand, OPEN_THUMB_OPPOSED, OPEN_TIMEOUT_S)

    env.stage = 'plan_grasp'
    geometry = object_geometry(env, object_label, shapes, axis=grasp_axis)
    radius = float(object_radius_m if object_radius_m is not None else geometry['radius_m'])
    height = float(grasp_height_m if grasp_height_m is not None else geometry['height_m']/2)
    point = geometry['base'] + height*geometry['axis'] + np.array([0., 0., axis_up_m])
    frame = web_frame(hand, radius, THUMB_OPPOSED_RAD)
    shoulder, _ = scene.body_pose(f'g1/{hand}_shoulder_pitch_link')
    pelvis, _ = robot.pelvis_pose()
    candidates = [c for c in cylinder_grasp_candidates(
        frame, point, geometry['axis'], shoulder=shoulder, pelvis=pelvis, pelvis_yaw_rad=robot.yaw(),
        pregrasp_back_m=pregrasp_back_m,
        support_z=float(geometry['support_z'] if grasp_axis == 'longest' else geometry['base'][2])) if c.feasible]
    if pregrasp_up_m:
        candidates = [replace(c, pregrasp_pose=np.r_[c.pregrasp_pose[:3] + [0., 0., pregrasp_up_m], c.pregrasp_pose[3:]])
                      for c in candidates]
    if deep_m:  # the commanded grasp pose that far on along the approach (the enclosure is still measured)
        candidates = [replace(c, hand_pose=np.r_[c.hand_pose[:3] + deep_m*np.asarray(c.approach), c.hand_pose[3:]])
                      for c in candidates]
    if aim_offset_m is not None:  # both poses by the web-frame offset at the grasp pose's orientation
        local = float(aim_offset_m[0])*frame.approach_h + float(aim_offset_m[1])*frame.normal_h
        candidates = [replace(c, pregrasp_pose=np.r_[c.pregrasp_pose[:3] + quat_xyzw_to_rotation(c.hand_pose[3:]) @ local,
                                                     c.pregrasp_pose[3:]],
                              hand_pose=np.r_[c.hand_pose[:3] + quat_xyzw_to_rotation(c.hand_pose[3:]) @ local,
                                              c.hand_pose[3:]])
                      for c in candidates]
    if approach_hint is not None:  # (approach,) or (approach, thumb axis): world unit vectors
        hint = [np.asarray(v, float) for v in (approach_hint if np.ndim(approach_hint) == 2 else [approach_hint])]
        candidates.sort(key=lambda c: -sum(float(v @ h) for v, h in zip((c.approach, c.thumb_axis), hint)))
    record.update(object_radius_m=radius, grasp_point_m=point.tolist(), candidates=len(candidates),
                  window_margin_m=frame.window_margin_m, aim_offset_m=aim_offset_m)
    # the object's own shapes leave the world of the straight approach and the lift (the window screen covers them)
    exclude = object_bodies(env, object_label)
    tried, chosen = [], None
    commanded_arm = None
    if transit_line_mps and transit_seed is not None:
        commanded_arm = dict(transit_seed[0])
    elif transit_line_mps:
        from humanoid_newton.env.robot import UPPER_BODY
        held = robot.held_command().get('upper_body')
        if held is not None:
            commanded_arm = {n: float(v) for n, v in zip(UPPER_BODY, held[0]) if n.startswith(f'{hand}_')}
    for rank, candidate in enumerate(candidates):  # every candidate in rank order until one plans
        transit = None
        if commanded_arm is not None:
            transit = plan_line(env, hand, candidate.pregrasp_pose, start_arm=commanded_arm,
                                speed_mps=transit_line_mps, clearance_m=transit_clearance_m,
                                **({} if transit_min_s is None else dict(min_s=transit_min_s)))
            if not transit.success:
                transit = None
        if transit is None and not allow_curobo:
            tried.append(dict(rank=rank, cost=candidate.cost, transit='LINE_FAILED_NO_CUROBO'))
            continue
        if transit is None:
            transit = plan_reach(env, hand, candidate.pregrasp_pose, clearance_m=transit_clearance_m)
        row = dict(rank=rank, cost=candidate.cost, transit=transit.status,
                   transit_planning_s=transit.planning_wall_time_s, transit_clearance_m=transit.clearance_m)
        if transit.success:
            line = plan_line(env, hand, candidate.hand_pose, start_pose=candidate.pregrasp_pose,
                             start_arm=transit.end_joints(), speed_mps=approach_speed_mps, exclude_bodies=exclude,
                             clearance_m=approach_clearance_m)
            row.update(approach=line.status, line_deviation_m=line.response.get('max_line_deviation_m'),
                       approach_clearance=line.response.get('min_obstacle_clearance'))
            if line.success:
                chosen = (candidate, transit, line)
        tried.append(row)
        if chosen:
            break
    record['plans'] = tried
    if chosen is None:
        raise ExpertFailure(f'no grasp of {object_label} planned: ' +
                            '; '.join(f'#{t["rank"]} transit {t["transit"]}' + (f', approach {t["approach"]}'
                                                                                 if 'approach' in t else '')
                                      for t in tried) if tried else f'no feasible grasp candidate for {object_label}')
    candidate, transit, line = chosen

    env.stage = 'orient_hand'
    # the transit keeps execute_reach's default correction: the slow one acts once the hand stands still, and over a
    # transit's whole path SONIC's offset went uncorrected (27 mm off, the hand hit the object)
    if transit_seed is not None and transit.status.startswith('LINE'):
        moved = execute_reach(env, transit, settle_s=transit_settle_s, initial_bias=transit_seed[1],
                              gain=correct_gain, correct_every=correct_every, correct=not open_loop, still=still)
    else:  # a missed pre-grasp: notice
        moved = execute_reach(env, transit, settle_s=transit_settle_s, correct=not open_loop, still=still)
    record['transit'] = moved
    start_object = np.asarray(scene.body_q()[geometry['body']][:3], float).copy()

    env.stage = 'approach_object'
    bias = moved['bias']
    slide_min = {} if approach_min_s is None else dict(min_s=approach_min_s)
    # corrected and settled at the web origin: there a 0.046 rad wrist error with 4 mm at the hand base still put
    # the object axis 9 mm across the 7 mm window margin
    settle = dict(settle_s=pause_settle_s, position_tolerance_m=PAUSE_POSITION_M,
                  rotation_tolerance_rad=PAUSE_ROTATION_RAD, point_h=frame.origin_h,
                  point_rot_weight=PAUSE_ROT_WEIGHT, path_gain=CORRECT_GAIN, path_correct_every=CORRECT_EVERY,
                  still=still)
    if approach_pause_m:
        # The hand settles short of the object (the thumb still clear of it) until the slow correction has taken
        # SONIC's static arm offset out. Each slide continues the previous plan (its end pose and joints) with that
        # plan's bias, as the lift does: planned from the measured joints, which already carry the offset the bias
        # corrects, the hand jumped by the bias at the start of the slide (15 mm across).
        direction = candidate.hand_pose[:3] - candidate.pregrasp_pose[:3]
        direction /= np.linalg.norm(direction)
        pause = np.r_[candidate.hand_pose[:3] - approach_pause_m*direction, candidate.hand_pose[3:]]
        short = plan_line(env, hand, pause, start_pose=candidate.pregrasp_pose, start_arm=transit.end_joints(),
                          speed_mps=approach_speed_mps, exclude_bodies=exclude, clearance_m=approach_clearance_m,
                          **slide_min)
        if not short.success:
            raise ExpertFailure(f'approach to the pause {approach_pause_m*100:.0f} cm short not planned: '
                                f'{short.status}')
        paused = execute_reach(env, short, initial_bias=bias, gain=correct_gain, correct_every=correct_every,
                               **settle)
        record['approach_pause'] = paused
        bias = paused['bias']
        start, start_arm = pause, short.end_joints()
    elif slide_from_plan:  # on from the transit's plan, its bias carried
        start, start_arm = candidate.pregrasp_pose, transit.end_joints()
    else:  # the straight approach starts where the hand measurably is (the transit's error is a notice, not a stop)
        start, start_arm = pose7(*_hand_pose_world(env, hand)), None
    line = plan_line(env, hand, candidate.hand_pose, start_pose=start, start_arm=start_arm,
                     speed_mps=approach_speed_mps, exclude_bodies=exclude, clearance_m=approach_clearance_m,
                     **slide_min)
    record['approach_plan'] = dict(start_pose=np.asarray(start).tolist(), status=line.status,
                                   line_deviation_m=line.response.get('max_line_deviation_m'),
                                   clearance=line.response.get('min_obstacle_clearance'))
    if not line.success:
        raise ExpertFailure(f'straight approach to the grasp pose not planned: {line.status}')
    pushed_stop = None
    if push_stop_m is not None:
        def pushed_stop():
            return float(np.linalg.norm(np.asarray(scene.body_q()[geometry['body']][:3]) - start_object)) > push_stop_m
    if rebias_slide and slide_from_plan and not approach_pause_m:
        bias = _rebias(env, hand, bias, transit.end_joints(), line.end_joints())
        record['slide_bias'] = np.asarray(bias).tolist()
    # the single slide's and the re-aims' still settle (slide_still over still): a rest then the window check, the
    # re-aims correcting a miss as slow moves (no jerking through the grasp's corrections)
    sstill = None if still is None or slide_still is False else dict(still, **(slide_still or {}))
    if approach_pause_m:  # the hand also settles on the grasp pose (it trailed 7 mm short without)
        slid = execute_reach(env, line, initial_bias=bias, gain=correct_gain, correct_every=correct_every,
                             stop=pushed_stop, **settle)
    else:  # then straight to the window check (after slide_settle_s on the grasp pose)
        # corrected at the web origin, as the paused slides: corrected at the hand base, its 2 cm and 0.15 rad left
        # the object's axis 3-5 cm off in the window
        slid = execute_reach(env, line, initial_bias=None if open_loop else bias, gain=correct_gain,
                             correct_every=correct_every, settle=slide_settle_s > 0 or sstill is not None,
                             settle_s=slide_settle_s or None, stop=pushed_stop, path_gain=slide_path_gain,
                             path_correct_every=CORRECT_EVERY if slide_path_gain else None, point_h=frame.origin_h, point_rot_weight=PAUSE_ROT_WEIGHT, correct=not open_loop,
                             still=sstill)
    record['approach'] = slid

    env.stage = 'settle_hand'
    web = inspire_web(hand, THUMB_OPPOSED_RAD)
    origin = frame.origin_h

    def enclosure():
        hand_p, hand_q = scene.body_pose(f'g1/{hand}_hand_base_link')
        r_hand = quat_xyzw_to_rotation([*hand_q[1:], hand_q[0]])
        now = object_geometry(env, object_label, shapes, axis=grasp_axis)
        axis_h = r_hand.T @ now['axis']
        base_h = r_hand.T @ (now['base'] + height*now['axis'] + np.array([0., 0., axis_up_m]) - hand_p)
        closest = base_h + ((origin - base_h) @ axis_h)*axis_h
        offset = closest - origin
        pushed = float(np.linalg.norm(np.asarray(scene.body_q()[geometry['body']][:3]) - start_object))
        return (bool(web.window_contains(radius, closest)[0]), offset, r_hand @ offset, pushed,
                math.degrees(math.acos(min(1., abs(float(axis_h @ frame.axis_h))))))

    inside, offset, offset_world, pushed, tilt = enclosure()
    goal_pose, reaims = np.asarray(candidate.hand_pose, float), []
    for _ in range(reaim_steps):
        if inside or pushed > REAIM_PUSH_M or float(np.linalg.norm(offset)) > REAIM_MAX_M:
            break
        env.stage = 'reaim_hand'
        target = np.r_[goal_pose[:3] + REAIM_GAIN*offset_world, goal_pose[3:]]
        step = plan_line(env, hand, target, start_pose=goal_pose, start_arm=line.end_joints(),
                         speed_mps=approach_speed_mps, exclude_bodies=exclude, clearance_m=0., **slide_min)
        if not step.success:
            reaims.append(dict(status=step.status))
            break
        slid = execute_reach(env, step, initial_bias=slid['bias'], gain=correct_gain, correct_every=correct_every,
                             settle=slide_settle_s > 0 or sstill is not None, settle_s=slide_settle_s or None,
                             point_h=frame.origin_h, point_rot_weight=PAUSE_ROT_WEIGHT, correct=not open_loop,
                             still=sstill)
        reaims.append(dict(miss_m=offset_world.tolist(), status=step.status, error_m=slid['position_error_m']))
        goal_pose, line = target, step
        inside, offset, offset_world, pushed, tilt = enclosure()
    retried = None
    if retry and ((not inside and float(offset @ frame.normal_h) > retry.get('across_m', 0.))
                  or (retry.get('pushed_m') is not None and pushed > retry['pushed_m'])):
        # back along the slide (the open hand off the roll's side), then the slide again to the moved grasp pose
        first = dict(axis_offset_m=[float(offset @ frame.approach_h), float(offset @ frame.normal_h)],
                     object_moved_m=pushed)
        env.stage = 'retry_approach'
        back = plan_line(env, hand, candidate.pregrasp_pose, start_pose=goal_pose, start_arm=line.end_joints(),
                         speed_mps=approach_speed_mps, exclude_bodies=exclude, clearance_m=0., **slide_min)
        retried = dict(first=first, back_status=back.status)
        if back.success:
            backed = execute_reach(env, back, initial_bias=slid['bias'], gain=correct_gain,
                                   correct_every=correct_every, correct=not open_loop, settle=False)
            shift = float(retry['offset_m'][0])*frame.approach_h + float(retry['offset_m'][1])*frame.normal_h
            target = np.r_[candidate.hand_pose[:3] + quat_xyzw_to_rotation(candidate.hand_pose[3:]) @ shift,
                           candidate.hand_pose[3:]]
            again = plan_line(env, hand, target, start_pose=candidate.pregrasp_pose, start_arm=back.end_joints(),
                              speed_mps=approach_speed_mps, exclude_bodies=exclude, clearance_m=approach_clearance_m,
                              **slide_min)
            retried.update(back_error_m=backed['position_error_m'], again_status=again.status)
            backed_object = np.asarray(scene.body_q()[geometry['body']][:3], float).copy()
            again_stop = None
            if push_stop_m is not None:  # pushed from where the retreat left the object
                def again_stop():
                    return float(np.linalg.norm(np.asarray(scene.body_q()[geometry['body']][:3])
                                                - backed_object)) > push_stop_m
            if again.success:
                slid = execute_reach(env, again, initial_bias=backed['bias'], gain=correct_gain,
                                     correct_every=correct_every, settle=slide_settle_s > 0 or sstill is not None,
                                     settle_s=slide_settle_s or None, stop=again_stop, point_h=frame.origin_h,
                                     point_rot_weight=PAUSE_ROT_WEIGHT, correct=not open_loop, still=sstill)
                retried['approach'] = {k: v for k, v in slid.items() if k != 'trace'}
                goal_pose, line = target, again
                inside, offset, offset_world, pushed, tilt = enclosure()
    env.stage = 'settle_hand'
    record['enclosure'] = dict(inside_window=inside, axis_offset_m=[float(offset @ frame.approach_h),
                                                                    float(offset @ frame.normal_h)],
                               axis_tilt_deg=tilt, object_moved_m=pushed, reaims=reaims, retry=retried)
    if not inside:
        raise ExpertFailure(f'{object_label} axis outside the thumb-index window after the approach: '
                            f'{1e3*offset @ frame.approach_h:.0f} mm along the approach, '
                            f'{1e3*offset @ frame.normal_h:.0f} mm across (object moved {1e3*pushed:.0f} mm)')

    env.stage = 'close_hand'
    shut = CLOSED if close_cmd is None else np.asarray(close_cmd, float)
    opened = np.asarray(robot.hand_cmd()[hand], float).copy()
    ramp = _periods(env, close_ramp_s) if close_ramp_s > 0 else 0
    if not ramp:
        robot.set_hands(**{hand: shut})
    seen = []
    for k in range(max(_periods(env, close_s), ramp)):
        if ramp and k < ramp:
            u = (k + 1)/ramp
            robot.set_hands(**{hand: opened + u*u*(3. - 2.*u)*(shut - opened)})
        env.control_period(1)
        seen.append(hand_contacts(env, hand, object_bodies(env, object_label)))

    env.stage = 'confirm_grasp'
    contacts = seen[-1]
    record['closed_contacts'] = contacts
    record['closed_hand_state'] = robot.hand_state()[hand].tolist()
    if not opposed(contacts):
        raise ExpertFailure(f'no opposed grasp of {object_label}: thumb contact {contacts["thumb"]}, finger '
                            f'contacts {contacts["fingers"] or "none"}, palm {contacts["palm"]}')

    env.stage = 'lift_check'
    before = np.asarray(scene.body_q()[geometry['body']][:3], float).copy()
    lift = None
    if lift_natural:
        # ``lift_natural`` (default False): the held cylinder's twist about its own axis is free, so the lift goal
        # keeps only the grasp point lift_m higher and the object axis upright, the arm the most natural one
        # (natural_arm_ik with point_h/axis_h), reached in joint space. The fixed-orientation line
        # bent the wrist 0.12 -> 1.08 rad over a 12 cm lift, where a real operator's wrist stays straight.
        from scipy.spatial.transform import Rotation
        from .whole_body import natural_arm_ik
        kin = getattr(env, '_arm_kinematics', None)
        names = list(robot.names)
        root, body = np.asarray(robot.obs['floating_base_pose'], float), np.asarray(robot.obs['body_q'], float)
        commanded = dict(line.end_joints())
        body = body.copy()
        for name, value in commanded.items():
            body[names.index(name)] = value
        kin.set(root, dict(zip(names, body)))
        hp, hr = kin.hand_pose(hand)
        now = object_geometry(env, object_label, shapes, axis=grasp_axis)
        point_w = now['base'] + height*now['axis']
        point_h, axis_h = hr.T @ (point_w - hp), hr.T @ now['axis']
        upright = Rotation.align_vectors([[0., 0., 1.]], [axis_h])[0].as_matrix()
        sol, ep, er, natural = natural_arm_ik(kin, root, body, names, hand, point_w + [0., 0., lift_m], upright,
                                              point_h=point_h, axis_h=axis_h)
        record['lift_natural'] = dict(natural=natural, ik_residual_m=ep, ik_axis_rad=er) if sol else dict(failed=True)
        if sol is not None:
            lift = plan_joints(env, hand, sol, start_arm=commanded, speed_mps=lift_speed_mps or approach_speed_mps,
                               exclude_bodies=exclude, clearance_m=0.)
            if not lift.success:
                record['lift_natural']['plan'] = lift.status
                lift = None
    if lift is None:
        target = np.r_[goal_pose[:3] + np.array([0., 0., lift_m]), goal_pose[3:]]
        lift = plan_line(env, hand, target, start_pose=goal_pose, start_arm=line.end_joints(),
                         speed_mps=lift_speed_mps or approach_speed_mps, exclude_bodies=exclude, clearance_m=0.)
    if not lift.success:
        raise ExpertFailure(f'lift of {lift_m*100:.0f} cm not planned: {lift.status}')
    lifted = execute_reach(env, lift, initial_bias=slid['bias'], gain=correct_gain, correct_every=correct_every,
                           settle_s=lift_settle_s, correct=not open_loop)
    for _ in range(_periods(env, hold_s)):
        env.control_period(1)
    contacts = hand_contacts(env, hand, object_bodies(env, object_label))
    rise = float(np.asarray(scene.body_q()[geometry['body']][2]) - before[2])
    record.update(lift=lifted, lift_contacts=contacts, object_rise_m=rise,
                  hand_pose_after_lift=pose7(*_hand_pose_world(env, hand)).tolist())
    if not opposed(contacts):
        raise ExpertFailure(f'{object_label} not retained after the {lift_m*100:.0f} cm lift: thumb contact '
                            f'{contacts["thumb"]}, finger contacts {contacts["fingers"] or "none"}; object rose '
                            f'{1e3*rise:.0f} mm')
    return record


def _rebias(env, hand, bias, from_joints, to_joints) -> np.ndarray:
    """A joint-space correction ``bias`` (arm_joint_names order) learned at the arm joints ``from_joints``, as the
    joint offsets that move the hand base by the same twist at ``to_joints`` (damped least squares; the measured
    body and base, the arm replaced)."""
    from .reach import ArmKinematics, arm_joint_names, dls_step, measured_joints
    kin = getattr(env, '_arm_kinematics', None) or ArmKinematics()
    env._arm_kinematics = kin
    names = list(arm_joint_names(hand))
    base = np.asarray(env.robot.obs['floating_base_pose'], float)
    joints = measured_joints(env)
    kin.set(base, {**joints, **from_joints})
    twist = kin.jacobian(f'{hand}_hand_base_link', names) @ np.asarray(bias, float)
    kin.set(base, {**joints, **to_joints})
    return dls_step(kin.jacobian(f'{hand}_hand_base_link', names), twist)


def _hand_pose_world(env, hand):
    p, q = env.scene.body_pose(f'g1/{hand}_hand_base_link')
    return p, quat_xyzw_to_rotation([*q[1:], q[0]])
