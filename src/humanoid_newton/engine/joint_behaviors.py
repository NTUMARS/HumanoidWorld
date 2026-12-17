"""Per-substep joint behaviours of articulated household fixtures (magnetic door seals).

A refrigerator door closer and magnetic gasket are emulated by this law: within 30 % of the travel from the closed stop the hinge drive targets
the closed stop with stiffness ``max*exp(-3|q|)`` clipped to ``[min, max]``; beyond it the drive
targets the open stop with the minimum stiffness, so an opened door stays open. Newton has no
behaviour scripts, so the law is applied before every solver substep as a torque couple about
the hinge axis (door body and its parent), through the manager's state-force callbacks.

``hold_open_fraction`` (optional, default ``1 - engage_fraction``) limits the hold-open
pull to that final fraction of the travel before the open stop; in between the hinge is free apart from
damping, like a real door hinge with an open-stop detent. ``0`` means no hold-open pull at all (the eai
fridge: its real doors stop where they are released). With a whole-range hold-open, a door
pushed to 61 deg and released swung back to 85 deg.

A fixture declares the behaviour in its ``asset.json`` ``joint_behaviors`` list (SI units)::

    {"kind": "magnetic_door", "joint": "main_door/hinge", "closed_rad": 0.0, "open_rad": -1.658,
     "engage_fraction": 0.3, "hold_open_fraction": 0.15, "stiffness_nm_per_rad": [2.0, 20.0],
     "decay_per_rad": 3.0, "damping_nm_s_per_rad": 1.0}

``joint`` is the joint prim path relative to the fixture's source prim. The damping is added to the
passive drive damping authored on the joint in the fixture asset.

``cam_latch`` (a microwave door's spring hooks): within ``contact_gap_m`` of travel before the
closed stop, measured at ``latch_radius_m`` from the hinge, the hooks ride a cam that deflects their
springs by ``cam_max_deflection_m*sin(pi*s/gap)^2`` (``s`` the hook insertion). Up to the crest the
springs resist closing; past it they pull the door in. A door that reaches the closed stop after the
crest is latched: a stiff hold (``hold_*``) keeps it closed for the rest of the episode (no release
button). Torques act on the hinge as above::

    {"kind": "cam_latch", "joint": "door_hinge", "closed_rad": 0.0, "open_rad": -1.833,
     "latch_radius_m": 0.33, "contact_gap_m": 0.014, "cam_max_deflection_m": 0.003, "hooks": 2,
     "spring_preload_n": 4.0, "spring_stiffness_n_per_m": 3000.0, "cam_damping_ns_per_m": 8.0,
     "rebound_damping_nm_s_per_rad": 6.0, "hold_stiffness_nm_per_rad": 400.0, "hold_damping_nm_s_per_rad": 2.0, "hold_torque_limit_nm": 20.0}

``soft_close`` (a pedal bin's lid damper): viscous damping that acts only while the joint moves towards its
closed stop; opening is left to the joint's own passive damping. MuJoCo's joint damping acts both ways. The hinge
axis follows the parent body, which may be floating (the bin stands loose in some layouts)::

    {"kind": "soft_close", "joint": "cover_hinge", "closed_rad": 0.0, "open_rad": 1.4835,
     "close_damping_nm_s_per_rad": 0.6}

``lever_latch`` (a lever-handle door's latch bolt): two
joints, the door ``joint`` and its lever ``handle_joint`` (rest at 0). The bolt is retracted while the lever is turned
``unlatch_rad`` or more from rest. A latched door is held at its closed stop by a stiff, torque-limited couple (the bolt
in its strike); turning the lever unlatches it. A door within ``relatch_rad`` of the closed stop with the lever
released latches again (the bolt's bevel rides over the strike when the door is shut). The source runtime set the
hinge limits to +-0.04 deg instead; joint limits are fixed in a compiled model, hence the hold. The lever's return
spring is part of the lock: ``lever_spring_nm_per_rad`` towards ``lever_preload_rad`` beyond the rest stop (the lever
rests preloaded against its stop at 0; a USD drive target beyond the joint limits is moved to their middle by Newton
1.5.1's importer, so the spring cannot be a drive), plus ``lever_damping_nm_s_per_rad``::

    {"kind": "lever_latch", "joint": "hinge", "handle_joint": "handle_joint", "closed_rad": 0.0, "open_rad": -1.693,
     "unlatch_rad": 0.3142, "relatch_rad": 0.0262, "hold_stiffness_nm_per_rad": 400.0,
     "hold_damping_nm_s_per_rad": 4.0, "hold_torque_limit_nm": 150.0, "lever_spring_nm_per_rad": 1.5,
     "lever_preload_rad": 0.349, "lever_damping_nm_s_per_rad": 0.02}

``rotary_detent`` (a rotary selector switch, e.g. a microwave's power knob): ``positions`` click stops ``pitch_rad``
apart from ``first_rad``. Within half a pitch of the outermost stops a spring-loaded ball in a V-notched wheel pulls
the knob into the nearest stop with ``-detent_torque_nm*sin(pi*u)``, ``u`` the offset from that stop in pitches
(-0.5..0.5): zero at the stop, ``detent_torque_nm`` at the crest between two stops, where it flips, so a released knob
never rests between two clicks (a sinusoid over the whole pitch vanishes at the crest too and friction held the knob
there). The switch's end stops are the joint limits; its Coulomb friction and damping are the
joint's own (``newton:friction``, drive damping). The axis follows the parent body::

    {"kind": "rotary_detent", "joint": "power_knob_joint", "first_rad": 0.0, "pitch_rad": 0.7854, "positions": 5,
     "detent_torque_nm": 0.06}

``spring_timer`` (a microwave's clockwork timer knob): winding it from ``zero_rad`` towards ``end_rad`` works against
the mainspring (``spring_torque_nm``, constant while wound); released, an escapement lets it run back to zero at the
real rate, one minute of the printed scale per minute (``scale_rad``/``scale_min``: the dial's printed marks, angles
from ``zero_rad`` towards ``end_rad``, piecewise linear in between). The escapement is an anchor that runs down at that
rate, ``spring_torque_nm/escapement_stiffness_nm_per_rad`` ahead of the knob at rest, and holds the knob back with a
stiff one-sided couple (``escapement_stiffness_nm_per_rad``), positions only, no speed test:
- winding: a knob ahead of the anchor carries it along (the ratchet slips forward), the hand feels the mainspring;
  released, the knob settles back by the ratchet's play (``spring_torque_nm/stiffness``) and runs down;
- turned back by hand: the escapement gives elastically and resists up to ``slip_torque_nm``, beyond that its clutch
  slips (cancelling a timer by turning it to 0); released, the stored give (at most ``slip_torque_nm/stiffness``)
  springs back.
(No speed test: the knob's small rebound would read as winding and let a push below the slip torque ratchet it
back.) Needs the physics substep (``JointBehaviors(..., dt=...)``)::

    {"kind": "spring_timer", "joint": "timer_knob_joint", "zero_rad": 0.0, "end_rad": 5.03,
     "scale_rad": [0.0, 0.31, 1.57, 3.14, 5.03], "scale_min": [0, 1, 5, 10, 30], "spring_torque_nm": 0.03,
     "escapement_stiffness_nm_per_rad": 4.0, "slip_torque_nm": 0.1}
"""
import json
import math
from pathlib import Path

import warp as wp

FIELDS = {'kind', 'joint', 'closed_rad', 'open_rad', 'engage_fraction', 'stiffness_nm_per_rad',
          'decay_per_rad', 'damping_nm_s_per_rad', 'hold_open_fraction', 'reference'}
OPTIONAL = {'hold_open_fraction', 'reference'}
NUMBERS = ('closed_rad', 'open_rad', 'engage_fraction', 'decay_per_rad', 'damping_nm_s_per_rad')
LATCH_FIELDS = {'kind', 'joint', 'closed_rad', 'open_rad', 'latch_radius_m', 'contact_gap_m', 'cam_max_deflection_m',
                'hooks', 'spring_preload_n', 'spring_stiffness_n_per_m', 'cam_damping_ns_per_m', 'rebound_damping_nm_s_per_rad',
                'hold_stiffness_nm_per_rad', 'hold_damping_nm_s_per_rad', 'hold_torque_limit_nm', 'reference'}
# (the lever_* fields belong to the lever latch: LEVER_FIELDS below)
LATCH_SEATED_RAD = .003  # a door within this of the closed stop is seated (the stop is a soft joint limit)
SOFT_FIELDS = {'kind', 'joint', 'closed_rad', 'open_rad', 'close_damping_nm_s_per_rad', 'reference'}
LEVER_FIELDS = {'kind', 'joint', 'handle_joint', 'closed_rad', 'open_rad', 'unlatch_rad', 'relatch_rad',
                'hold_stiffness_nm_per_rad', 'hold_damping_nm_s_per_rad', 'hold_torque_limit_nm',
                'lever_spring_nm_per_rad', 'lever_preload_rad', 'lever_damping_nm_s_per_rad', 'reference'}
DETENT_FIELDS = {'kind', 'joint', 'first_rad', 'pitch_rad', 'positions', 'detent_torque_nm', 'reference'}
TIMER_FIELDS = {'kind', 'joint', 'zero_rad', 'end_rad', 'scale_rad', 'scale_min', 'spring_torque_nm',
                'escapement_stiffness_nm_per_rad', 'slip_torque_nm', 'reference'}
TIMER_SCALE_MAX = 16  # printed marks per timer dial (kernel parameter row)


def _finite(values):
    return all(type(v) in (int, float) and math.isfinite(v) for v in values)


def validate_rotary_detent(spec):
    if set(spec) - DETENT_FIELDS or not DETENT_FIELDS - {'reference'} <= set(spec) \
            or not isinstance(spec['joint'], str) or not spec['joint']:
        raise ValueError(f'Rotary detent needs the fields {sorted(DETENT_FIELDS)}: {spec}')
    if not _finite([spec['first_rad'], spec['pitch_rad'], spec['detent_torque_nm']]) or type(spec['positions']) is not int:
        raise ValueError(f'Rotary detent requires finite numbers and an integer position count: {spec}')
    if not (spec['pitch_rad'] > 0 and spec['positions'] >= 2 and spec['detent_torque_nm'] >= 0):
        raise ValueError(f'Rotary detent parameters out of range: {spec}')


def rotary_detent_torque(q, spec):
    """Detent torque (N m, along the joint axis) of a rotary selector; reference for the kernel."""
    s, pitch = q - spec['first_rad'], spec['pitch_rad']
    if s < -pitch/2 or s > (spec['positions'] - 1)*pitch + pitch/2:
        return 0.
    u = s/pitch - math.floor(s/pitch + .5)  # from the nearest stop, -0.5..0.5 pitch
    return -spec['detent_torque_nm']*math.sin(math.pi*u)


def rotary_detent_position(q, spec):
    """Index of the click stop nearest to ``q`` (clipped to the switch's positions)."""
    k = round((q - spec['first_rad'])/spec['pitch_rad'])
    return min(max(k, 0), spec['positions'] - 1)


def validate_spring_timer(spec):
    if set(spec) - TIMER_FIELDS or not TIMER_FIELDS - {'reference'} <= set(spec) \
            or not isinstance(spec['joint'], str) or not spec['joint']:
        raise ValueError(f'Spring timer needs the fields {sorted(TIMER_FIELDS)}: {spec}')
    scale_rad, scale_min = spec['scale_rad'], spec['scale_min']
    if not (isinstance(scale_rad, list) and isinstance(scale_min, list) and 2 <= len(scale_rad) == len(scale_min)
            <= TIMER_SCALE_MAX and _finite(scale_rad + scale_min) and _finite(
                [spec[k] for k in ('zero_rad', 'end_rad', 'spring_torque_nm', 'escapement_stiffness_nm_per_rad',
                                   'slip_torque_nm')])):
        raise ValueError(f'Spring timer requires finite numbers and matching scales (2-{TIMER_SCALE_MAX} marks): {spec}')
    travel = abs(spec['end_rad'] - spec['zero_rad'])
    if not (travel > 0 and scale_rad[0] == 0 and scale_min[0] == 0
            and all(b > a for a, b in zip(scale_rad, scale_rad[1:])) and all(b > a for a, b in zip(scale_min, scale_min[1:]))
            and scale_rad[-1] <= travel + 1e-6 and spec['spring_torque_nm'] >= 0
            and spec['escapement_stiffness_nm_per_rad'] > 0 and spec['slip_torque_nm'] > spec['spring_torque_nm']):
        raise ValueError(f'Spring timer parameters out of range: {spec}')


def timer_minutes(wound_rad, spec):
    """Minutes shown by the dial at ``wound_rad`` from zero (piecewise linear between the printed marks)."""
    import numpy as np
    return float(np.interp(wound_rad, spec['scale_rad'], spec['scale_min']))


def _timer_run_rate(s, spec):
    """Escapement run-down speed (rad/s, >= 0) at ``s`` rad wound: one printed minute per minute."""
    rad, mins = spec['scale_rad'], spec['scale_min']
    for k in range(1, len(rad)):
        if s <= rad[k] or k == len(rad) - 1:
            return (rad[k] - rad[k-1])/(mins[k] - mins[k-1])/60.
    return 0.


def spring_timer_step(q, spec, anchor, dt):
    """Timer torque (N m, along the joint axis) and the escapement anchor (rad wound) after one substep; reference for
    the kernel."""
    sign = 1. if spec['end_rad'] > spec['zero_rad'] else -1.
    s = sign*(q - spec['zero_rad'])
    k, slip, spring = spec['escapement_stiffness_nm_per_rad'], spec['slip_torque_nm'], spec['spring_torque_nm']
    anchor = max(anchor - _timer_run_rate(anchor, spec)*dt, 0.)
    anchor = max(anchor, s)  # winding: the ratchet slips forward, the anchor is carried with the knob
    anchor = min(anchor, s + slip/k)  # turned back harder than the slip torque, the clutch slips
    hold = min(max(k*(anchor - s), 0.), slip)
    torque = (-spring if s > 0 else 0.) + hold
    return sign*torque, anchor


def validate_lever_latch(spec):
    if set(spec) - LEVER_FIELDS or not LEVER_FIELDS - {'reference'} <= set(spec) \
            or not all(isinstance(spec[k], str) and spec[k] for k in ('joint', 'handle_joint')):
        raise ValueError(f'Lever latch needs the fields {sorted(LEVER_FIELDS)}: {spec}')
    values = [spec[k] for k in LEVER_FIELDS - {'kind', 'joint', 'handle_joint', 'reference'}]
    if any(type(v) not in (int, float) or not math.isfinite(v) for v in values):
        raise ValueError(f'Lever latch requires finite numbers: {spec}')
    if not (spec['open_rad'] != spec['closed_rad'] and spec['unlatch_rad'] > 0 and spec['relatch_rad'] > 0
            and spec['hold_stiffness_nm_per_rad'] > 0 and spec['hold_damping_nm_s_per_rad'] >= 0
            and spec['hold_torque_limit_nm'] > 0 and spec['lever_spring_nm_per_rad'] >= 0
            and spec['lever_preload_rad'] >= 0 and spec['lever_damping_nm_s_per_rad'] >= 0):
        raise ValueError(f'Lever latch parameters out of range: {spec}')


def lever_spring_torque(handle_q, handle_qd, spec):
    """Torque (N m, along the lever joint's axis) of the lock's return spring; reference for the kernel. The lever
    rests at its upper stop 0 and turns towards negative angles; the spring pulls towards +preload."""
    return (spec['lever_spring_nm_per_rad']*(spec['lever_preload_rad'] - handle_q)
            - spec['lever_damping_nm_s_per_rad']*handle_qd)


def lever_latch_step(q, qd, handle_q, spec, latched):
    """Hinge torque (N m, along the joint axis) of the lever latch and its next latched state; reference for the
    kernel. The latch state updates before the torque, as in the kernel."""
    sign = 1. if spec['open_rad'] > spec['closed_rad'] else -1.
    opening, speed = sign*(q - spec['closed_rad']), sign*qd
    turned = abs(handle_q) >= spec['unlatch_rad']
    if latched and turned:
        latched = False
    elif not latched and not turned and opening <= spec['relatch_rad']:
        latched = True
    if not latched:
        return 0., False
    limit = spec['hold_torque_limit_nm']
    return sign*min(max(-spec['hold_stiffness_nm_per_rad']*opening - spec['hold_damping_nm_s_per_rad']*speed, -limit),
                    limit), True


def validate_soft_close(spec):
    if set(spec) - SOFT_FIELDS or not SOFT_FIELDS - {'reference'} <= set(spec) or not isinstance(spec['joint'], str) \
            or not spec['joint']:
        raise ValueError(f'Soft close needs the fields {sorted(SOFT_FIELDS)}: {spec}')
    values = [spec[name] for name in ('closed_rad', 'open_rad', 'close_damping_nm_s_per_rad')]
    if any(type(v) not in (int, float) or not math.isfinite(v) for v in values) \
            or spec['close_damping_nm_s_per_rad'] < 0 or spec['open_rad'] == spec['closed_rad']:
        raise ValueError(f'Soft close parameters out of range: {spec}')


def soft_close_torque(q, qd, spec):
    """Hinge torque (N m, along the joint axis) of the soft-close damper; reference for the kernel."""
    closing = qd*(spec['closed_rad'] - spec['open_rad']) > 0
    return -spec['close_damping_nm_s_per_rad']*qd if closing else 0.


def validate_cam_latch(spec):
    if set(spec) - LATCH_FIELDS or not LATCH_FIELDS - {'reference'} <= set(spec) or not isinstance(spec['joint'], str):
        raise ValueError(f'Cam latch needs the fields {sorted(LATCH_FIELDS)}: {spec}')
    values = [spec[name] for name in LATCH_FIELDS - {'kind', 'joint', 'reference'}]
    if any(type(v) not in (int, float) or not math.isfinite(v) for v in values) or type(spec['hooks']) is not int:
        raise ValueError(f'Cam latch requires finite numbers and an integer hook count: {spec}')
    if not (spec['latch_radius_m'] > 0 and 0 < spec['cam_max_deflection_m'] < spec['contact_gap_m']
            and spec['hooks'] >= 1 and spec['open_rad'] != spec['closed_rad'] and spec['hold_stiffness_nm_per_rad'] > 0
            and spec['hold_torque_limit_nm'] > 0 and min(spec['spring_preload_n'], spec['spring_stiffness_n_per_m'],
                                                          spec['cam_damping_ns_per_m'], spec['rebound_damping_nm_s_per_rad'],
                                                          spec['hold_damping_nm_s_per_rad']) >= 0):
        raise ValueError(f'Cam latch parameters out of range: {spec}')


def validate_joint_behavior(spec):
    if isinstance(spec, dict) and spec.get('kind') == 'bistable_switch':
        from .bistable_switch import validate_bistable_switch
        return validate_bistable_switch(spec)

    if isinstance(spec, dict) and spec.get('kind') == 'rotary_detent':
        return validate_rotary_detent(spec)
    if isinstance(spec, dict) and spec.get('kind') == 'spring_timer':
        return validate_spring_timer(spec)
    if isinstance(spec, dict) and spec.get('kind') == 'lever_latch':
        return validate_lever_latch(spec)
    if isinstance(spec, dict) and spec.get('kind') == 'handle_latch':
        from .handle_latch import validate_handle_latch
        return validate_handle_latch(spec)
    if isinstance(spec, dict) and spec.get('kind') == 'cam_latch':
        return validate_cam_latch(spec)
    if isinstance(spec, dict) and spec.get('kind') == 'soft_close':
        return validate_soft_close(spec)
    if not isinstance(spec, dict) or set(spec) - FIELDS or not FIELDS - OPTIONAL <= set(spec):
        raise ValueError(f'Joint behaviour needs the fields {sorted(FIELDS)}: {spec}')
    if spec['kind'] != 'magnetic_door' or not isinstance(spec['joint'], str) or not spec['joint']:
        raise ValueError(f'Unsupported joint behaviour: {spec}')
    stiffness = spec['stiffness_nm_per_rad']
    values = ([spec[name] for name in NUMBERS] + [hold_open_fraction(spec)]
              + (list(stiffness) if isinstance(stiffness, list) else []))
    if (not isinstance(stiffness, list) or len(stiffness) != 2
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in values)):
        raise ValueError(f'Joint behaviour requires finite numbers: {spec}')
    if not (0 < stiffness[0] <= stiffness[1] and 0 < spec['engage_fraction'] < 1
            and 0 <= hold_open_fraction(spec) <= 1 - spec['engage_fraction']
            and spec['decay_per_rad'] >= 0 and spec['damping_nm_s_per_rad'] >= 0
            and spec['open_rad'] != spec['closed_rad']):
        raise ValueError(f'Joint behaviour parameters out of range: {spec}')


def hold_open_fraction(spec):
    value = spec.get('hold_open_fraction', 1 - spec['engage_fraction']) if isinstance(spec, dict) else None
    return value if type(value) in (int, float) else float('nan')


def asset_joint_behaviors(source_file):
    """Validated ``joint_behaviors`` of the asset.json beside a fixture source file (empty if none)."""
    metadata = Path(source_file).parent / 'asset.json'
    if not metadata.is_file():
        return []
    specs = json.loads(metadata.read_text()).get('joint_behaviors', [])
    for spec in specs:
        validate_joint_behavior(spec)
    return specs


def magnetic_door_torque(q, qd, spec):
    """Hinge torque (N m, along the joint axis) of the magnetic-door law; reference for the kernel."""
    opening, travel = abs(q - spec['closed_rad']), abs(spec['open_rad'] - spec['closed_rad'])
    k_min, k_max = spec['stiffness_nm_per_rad']
    if opening < spec['engage_fraction']*travel:
        torque = min(max(k_max*math.exp(-spec['decay_per_rad']*opening), k_min), k_max)*(spec['closed_rad'] - q)
    elif opening > (1 - hold_open_fraction(spec))*travel:
        torque = k_min*(spec['open_rad'] - q)
    else:
        torque = 0.
    return torque - spec['damping_nm_s_per_rad']*qd


@wp.kernel
def _magnetic_door(joint_q: wp.array(dtype=wp.float32), joint_qd: wp.array(dtype=wp.float32),
                   q_index: wp.array(dtype=wp.int32), qd_index: wp.array(dtype=wp.int32),
                   child: wp.array(dtype=wp.int32), parent: wp.array(dtype=wp.int32),
                   axis: wp.array(dtype=wp.vec3), params: wp.array2d(dtype=wp.float32),
                   body_f: wp.array(dtype=wp.spatial_vector)):
    i = wp.tid()
    q = joint_q[q_index[i]]
    qd = joint_qd[qd_index[i]]
    closed = params[i, 0]
    k_min = params[i, 3]
    opening = wp.abs(q - closed)
    torque = float(0.)
    if opening > params[i, 7]:
        torque = k_min*(params[i, 1] - q)
    if opening < params[i, 2]:
        torque = wp.clamp(params[i, 4]*wp.exp(-params[i, 5]*opening), k_min, params[i, 4])*(closed - q)
    couple = (torque - params[i, 6]*qd)*axis[i]
    # Newton body wrenches are (force, torque) in world coordinates.
    wp.atomic_add(body_f, child[i], wp.spatial_vector(wp.vec3(0.), couple))
    if parent[i] >= 0:
        wp.atomic_add(body_f, parent[i], wp.spatial_vector(wp.vec3(0.), -couple))


@wp.kernel
def _soft_close(joint_qd: wp.array(dtype=wp.float32), qd_index: wp.array(dtype=wp.int32),
                child: wp.array(dtype=wp.int32), parent: wp.array(dtype=wp.int32),
                axis_parent: wp.array(dtype=wp.vec3), params: wp.array2d(dtype=wp.float32),
                body_q: wp.array(dtype=wp.transform), body_f: wp.array(dtype=wp.spatial_vector)):
    i = wp.tid()
    qd = joint_qd[qd_index[i]]
    torque = float(0.)
    if qd*params[i, 0] > 0.:  # towards the closed stop
        torque = -params[i, 1]*qd
    axis = axis_parent[i]
    if parent[i] >= 0:
        axis = wp.quat_rotate(wp.transform_get_rotation(body_q[parent[i]]), axis)
    couple = torque*axis
    wp.atomic_add(body_f, child[i], wp.spatial_vector(wp.vec3(0.), couple))
    if parent[i] >= 0:
        wp.atomic_add(body_f, parent[i], wp.spatial_vector(wp.vec3(0.), -couple))


def cam_latch_torque(q, qd, spec, crest=False, latched=False):
    """Hinge torque (N m, along the joint axis) of the cam latch and its next (crest, latched) state; reference for
    the kernel. ``crest``: the hooks passed the cam's crest while closing; ``latched``: seated after that."""
    sign = 1. if spec['open_rad'] > spec['closed_rad'] else -1.
    opening, speed = sign*(q - spec['closed_rad']), sign*qd  # >= 0 when open, < 0 while closing
    r, gap, depth = spec['latch_radius_m'], spec['contact_gap_m'], spec['cam_max_deflection_m']
    s = gap - 2*r*math.sin(max(opening, 0.)/2)  # hook insertion
    if latched:
        torque = min(max(-spec['hold_stiffness_nm_per_rad']*opening - spec['hold_damping_nm_s_per_rad']*speed,
                         -spec['hold_torque_limit_nm']), spec['hold_torque_limit_nm'])
        return sign*torque, crest, True
    torque = 0.
    if 0 < s < gap:
        u = depth*math.sin(math.pi*s/gap)**2
        du = depth*math.pi/gap*math.sin(2*math.pi*s/gap)
        spring = spec['hooks']*(spec['spring_preload_n'] + spec['spring_stiffness_n_per_m']*u)
        ds = -r*math.cos(opening/2)*speed
        torque = (spring*du + spec['cam_damping_ns_per_m']*ds*du*du)*r*math.cos(opening/2)
        if speed > 0:  # pushed back by the springs: the hook's rebound is lossy
            torque -= spec['rebound_damping_nm_s_per_rad']*speed
        crest = crest or (s > gap/2 and speed < 0)
    if s <= 0:
        crest = False
    return sign*torque, crest, crest and opening <= LATCH_SEATED_RAD


@wp.kernel
def _cam_latch(joint_q: wp.array(dtype=wp.float32), joint_qd: wp.array(dtype=wp.float32),
               q_index: wp.array(dtype=wp.int32), qd_index: wp.array(dtype=wp.int32),
               child: wp.array(dtype=wp.int32), parent: wp.array(dtype=wp.int32),
               axis: wp.array(dtype=wp.vec3), params: wp.array2d(dtype=wp.float32),
               latch: wp.array2d(dtype=wp.int32), body_f: wp.array(dtype=wp.spatial_vector)):
    i = wp.tid()
    sign = params[i, 1]
    opening = sign*(joint_q[q_index[i]] - params[i, 0])
    speed = sign*joint_qd[qd_index[i]]
    r = params[i, 2]
    gap = params[i, 3]
    s = gap - 2.0*r*wp.sin(wp.max(opening, 0.0)*0.5)
    torque = float(0.0)
    if latch[i, 1] == 1:
        torque = wp.clamp(-params[i, 8]*opening - params[i, 9]*speed, -params[i, 10], params[i, 10])
    else:
        if s > 0.0 and s < gap:
            phase = wp.pi*s/gap
            u = params[i, 4]*wp.sin(phase)*wp.sin(phase)
            du = params[i, 4]*wp.pi/gap*wp.sin(2.0*phase)
            spring = params[i, 5] + params[i, 6]*u
            ds = -r*wp.cos(opening*0.5)*speed
            torque = (spring*du + params[i, 7]*ds*du*du)*r*wp.cos(opening*0.5)
            if speed > 0.0:
                torque = torque - params[i, 12]*speed
            if s > 0.5*gap and speed < 0.0:
                latch[i, 0] = 1
        if s <= 0.0:
            latch[i, 0] = 0
        if latch[i, 0] == 1 and opening <= params[i, 11]:
            latch[i, 1] = 1
    couple = sign*torque*axis[i]
    wp.atomic_add(body_f, child[i], wp.spatial_vector(wp.vec3(0.), couple))
    if parent[i] >= 0:
        wp.atomic_add(body_f, parent[i], wp.spatial_vector(wp.vec3(0.), -couple))


@wp.kernel
def _lever_latch(joint_q: wp.array(dtype=wp.float32), joint_qd: wp.array(dtype=wp.float32),
                 q_index: wp.array(dtype=wp.int32), qd_index: wp.array(dtype=wp.int32),
                 child: wp.array(dtype=wp.int32), parent: wp.array(dtype=wp.int32),
                 handle_index: wp.array(dtype=wp.int32), axis: wp.array(dtype=wp.vec3),
                 params: wp.array2d(dtype=wp.float32), latch: wp.array(dtype=wp.int32),
                 handle_qd_index: wp.array(dtype=wp.int32), handle_child: wp.array(dtype=wp.int32),
                 handle_axis_parent: wp.array(dtype=wp.vec3), body_q: wp.array(dtype=wp.transform),
                 body_f: wp.array(dtype=wp.spatial_vector)):
    i = wp.tid()
    # The lock's return spring on the lever (the lever's parent is the door leaf: the hinge's child).
    hq = joint_q[handle_index[i]]
    spring = params[i, 7]*(params[i, 8] - hq) - params[i, 9]*joint_qd[handle_qd_index[i]]
    lever_axis = wp.quat_rotate(wp.transform_get_rotation(body_q[child[i]]), handle_axis_parent[i])
    wp.atomic_add(body_f, handle_child[i], wp.spatial_vector(wp.vec3(0.), spring*lever_axis))
    wp.atomic_add(body_f, child[i], wp.spatial_vector(wp.vec3(0.), -spring*lever_axis))
    sign = params[i, 1]
    opening = sign*(joint_q[q_index[i]] - params[i, 0])
    speed = sign*joint_qd[qd_index[i]]
    turned = wp.abs(joint_q[handle_index[i]]) >= params[i, 2]
    if latch[i] == 1 and turned:
        latch[i] = 0
    elif latch[i] == 0 and (not turned) and opening <= params[i, 3]:
        latch[i] = 1
    if latch[i] == 1:
        torque = wp.clamp(-params[i, 4]*opening - params[i, 5]*speed, -params[i, 6], params[i, 6])
        couple = sign*torque*axis[i]
        wp.atomic_add(body_f, child[i], wp.spatial_vector(wp.vec3(0.), couple))
        if parent[i] >= 0:
            wp.atomic_add(body_f, parent[i], wp.spatial_vector(wp.vec3(0.), -couple))


@wp.func
def _couple(child: int, parent: int, axis_parent: wp.vec3, torque: float, body_q: wp.array(dtype=wp.transform),
            body_f: wp.array(dtype=wp.spatial_vector)):
    axis = axis_parent
    if parent >= 0:
        axis = wp.quat_rotate(wp.transform_get_rotation(body_q[parent]), axis)
    couple = torque*axis
    wp.atomic_add(body_f, child, wp.spatial_vector(wp.vec3(0.), couple))
    if parent >= 0:
        wp.atomic_add(body_f, parent, wp.spatial_vector(wp.vec3(0.), -couple))


@wp.kernel
def _rotary_detent(joint_q: wp.array(dtype=wp.float32), q_index: wp.array(dtype=wp.int32),
                   child: wp.array(dtype=wp.int32), parent: wp.array(dtype=wp.int32),
                   axis_parent: wp.array(dtype=wp.vec3), params: wp.array2d(dtype=wp.float32),
                   body_q: wp.array(dtype=wp.transform), body_f: wp.array(dtype=wp.spatial_vector)):
    i = wp.tid()
    s = joint_q[q_index[i]] - params[i, 0]
    pitch = params[i, 1]
    torque = float(0.)
    if s >= -0.5*pitch and s <= (params[i, 2] - 0.5)*pitch:
        u = s/pitch - wp.floor(s/pitch + 0.5)
        torque = -params[i, 3]*wp.sin(wp.pi*u)
    _couple(child[i], parent[i], axis_parent[i], torque, body_q, body_f)


@wp.kernel
def _spring_timer(joint_q: wp.array(dtype=wp.float32), joint_qd: wp.array(dtype=wp.float32),
                  q_index: wp.array(dtype=wp.int32), qd_index: wp.array(dtype=wp.int32),
                  child: wp.array(dtype=wp.int32), parent: wp.array(dtype=wp.int32),
                  axis_parent: wp.array(dtype=wp.vec3), params: wp.array2d(dtype=wp.float32),
                  scale: wp.array3d(dtype=wp.float32), anchor: wp.array(dtype=wp.float32), dt: float,
                  body_q: wp.array(dtype=wp.transform), body_f: wp.array(dtype=wp.spatial_vector)):
    # params: zero, sign, spring torque, escapement stiffness, slip torque, mark count;
    # scale[i, k] = (rad from zero, minutes) of the dial's printed marks. Mirrors spring_timer_step.
    i = wp.tid()
    sign = params[i, 1]
    s = sign*(joint_q[q_index[i]] - params[i, 0])
    spring = params[i, 2]
    k_esc = params[i, 3]
    slip = params[i, 4]
    a = anchor[i]
    marks = int(params[i, 5])
    rate = float(0.)
    for k in range(1, marks):
        if rate == 0.0 and (a <= scale[i, k, 0] or k == marks - 1):
            rate = (scale[i, k, 0] - scale[i, k - 1, 0])/(scale[i, k, 1] - scale[i, k - 1, 1])/60.0
    a = wp.max(a - rate*dt, 0.0)
    a = wp.max(a, s)
    a = wp.min(a, s + slip/k_esc)
    hold = wp.clamp(k_esc*(a - s), 0.0, slip)
    anchor[i] = a
    torque = hold
    if s > 0.0:
        torque = torque - spring
    _couple(child[i], parent[i], axis_parent[i], sign*torque, body_q, body_f)


class JointBehaviors:
    """Model-resolved joint behaviours; ``apply(state)`` adds their hinge couples to ``state.body_f``.

    The magnetic door's and the cam latch's hinge axes are fixed in world coordinates at build time: those
    behaviours are limited to joints whose parent body is anchored (household fixtures are welded to the world).
    The soft close turns its axis with the parent body.
    """

    def __init__(self, model, specs, solver=None, dt=None):
        import numpy as np
        from scipy.spatial.transform import Rotation
        labels = list(model.joint_label)
        q_start, qd_start = model.joint_q_start.numpy(), model.joint_qd_start.numpy()
        joint_parent, joint_child = model.joint_parent.numpy(), model.joint_child.numpy()
        joint_x_p, joint_axis, body_q = model.joint_X_p.numpy(), model.joint_axis.numpy(), model.body_q.numpy()
        device = model.device

        def resolve(spec):
            """(q index, qd index, child body, parent body), world hinge axis."""
            if labels.count(spec['joint_path']) != 1:
                raise ValueError(f'Joint behaviour joint not found once in the model: {spec["joint_path"]}')
            joint = labels.index(spec['joint_path'])
            parent = int(joint_parent[joint])
            rotation = Rotation.from_quat(joint_x_p[joint][3:7])
            if parent >= 0:
                rotation = Rotation.from_quat(body_q[parent][3:7])*rotation
            return (q_start[joint], qd_start[joint], int(joint_child[joint]), parent), rotation.apply(joint_axis[qd_start[joint]])

        def arrays(specs, params):
            resolved = [resolve(spec) for spec in specs]
            rows = np.asarray([r[0] for r in resolved], dtype=np.int32).reshape(-1, 4)
            return ([wp.array(rows[:, k], dtype=wp.int32, device=device) for k in range(4)],
                    wp.array(np.asarray([r[1] for r in resolved], dtype=np.float32).reshape(-1, 3), dtype=wp.vec3, device=device),
                    wp.array(np.asarray(params, dtype=np.float32).reshape(len(specs), -1) if specs else np.zeros((0, 1), np.float32),
                             dtype=wp.float32, device=device))

        magnetic = [spec for spec in specs if spec['kind'] == 'magnetic_door']
        latches = [spec for spec in specs if spec['kind'] == 'cam_latch']
        soft = [spec for spec in specs if spec['kind'] == 'soft_close']
        levers = [spec for spec in specs if spec['kind'] == 'lever_latch']
        self.joints = [spec['joint_path'] for spec in magnetic + latches + soft + levers]
        switches = [spec for spec in specs if spec['kind'] == 'bistable_switch']
        self.bistable_switches = None
        if switches:
            from .bistable_switch import BistableSwitches
            self.bistable_switches = BistableSwitches(model, switches)
            self.joints.extend(spec['joint_path'] for spec in switches)
        self.soft_count = len(soft)
        soft_rows, soft_axes = [], []
        for spec in soft:  # the hinge axis in the parent body's frame (the parent may float)
            (_, qd_i, child_i, parent_i), _ = resolve(spec)
            joint = labels.index(spec['joint_path'])
            soft_rows.append((qd_i, child_i, parent_i))
            soft_axes.append(Rotation.from_quat(joint_x_p[joint][3:7]).apply(joint_axis[qd_start[joint]]))
        soft_rows = np.asarray(soft_rows, dtype=np.int32).reshape(-1, 3)
        self.soft_indices = [wp.array(soft_rows[:, k], dtype=wp.int32, device=device) for k in range(3)]
        self.soft_axis = wp.array(np.asarray(soft_axes, dtype=np.float32).reshape(-1, 3), dtype=wp.vec3, device=device)
        self.soft_params = wp.array(np.asarray([(1. if spec['closed_rad'] > spec['open_rad'] else -1.,
                                                 spec['close_damping_nm_s_per_rad']) for spec in soft],
                                               dtype=np.float32).reshape(-1, 2), dtype=wp.float32, device=device)
        self.count, self.latch_count = len(magnetic), len(latches)
        self.indices, self.axis, self.params = arrays(magnetic, [
            (spec['closed_rad'], spec['open_rad'], spec['engage_fraction']*abs(spec['open_rad'] - spec['closed_rad']),
             *spec['stiffness_nm_per_rad'], spec['decay_per_rad'], spec['damping_nm_s_per_rad'],
             (1 - hold_open_fraction(spec))*abs(spec['open_rad'] - spec['closed_rad'])) for spec in magnetic])
        self.latch_indices, self.latch_axis, self.latch_params = arrays(latches, [
            (spec['closed_rad'], 1. if spec['open_rad'] > spec['closed_rad'] else -1., spec['latch_radius_m'],
             spec['contact_gap_m'], spec['cam_max_deflection_m'], spec['hooks']*spec['spring_preload_n'],
             spec['hooks']*spec['spring_stiffness_n_per_m'], spec['cam_damping_ns_per_m'], spec['hold_stiffness_nm_per_rad'],
             spec['hold_damping_nm_s_per_rad'], spec['hold_torque_limit_nm'], LATCH_SEATED_RAD,
             spec['rebound_damping_nm_s_per_rad']) for spec in latches])
        self.latch_state = wp.zeros((len(latches), 2), dtype=wp.int32, device=device)  # crest passed, latched
        # Lever latches: hinge rows as above plus the lever joint's q index; latched once closed with the lever
        # released (the first substep latches a door that starts closed).
        self.lever_count = len(levers)
        self.lever_indices, self.lever_axis, self.lever_params = arrays(levers, [
            (spec['closed_rad'], 1. if spec['open_rad'] > spec['closed_rad'] else -1., spec['unlatch_rad'],
             spec['relatch_rad'], spec['hold_stiffness_nm_per_rad'], spec['hold_damping_nm_s_per_rad'],
             spec['hold_torque_limit_nm'], spec['lever_spring_nm_per_rad'], spec['lever_preload_rad'],
             spec['lever_damping_nm_s_per_rad']) for spec in levers])
        handle_rows, handle_qd, handle_child, handle_axes = [], [], [], []
        for spec in levers:
            if labels.count(spec['handle_joint_path']) != 1:
                raise ValueError(f'Lever latch handle joint not found once in the model: {spec["handle_joint_path"]}')
            j = labels.index(spec['handle_joint_path'])
            if int(joint_parent[j]) != int(joint_child[labels.index(spec['joint_path'])]):
                raise ValueError(f'Lever latch: the lever must be mounted on the door body: {spec["handle_joint_path"]}')
            handle_rows.append(q_start[j]); handle_qd.append(qd_start[j]); handle_child.append(int(joint_child[j]))
            handle_axes.append(Rotation.from_quat(joint_x_p[j][3:7]).apply(joint_axis[qd_start[j]]))
        self.lever_handle = wp.array(np.asarray(handle_rows, dtype=np.int32), dtype=wp.int32, device=device)
        self.lever_handle_qd = wp.array(np.asarray(handle_qd, dtype=np.int32), dtype=wp.int32, device=device)
        self.lever_handle_child = wp.array(np.asarray(handle_child, dtype=np.int32), dtype=wp.int32, device=device)
        self.lever_handle_axis = wp.array(np.asarray(handle_axes, dtype=np.float32).reshape(-1, 3), dtype=wp.vec3, device=device)
        self.lever_state = wp.zeros(len(levers), dtype=wp.int32, device=device)
        self.lever_joints = [spec['joint_path'] for spec in levers]
        # Rotary detents and spring timers (knobs): axes in the parent body's frame, as the soft close.
        def knob_rows(knobs):
            """[q index, qd index, child, parent] arrays and the joint axes in the parent body's frame."""
            rows, axes = [], []
            for spec in knobs:
                (q_i, qd_i, child_i, parent_i), _ = resolve(spec)
                joint = labels.index(spec['joint_path'])
                rows.append((q_i, qd_i, child_i, parent_i))
                axes.append(Rotation.from_quat(joint_x_p[joint][3:7]).apply(joint_axis[qd_start[joint]]))
            rows = np.asarray(rows, dtype=np.int32).reshape(-1, 4)
            return ([wp.array(rows[:, k], dtype=wp.int32, device=device) for k in range(4)],
                    wp.array(np.asarray(axes, dtype=np.float32).reshape(-1, 3), dtype=wp.vec3, device=device))

        detents = [spec for spec in specs if spec['kind'] == 'rotary_detent']
        self.detent_count, self.detent_specs = len(detents), detents
        self.detent_indices, self.detent_axis = knob_rows(detents)
        self.detent_indices = [self.detent_indices[k] for k in (0, 2, 3)]  # q index, child, parent
        self.detent_params = wp.array(np.asarray([(spec['first_rad'], spec['pitch_rad'], spec['positions'],
                                                   spec['detent_torque_nm']) for spec in detents],
                                                 dtype=np.float32).reshape(-1, 4), dtype=wp.float32, device=device)
        timers = [spec for spec in specs if spec['kind'] == 'spring_timer']
        if timers and not (dt and dt > 0):
            raise ValueError('Spring timers need the physics substep: JointBehaviors(..., dt=...)')
        self.dt, self.timer_count, self.timer_specs = dt, len(timers), timers
        self.timer_indices, self.timer_axis = knob_rows(timers)
        self.timer_params = wp.array(np.asarray([(spec['zero_rad'], 1. if spec['end_rad'] > spec['zero_rad'] else -1.,
                                                  spec['spring_torque_nm'], spec['escapement_stiffness_nm_per_rad'],
                                                  spec['slip_torque_nm'], len(spec['scale_rad']))
                                                 for spec in timers],
                                                dtype=np.float32).reshape(-1, 6), dtype=wp.float32, device=device)
        scale = np.zeros((len(timers), TIMER_SCALE_MAX, 2), np.float32)
        for i, spec in enumerate(timers):
            scale[i, :len(spec['scale_rad'])] = np.c_[spec['scale_rad'], spec['scale_min']]
        self.timer_scale = wp.array(scale, dtype=wp.float32, device=device)
        self.timer_anchor = wp.zeros(len(timers), dtype=wp.float32, device=device)
        self.joints += [spec['joint_path'] for spec in detents + timers]
        handles = [spec for spec in specs if spec['kind'] == 'handle_latch']
        self.handle_latches = None
        if handles:
            if solver is None:
                raise ValueError('Handle latches require the native MuJoCo Warp solver')
            from .handle_latch import HandleLatches
            self.handle_latches = HandleLatches(model, solver, handles)

    def latched(self):
        """Per cam latch (in spec order): latched since the start or the last reset."""
        return [bool(v) for v in self.latch_state.numpy()[:, 1]]

    def lever_latched(self):
        """Per lever latch (in spec order): the bolt is engaged."""
        return [bool(v) for v in self.lever_state.numpy()]

    def timer_anchors(self):
        """Per spring timer (in spec order): the escapement anchor, rad wound from zero."""
        return [float(v) for v in self.timer_anchor.numpy()]

    def set_timer_anchors(self, wound_rad):
        """Start the timers' escapements at these angles (rad wound; for a knob that starts wound at q, about
        q + spring_torque_nm/escapement_stiffness_nm_per_rad, where it holds the knob still). Otherwise the anchor
        starts at zero and a knob that starts wound runs back to it at once."""
        self.timer_anchor.assign(wp.array(list(wound_rad), dtype=wp.float32, device=self.timer_anchor.device))

    def reset(self):
        self.latch_state.zero_()
        self.lever_state.zero_()
        self.timer_anchor.zero_()
        if self.handle_latches is not None:
            self.handle_latches.reset()

    def apply(self, state):
        if self.bistable_switches is not None:
            self.bistable_switches.apply(state)
        if self.handle_latches is not None:
            self.handle_latches.apply(state)
        if self.count:
            wp.launch(_magnetic_door, dim=self.count, device=self.params.device,
                      inputs=[state.joint_q, state.joint_qd, *self.indices, self.axis, self.params],
                      outputs=[state.body_f])
        if self.latch_count:
            wp.launch(_cam_latch, dim=self.latch_count, device=self.latch_params.device,
                      inputs=[state.joint_q, state.joint_qd, *self.latch_indices, self.latch_axis, self.latch_params,
                              self.latch_state], outputs=[state.body_f])
        if self.lever_count:
            wp.launch(_lever_latch, dim=self.lever_count, device=self.lever_params.device,
                      inputs=[state.joint_q, state.joint_qd, *self.lever_indices, self.lever_handle, self.lever_axis,
                              self.lever_params, self.lever_state, self.lever_handle_qd, self.lever_handle_child,
                              self.lever_handle_axis, state.body_q], outputs=[state.body_f])
        if self.detent_count:
            wp.launch(_rotary_detent, dim=self.detent_count, device=self.detent_params.device,
                      inputs=[state.joint_q, *self.detent_indices, self.detent_axis, self.detent_params, state.body_q],
                      outputs=[state.body_f])
        if self.timer_count:
            wp.launch(_spring_timer, dim=self.timer_count, device=self.timer_params.device,
                      inputs=[state.joint_q, state.joint_qd, *self.timer_indices, self.timer_axis, self.timer_params,
                              self.timer_scale,
                              self.timer_anchor, float(self.dt), state.body_q], outputs=[state.body_f])
        if self.soft_count:
            wp.launch(_soft_close, dim=self.soft_count, device=self.soft_params.device,
                      inputs=[state.joint_qd, *self.soft_indices, self.soft_axis, self.soft_params, state.body_q],
                      outputs=[state.body_f])
