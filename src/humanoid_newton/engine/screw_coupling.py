"""Task-owned virtual screw thread between a free rigid part and a fixed receptacle.

Newton's SolverMuJoCo cannot resolve fine SDF threads, so a thread is represented by an
explicit wrench on the free part, computed every physics step from measured poses:

* Engagement: the part's thread point enters the receptacle mouth within a capture radius
  and tilt. Before that the part is an ordinary free rigid body.
* While engaged, springs pull the thread point onto the bore axis and align the part axis;
  the axial height follows a helix ``z(u) = mouth - lead * u`` of the screw-in rotation ``u``
  (turns, positive in ``direction`` about the receptacle +Z). The thread is self-locking: axial
  load produces no spin torque, and viscous plus smoothed Coulomb spin friction hold the part
  when it is released, so a hand can re-grasp it between strokes.
* After ``turns_to_seat`` turns the part is seated: a torsional stop resists further
  screwing and ``lit`` becomes true (with a small hysteresis).
* Pulling the part far off the axis, tilting it strongly or backing it out past the mouth
  disengages the coupling.
* ``free_unthreaded`` (screw caps): a part screwed out past the thread start (``turns <= 0``) only
  rests on the mouth (unilateral axial support, no back-out release) and is free to be lifted off; lifting it
  ``3 * capture_above_m`` above the mouth disengages it with ``removed`` set. ``release_fade`` scales the lateral and
  tilt springs and dampers linearly to zero over that lift, as the cap's skirt leaves the finish: a guidance force that
  vanished in one step at the release threw the cap out of a gripping hand.
* ``capture_below_m`` (screw-on): engagement only within that distance below the mouth, so the part
  must be set onto the thread start from above, centred and aligned within the capture radius and tilt.
* The receptacle may be a free body (a hand-held bottle): pass its velocity and centre of mass and the springs and
  dampers act on the relative motion; ``reaction`` then holds the equal and opposite wrench at the receptacle's
  centre of mass for the caller to apply. A fixed receptacle (the lamp socket) passes neither and is unchanged.

The wrench uses Newton conventions: world frame, linear force at the body centre of mass,
quaternions ``[x, y, z, w]``, ``body_qd`` linear velocity at the centre of mass. Gains are
bounded for explicit integration at 2 ms steps of a 50 g part (see the module tests).
This is a mechanism model for task logic and evidence, not a contact-mechanics thread.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math

import numpy as np
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class ScrewThreadParams:
    turns_to_seat: float = 3.
    direction: float = -1.            # screw-in sign about the receptacle +Z (-1: clockwise from above)
    mouth_height_m: float = .0385     # part origin height above the receptacle origin where the thread starts
    seat_height_m: float = .024       # part origin height when seated
    thread_point_m: tuple = (0., 0., .01)  # part-local point held on the bore axis
    capture_radius_m: float = .012
    capture_tilt_deg: float = 20.
    capture_above_m: float = .006
    release_radius_m: float = .025
    release_tilt_deg: float = 35.
    release_backout_turns: float = .3
    lateral_stiffness_n_m: float = 400.
    lateral_damping_n_s_m: float = 4.
    axial_stiffness_n_m: float = 600.
    axial_damping_n_s_m: float = 4.
    tilt_stiffness_nm_rad: float = .3
    tilt_damping_nm_s_rad: float = .003
    spin_damping_nm_s_rad: float = .002
    spin_friction_nm: float = .01
    spin_friction_speed_rad_s: float = 3.
    seat_stop_stiffness_nm_rad: float = .5
    lit_hysteresis_turns: float = .08
    free_unthreaded: bool = False     # screwed out past the thread start the part rests on the mouth, liftable
    release_fade: bool = False        # with free_unthreaded: lateral/tilt guidance fades out over the lift-off height
    # Lowest part origin height (below the mouth) at which the coupling may engage; None keeps the default band down to
    # 5 mm below the seat (a cap that starts seated engages at the seat). A screw-on task sets it near zero: the part
    # engages only when it arrives at the thread start from above, so a part set down off the axis or tilted (which
    # lands lower on the receptacle's collider) cannot engage already screwed in (no cross-threading shortcut).
    capture_below_m: float | None = None

    @property
    def lead_m(self) -> float:
        return (self.mouth_height_m - self.seat_height_m) / self.turns_to_seat


def _wrap(angle: float) -> float:
    return float((angle + math.pi) % (2. * math.pi) - math.pi)


def twist_angle(relative_xyzw) -> float:
    """Rotation of a relative quaternion about its +Z (swing-twist decomposition)."""
    x, y, z, w = map(float, relative_xyzw)
    return 2. * math.atan2(z, w)


@dataclass
class ScrewThreadState:
    engaged: bool = False
    lit: bool = False
    turns: float = 0.
    depth_m: float = 0.
    lateral_error_m: float = float('nan')
    tilt_rad: float = float('nan')
    height_m: float = float('nan')
    max_turns: float = 0.
    min_turns: float = float('nan')
    removed: bool = False
    engage_count: int = 0
    events: list = field(default_factory=list)


class ScrewThread:
    """Stateful coupling for one part/receptacle pair. Call :meth:`wrench` once per physics step."""

    def __init__(self, params: ScrewThreadParams | None = None, name: str = 'thread'):
        self.params = params or ScrewThreadParams()
        self.name = name
        self.state = ScrewThreadState()
        self._last_twist = None
        self._theta = 0.
        # Wrench on the receptacle (world, at its centre of mass) of the last :meth:`wrench` call; zero unless the
        # caller passed the receptacle's centre of mass.
        self.reaction = np.zeros(6)

    def _geometry(self, part_pose, receptacle_pose):
        receptacle_r = Rotation.from_quat(receptacle_pose[3:7])
        part_r = Rotation.from_quat(part_pose[3:7])
        local_part = receptacle_r.inv() * part_r
        origin = receptacle_r.inv().apply(np.asarray(part_pose[:3]) - receptacle_pose[:3])
        point = origin + local_part.apply(self.params.thread_point_m)
        axis = local_part.apply([0., 0., 1.])
        tilt = float(math.acos(float(np.clip(axis[2], -1., 1.))))
        return receptacle_r, part_r, local_part, origin, point, axis, tilt

    def wrench(self, time_s: float, part_pose, part_velocity, part_com_local, receptacle_pose,
               receptacle_velocity=None, receptacle_com_local=None) -> np.ndarray:
        """World wrench ``[fx, fy, fz, tx, ty, tz]`` at the part's centre of mass.

        ``receptacle_velocity`` (``body_qd`` of a free receptacle: linear velocity at its centre of mass, angular
        velocity) makes the dampers act on the relative motion; with ``receptacle_com_local`` the opposite wrench is
        stored in :attr:`reaction` (world, at the receptacle's centre of mass)."""
        p = self.params
        self.reaction = np.zeros(6)
        part_pose = np.asarray(part_pose, float)
        receptacle_pose = np.asarray(receptacle_pose, float)
        receptacle_r, part_r, local_part, origin, point, axis, tilt = self._geometry(part_pose, receptacle_pose)
        lateral = float(np.linalg.norm(point[:2]))
        twist = twist_angle(local_part.as_quat())
        s = self.state
        s.lateral_error_m, s.tilt_rad, s.height_m = lateral, tilt, float(origin[2])
        if not s.engaged:
            lowest = (p.seat_height_m - .005 if p.capture_below_m is None
                      else max(p.seat_height_m - .005, p.mouth_height_m - p.capture_below_m))
            if (lateral <= p.capture_radius_m and tilt <= math.radians(p.capture_tilt_deg)
                    and lowest <= origin[2] <= p.mouth_height_m + p.capture_above_m):
                s.engaged = True
                s.engage_count += 1
                start = max(0., (p.mouth_height_m - origin[2]) / p.lead_m)
                self._theta = start * 2. * math.pi / p.direction
                self._last_twist = twist
                s.events.append(dict(event='engaged', time_s=float(time_s), turns=start,
                                     lateral_error_m=lateral, tilt_rad=tilt))
            else:
                s.turns, s.depth_m = 0., 0.
                return np.zeros(6)
            s.removed = False
        self._theta += _wrap(twist - self._last_twist)
        self._last_twist = twist
        u = p.direction * self._theta / (2. * math.pi)
        s.turns = float(u)
        s.max_turns = max(s.max_turns, s.turns)
        s.min_turns = s.turns if not math.isfinite(s.min_turns) else min(s.min_turns, s.turns)
        backed_out = u < -p.release_backout_turns and not p.free_unthreaded
        lifted = origin[2] > p.mouth_height_m + 3. * p.capture_above_m
        if (lateral > p.release_radius_m or tilt > math.radians(p.release_tilt_deg) or backed_out or lifted):
            s.engaged, s.lit = False, False
            # A free-unthreaded part lifted off the mouth after it was screwed out is removed (a cap taken off).
            s.removed = bool(p.free_unthreaded and lifted and u <= .02)
            s.events.append(dict(event='removed' if s.removed else 'disengaged', time_s=float(time_s), turns=s.turns,
                                 lateral_error_m=lateral, tilt_rad=tilt, height_m=float(origin[2])))
            s.turns, s.depth_m = 0., 0.
            return np.zeros(6)
        progress = float(np.clip(u, 0., p.turns_to_seat))
        target_z = p.mouth_height_m - p.lead_m * progress
        s.depth_m = float(p.mouth_height_m - origin[2])
        com_world = part_pose[:3] + part_r.apply(part_com_local)
        velocity = np.asarray(part_velocity, float)
        omega_world = velocity[3:]
        point_world = part_pose[:3] + part_r.apply(p.thread_point_m)
        point_velocity = velocity[:3] + np.cross(omega_world, point_world - com_world)
        origin_velocity = velocity[:3] + np.cross(omega_world, part_pose[:3] - com_world)
        receptacle_com_world = None
        if receptacle_velocity is not None:
            # Relative motion: subtract the receptacle's rigid velocity at the same points.
            rv = np.asarray(receptacle_velocity, float)
            r_com = receptacle_pose[:3] + receptacle_r.apply(
                np.zeros(3) if receptacle_com_local is None else np.asarray(receptacle_com_local, float))
            point_velocity = point_velocity - (rv[:3] + np.cross(rv[3:], point_world - r_com))
            origin_velocity = origin_velocity - (rv[:3] + np.cross(rv[3:], part_pose[:3] - r_com))
            omega_world = omega_world - rv[3:]
            receptacle_com_world = r_com if receptacle_com_local is not None else None
        v_local = receptacle_r.inv().apply(point_velocity)
        omega_local = receptacle_r.inv().apply(omega_world)
        origin_velocity_z = receptacle_r.inv().apply(origin_velocity)[2]
        axial_error = origin[2] - target_z
        axial = -p.axial_stiffness_n_m * axial_error - p.axial_damping_n_s_m * origin_velocity_z
        if p.free_unthreaded and u <= 0.:
            # Screwed out: the part only rests on the thread start (unilateral support), it lifts off freely.
            axial = max(0., axial) if axial_error < 0. else 0.
        guide = 1.
        if p.free_unthreaded and p.release_fade and u <= 0.:
            guide = float(np.clip(1. - (origin[2] - p.mouth_height_m) / (3. * p.capture_above_m), 0., 1.))
        force_local = np.array([
            guide * (-p.lateral_stiffness_n_m * point[0] - p.lateral_damping_n_s_m * v_local[0]),
            guide * (-p.lateral_stiffness_n_m * point[1] - p.lateral_damping_n_s_m * v_local[1]),
            axial])
        # Torque in the screw coordinate u (rad of screw-in rotation), then about receptacle +Z. The thread is
        # self-locking: axial load (gravity, pressing) produces no spin torque; only the seat stop acts here.
        torque_u = 0.
        if u > p.turns_to_seat:
            torque_u -= p.seat_stop_stiffness_nm_rad * (u - p.turns_to_seat) * 2. * math.pi
        spin = float(omega_local[2])
        torque_local = np.zeros(3)
        torque_local[2] = (p.direction * torque_u - p.spin_damping_nm_s_rad * spin
                           - p.spin_friction_nm * math.tanh(spin / p.spin_friction_speed_rad_s))
        torque_local[:2] += guide * (p.tilt_stiffness_nm_rad * np.cross(axis, [0., 0., 1.])[:2]
                                     - p.tilt_damping_nm_s_rad * omega_local[:2])
        force = receptacle_r.apply(force_local)
        couple = receptacle_r.apply(torque_local)
        torque = couple + np.cross(point_world - com_world, force)
        if receptacle_com_world is not None:
            self.reaction = np.r_[-force, -couple + np.cross(point_world - receptacle_com_world, -force)]
        was_lit = s.lit
        if u >= p.turns_to_seat - .02:
            s.lit = True
        elif u < p.turns_to_seat - p.lit_hysteresis_turns:
            s.lit = False
        if s.lit != was_lit:
            s.events.append(dict(event='lit' if s.lit else 'unlit', time_s=float(time_s), turns=s.turns))
        return np.r_[force, torque]

    def snapshot(self) -> dict:
        data = asdict(self.state)
        data.pop('events')
        data.update(name=self.name, turns_to_seat=self.params.turns_to_seat, lead_m=self.params.lead_m)
        return {key: (None if isinstance(value, float) and not math.isfinite(value) else value)
                for key, value in data.items()}

    def summary(self) -> dict:
        return dict(self.snapshot(), params=asdict(self.params), events=list(self.state.events),
                    model='task-owned virtual screw thread; explicit wrench on the free part')
