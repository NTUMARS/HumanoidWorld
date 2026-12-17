"""Task-owned virtual liquid between a free pouring source (a pitcher) and a target cup.

Newton's SolverMuJoCo does not simulate fluids, so the liquid of a pour task is an explicit, deterministic state
updated every physics step from the measured poses of two rigid bodies (H2 + Sharpa pour-water task):

* The source holds ``volume`` of liquid in a cylindrical cavity (``inner_radius_m`` from ``floor_height_m`` up). The
  free surface is the plane perpendicular to world up that encloses ``volume`` at the current tilt: a table of the
  cavity volume below a plane (tilt x plane offset) is computed once and inverted per step.
* Liquid leaves over the lowest point of the lip (the spout point or a rim point) once the cavity below the plane
  through that point cannot hold it, as a weir: ``Q = Cd * 2/3 * w * sqrt(2 g) * h^1.5`` with the lip width ``w`` and
  the head ``h`` = excess volume / free-surface area at the lip level.
* The stream leaves the lip horizontally outward at the weir's critical speed plus the lip's rigid velocity and falls
  ballistically. Where it crosses the cup's rim plane inside the cup's inner radius the volume goes into the cup;
  otherwise it is spilled (recorded on a 1 cm grid of the spill plane). A full cup overflows into the spill.
* The liquid's weight acts on both bodies (their assets carry the empty containers' mass): ``rho g V`` downward at a
  container point (``liquid_point_m``), returned as world wrenches at each body's centre of mass.

Conventions as :mod:`humanoid_newton.engine.screw_coupling`: world frame, quaternions ``[x, y, z, w]``, wrench
``[fx, fy, fz, tx, ty, tz]`` with the force at the body centre of mass, ``body_qd`` linear velocity at the centre of
mass. Volumes are SI inside (m^3) and millilitres in snapshots. This is a mechanism model for task logic, scoring and
rendering, not fluid dynamics: no sloshing, no film flow along the outside of the spout, no flight delay.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from functools import lru_cache
import math

import numpy as np

GRAVITY = 9.81
ML = 1.e-6


@dataclass(frozen=True)
class PourParams:
    # Source cavity (source-local frame: origin at the bottom centre, +Z up the axis).
    inner_radius_m: float = .0375
    floor_height_m: float = .005
    rim_height_m: float = .115
    spout_point_m: tuple = (.052, 0., .115)
    spout_width_m: float = .022
    rim_width_m: float = .03            # weir width when the liquid leaves over a plain rim point
    rim_samples: int = 36
    discharge_coefficient: float = .6
    initial_volume_ml: float = 250.
    density_kg_m3: float = 1000.
    liquid_point_m: tuple = (0., 0., .035)
    # Target cup (cup-local frame: origin at the bottom centre, +Z up).
    cup_inner_radius_m: float = .0315
    cup_floor_height_m: float = .006
    cup_rim_height_m: float = .095
    cup_liquid_point_m: tuple = (0., 0., .03)
    # World height where a stream that misses the cup ends (the tabletop).
    spill_plane_z_m: float = 1.18
    spill_cell_m: float = .01
    apply_weight: bool = True

    @property
    def cup_capacity_m3(self) -> float:
        return math.pi * self.cup_inner_radius_m ** 2 * (self.cup_rim_height_m - self.cup_floor_height_m)

    @property
    def source_capacity_m3(self) -> float:
        return math.pi * self.inner_radius_m ** 2 * (self.rim_height_m - self.floor_height_m)


def quat_matrix(q) -> np.ndarray:
    """Rotation matrix of a unit quaternion ``[x, y, z, w]`` (cheaper than scipy per physics step)."""
    x, y, z, w = (float(v) for v in q)
    n = x * x + y * y + z * z + w * w
    s = 2. / n if n > 0. else 0.
    return np.array([[1. - s * (y * y + z * z), s * (x * y - z * w), s * (x * z + y * w)],
                     [s * (x * y + z * w), 1. - s * (x * x + z * z), s * (y * z - x * w)],
                     [s * (x * z - y * w), s * (y * z + x * w), 1. - s * (x * x + y * y)]])


@lru_cache(maxsize=8)
def volume_table(radius: float, floor: float, top: float, tilts: int = 181, levels: int = 320, samples: int = 400):
    """(tilt grid rad, plane offsets [tilt, level], volumes [tilt, level]) of a cylinder of ``radius`` between ``floor``
    and ``top`` below the plane ``sin(a) x + cos(a) z = c``. ``top`` extends above the rim so that a head over the lip
    stays invertible."""
    alpha = np.linspace(0., math.pi, tilts)
    t = (np.arange(samples) + .5) * math.pi / samples
    x = radius * np.cos(t)
    weight = 2. * radius * radius * np.sin(t) ** 2 * (math.pi / samples)
    s, c = np.sin(alpha)[:, None], np.cos(alpha)[:, None]
    corners = np.stack([s * radius + c * floor, -s * radius + c * floor, s * radius + c * top, -s * radius + c * top])
    low, high = corners.min(0)[:, 0], corners.max(0)[:, 0]
    offsets = low[:, None] + (high - low)[:, None] * np.linspace(0., 1., levels)[None, :]
    height = top - floor
    sx = s[:, :, None] * x[None, None, :]                  # [tilt, 1, sample]
    cc = c[:, :, None]
    o = offsets[:, :, None]
    with np.errstate(divide='ignore', invalid='ignore'):
        bound = (o - sx) / cc
        up = np.clip(bound - floor, 0., height)
        down = np.clip(top - bound, 0., height)
    level = np.where(o - sx >= 0., height, 0.)
    length = np.where(cc > 1.e-9, up, np.where(cc < -1.e-9, down, level))
    volumes = (length * weight[None, None, :]).sum(-1)
    volumes = np.maximum.accumulate(volumes, axis=1)       # numerically monotone per tilt
    return alpha, offsets, volumes


@dataclass
class PourState:
    volume_source_ml: float = 0.
    volume_cup_ml: float = 0.
    volume_spill_ml: float = 0.
    poured_ml: float = 0.
    flow_ml_s: float = 0.
    pouring: bool = False
    tilt_deg: float = 0.
    head_mm: float = 0.
    outlet: str | None = None
    surface_offset_m: float = float('nan')
    up_local: list = field(default_factory=lambda: [0., 0., 1.])
    cup_fill_m: float = 0.
    stream_exit_m: list | None = None
    stream_velocity_m_s: list | None = None
    stream_landing_m: list | None = None
    landing: str | None = None
    first_pour_time_s: float | None = None
    max_flow_ml_s: float = 0.
    spills: dict = field(default_factory=dict)
    events: list = field(default_factory=list)


class PourCoupling:
    """Stateful liquid of one source/cup pair. Call :meth:`step` once per physics step."""

    def __init__(self, params: PourParams | None = None, name: str = 'pour'):
        self.params = params or PourParams()
        self.name = name
        p = self.params
        if p.initial_volume_ml * ML > p.source_capacity_m3:
            raise ValueError(f'{name}: {p.initial_volume_ml} mL exceed the source cavity '
                             f'({p.source_capacity_m3 / ML:.0f} mL)')
        self._table = volume_table(float(p.inner_radius_m), float(p.floor_height_m), float(p.rim_height_m))
        self._min_area = .05 * math.pi * p.inner_radius_m ** 2
        angles = np.linspace(0., 2. * math.pi, int(p.rim_samples), endpoint=False)
        rim = np.c_[p.inner_radius_m * np.cos(angles), p.inner_radius_m * np.sin(angles),
                    np.full(len(angles), p.rim_height_m)]
        self._lips = np.vstack([np.asarray(p.spout_point_m, float)[None, :], rim])
        self._widths = np.r_[p.spout_width_m, np.full(len(angles), p.rim_width_m)]
        self.volume = p.initial_volume_ml * ML
        self.cup_volume = 0.
        self.spill_volume = 0.
        self.state = PourState(volume_source_ml=p.initial_volume_ml)
        self.source_wrench = np.zeros(6)
        self.cup_wrench = np.zeros(6)

    # ----- geometry -------------------------------------------------------------------------------------------------
    def _rows(self, tilt: float):
        alpha = self._table[0]
        position = float(np.clip(tilt, 0., math.pi)) / (alpha[1] - alpha[0])
        i = min(int(position), len(alpha) - 2)
        return i, position - i

    def surface_offset(self, volume: float, tilt: float) -> float:
        """Plane offset ``c`` (``up_local . p = c``) of the free surface enclosing ``volume`` at ``tilt`` (rad)."""
        _, offsets, volumes = self._table
        i, w = self._rows(tilt)
        c0 = np.interp(volume, volumes[i], offsets[i])
        c1 = np.interp(volume, volumes[i + 1], offsets[i + 1])
        return float((1. - w) * c0 + w * c1)

    def volume_below(self, offset: float, tilt: float) -> float:
        """Cavity volume below the plane ``up_local . p = offset`` at ``tilt`` (rad)."""
        _, offsets, volumes = self._table
        i, w = self._rows(tilt)
        return float((1. - w) * np.interp(offset, offsets[i], volumes[i])
                     + w * np.interp(offset, offsets[i + 1], volumes[i + 1]))

    def surface_area(self, offset: float, tilt: float) -> float:
        """Free-surface area of the cavity at the plane ``offset`` (finite difference of :meth:`volume_below`)."""
        delta = 5.e-4
        area = (self.volume_below(offset + delta, tilt) - self.volume_below(offset - delta, tilt)) / (2. * delta)
        return max(area, self._min_area)

    def cup_fill_height(self, volume: float | None = None) -> float:
        p = self.params
        v = self.cup_volume if volume is None else volume
        return float(min(v, p.cup_capacity_m3) / (math.pi * p.cup_inner_radius_m ** 2))

    # ----- step -----------------------------------------------------------------------------------------------------
    def step(self, time_s: float, dt: float, source_pose, source_velocity, source_com_local, cup_pose,
             cup_com_local=None):
        """Advance the liquid by ``dt``; returns ``(source_wrench, cup_wrench)`` (world, at the centres of mass)."""
        p, s = self.params, self.state
        source_pose = np.asarray(source_pose, float)
        cup_pose = np.asarray(cup_pose, float)
        rs = quat_matrix(source_pose[3:7])
        up = rs[2].copy()                                   # world +Z in the source frame
        tilt = math.acos(float(np.clip(up[2], -1., 1.)))
        heights = self._lips @ up
        k = int(np.argmin(heights))
        lip_offset = float(heights[k])
        head, c = 0., float('nan')
        if self.volume > 0.:
            excess = self.volume - self.volume_below(lip_offset, tilt)
            if excess > 0.:
                head = excess / self.surface_area(lip_offset, tilt)
                c = lip_offset + head
            else:
                c = self.surface_offset(self.volume, tilt)
        flow = 0.
        if head > 0.:
            flow = (p.discharge_coefficient * 2. / 3. * float(self._widths[k]) * math.sqrt(2. * GRAVITY)
                    * head ** 1.5)
        moved = min(self.volume, flow * dt)
        s.tilt_deg, s.surface_offset_m, s.up_local = math.degrees(tilt), c, up.tolist()
        s.head_mm = 1000. * max(head, 0.)
        s.outlet = ('spout' if k == 0 else 'rim') if moved > 0. else None
        was_pouring = s.pouring
        s.pouring = moved > 0.
        s.flow_ml_s = moved / dt / ML if dt > 0. else 0.
        s.max_flow_ml_s = max(s.max_flow_ml_s, s.flow_ml_s)
        rc = quat_matrix(cup_pose[3:7])
        cup_floor_world = cup_pose[:3] + rc[:, 2] * p.cup_floor_height_m
        if moved > 0.:
            velocity = np.asarray(source_velocity, float)
            com_world = source_pose[:3] + rs @ np.asarray(source_com_local, float)
            lip = self._lips[k]
            exit_world = source_pose[:3] + rs @ lip
            radial = rs @ np.r_[lip[:2], 0.]
            radial[2] = 0.
            norm = float(np.linalg.norm(radial))
            radial = radial / norm if norm > 1.e-9 else np.zeros(3)
            speed = math.sqrt(2. * GRAVITY * max(head, 0.) / 3.)
            v0 = speed * radial + velocity[:3] + np.cross(velocity[3:], exit_world - com_world)
            landing, point = self._trajectory(exit_world, v0, cup_pose, rc, cup_floor_world)
            s.stream_exit_m, s.stream_velocity_m_s, s.stream_landing_m = (
                exit_world.tolist(), v0.tolist(), point.tolist())
            s.landing = landing
            self.volume -= moved
            if landing == 'cup':
                room = max(0., p.cup_capacity_m3 - self.cup_volume)
                into = min(moved, room)
                self.cup_volume += into
                self._spill(point, moved - into)
            else:
                self._spill(point, moved)
            if not was_pouring:
                s.events.append(dict(event='pour_started', time_s=float(time_s), tilt_deg=s.tilt_deg,
                                     landing=landing, source_ml=self.volume / ML))
                if s.first_pour_time_s is None:
                    s.first_pour_time_s = float(time_s)
        else:
            s.stream_exit_m = s.stream_velocity_m_s = s.stream_landing_m = None
            s.landing = None
            if was_pouring:
                s.events.append(dict(event='pour_stopped', time_s=float(time_s), tilt_deg=s.tilt_deg,
                                     source_ml=self.volume / ML, cup_ml=self.cup_volume / ML))
        s.volume_source_ml = self.volume / ML
        s.volume_cup_ml = self.cup_volume / ML
        s.volume_spill_ml = self.spill_volume / ML
        s.poured_ml = p.initial_volume_ml - s.volume_source_ml
        s.cup_fill_m = self.cup_fill_height()
        self.source_wrench = np.zeros(6)
        self.cup_wrench = np.zeros(6)
        if p.apply_weight:
            self.source_wrench = self._weight(self.volume, source_pose, rs, source_com_local, p.liquid_point_m)
            self.cup_wrench = self._weight(self.cup_volume, cup_pose, rc,
                                           np.zeros(3) if cup_com_local is None else cup_com_local,
                                           p.cup_liquid_point_m)
        return self.source_wrench, self.cup_wrench

    def _weight(self, volume, pose, rotation, com_local, point_local):
        force = np.array([0., 0., -self.params.density_kg_m3 * GRAVITY * volume])
        com = pose[:3] + rotation @ np.asarray(com_local, float)
        point = pose[:3] + rotation @ np.asarray(point_local, float)
        return np.r_[force, np.cross(point - com, force)]

    def _trajectory(self, start, v0, cup_pose, rc, cup_floor_world):
        """('cup' or 'spill', end point) of a ballistic stream from ``start`` with velocity ``v0``."""
        p = self.params
        rim_z = float(cup_pose[2] + rc[2, 2] * p.cup_rim_height_m)
        axis_xy = cup_pose[:2]

        def at_height(z):
            dz = start[2] - z
            if dz <= 0.:
                return 0.
            vz = v0[2]
            return (vz + math.sqrt(vz * vz + 2. * GRAVITY * dz)) / GRAVITY

        def point(t):
            return start + v0 * t + np.array([0., 0., -.5 * GRAVITY * t * t])

        if start[2] >= rim_z:
            crossing = point(at_height(rim_z))
            if float(np.linalg.norm(crossing[:2] - axis_xy)) <= p.cup_inner_radius_m:
                surface = float(cup_floor_world[2]) + self.cup_fill_height()
                return 'cup', point(at_height(min(surface, rim_z)))
        elif (float(np.linalg.norm(start[:2] - axis_xy)) <= p.cup_inner_radius_m
              and start[2] >= float(cup_floor_world[2])):
            return 'cup', start
        return 'spill', point(at_height(p.spill_plane_z_m))

    def _spill(self, point, volume):
        if volume <= 0.:
            return
        self.spill_volume += volume
        cell = self.params.spill_cell_m
        key = f'{round(float(point[0]) / cell)},{round(float(point[1]) / cell)}'
        self.state.spills[key] = self.state.spills.get(key, 0.) + volume / ML

    # ----- records --------------------------------------------------------------------------------------------------
    def snapshot(self) -> dict:
        data = asdict(self.state)
        data.pop('events')
        data.update(name=self.name, initial_volume_ml=self.params.initial_volume_ml,
                    cup_capacity_ml=self.params.cup_capacity_m3 / ML)
        return {key: (None if isinstance(value, float) and not math.isfinite(value) else value)
                for key, value in data.items()}

    def summary(self) -> dict:
        return dict(self.snapshot(), params=asdict(self.params), events=list(self.state.events),
                    model='task-owned virtual liquid (volume table, weir outflow, ballistic stream); not fluid dynamics')
