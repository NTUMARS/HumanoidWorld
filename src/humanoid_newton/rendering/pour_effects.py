"""Display-only motion of a task pour liquid: a flowing stream, splash, bubbles and ripples.

For the H2 pour-water task: the stream looks like it flows, and the glass shows some splash.
Everything is generated from the recorded pour-coupling states (``engine/pour_coupling.py``: lip exit point and
velocity, flow, landing, cup fill) and the recorded cup and source poses. The coupling's volumes, the score and the
physics are unchanged. This is a visual layer, not fluid dynamics:

- **Stream.** Fluid elements leave the lip with the recorded exit velocity and fall ballistically, so the stream has a
  flight delay, a falling front at the start and a detached tail at the stop. The cross-section follows continuity
  (the stream necks as it accelerates). It leaves the spout as a flat sheet that oscillates. Disturbances ride with the
  elements and grow downstream: varicose and sinuous modes and small azimuthal bumps. At low flow the varicose mode
  pinches the stream into beads.
- **Source.** The liquid in the source is a closed body: the inset cavity (cylinder plus the spout flare) cut by the
  recorded free-surface plane each frame, so it fills the spout up to the brim while pouring and the stream leaves
  from it over the lip. Its surface carries small ripples running to the spout while pouring.
- **Impact.** Splash droplets are thrown up and out of the landing point, counted from the arriving flow. Entrained
  bubbles dive, rise and float as foam. The cup's liquid surface gets a crater, outgoing ripples and chop at the
  impact, and a decaying slosh after the stop. Drips leave the lip after the stop while it is over the cup.

Deterministic for a seed. Lengths in metres, times in seconds; flows in m^3/s internally.
"""
from __future__ import annotations

import math

import numpy as np

from humanoid_newton.engine.pour_coupling import quat_matrix

G = 9.81
ML = 1.e-6
DE = .002                  # emission sample spacing (s)
FULL_FLOW = 60. * ML       # flow that sets the nominal effect amplitudes (m^3/s)
GRAVITY = np.array([0., 0., -G])


def icosphere(subdivisions: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Unit sphere (points, triangle faces wound outward)."""
    t = (1. + math.sqrt(5.)) / 2.
    points = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
              (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    points = [np.array(p, float) / np.linalg.norm(p) for p in points]
    faces = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6),
             (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10),
             (8, 6, 7), (9, 8, 1)]
    for _ in range(subdivisions):
        cache, refined = {}, []

        def middle(a, b):
            key = (min(a, b), max(a, b))
            if key not in cache:
                m = points[a] + points[b]
                points.append(m / np.linalg.norm(m))
                cache[key] = len(points) - 1
            return cache[key]
        for a, b, c in faces:
            ab, bc, ca = middle(a, b), middle(b, c), middle(c, a)
            refined += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        faces = refined
    return np.asarray(points), np.asarray(faces, int)


def mesh_normals(points: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Area-weighted vertex normals of triangle or quad faces (wound outward)."""
    faces = np.asarray(faces)
    tris = faces if faces.shape[1] == 3 else np.vstack([faces[:, [0, 1, 2]], faces[:, [0, 2, 3]]])
    p = points[tris]
    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    out = np.zeros_like(points)
    for k in range(3):
        np.add.at(out, tris[:, k], n)
    length = np.linalg.norm(out, axis=1, keepdims=True)
    return np.where(length > 1.e-15, out / np.maximum(length, 1.e-15), [0., 0., 1.])


def quat_z_to(direction: np.ndarray) -> np.ndarray:
    """Quaternions [w, x, y, z] rotating +Z onto each row of ``direction``."""
    d = direction / np.maximum(np.linalg.norm(direction, axis=1, keepdims=True), 1.e-12)
    w = 1. + d[:, 2]
    q = np.c_[w, -d[:, 1], d[:, 0], np.zeros(len(d))]
    flip = w < 1.e-6
    q[flip] = [0., 1., 0., 0.]
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def _noise(x, freqs, phases, weights):
    return sum(w * np.sin(2. * math.pi * f * x + p) for f, p, w in zip(freqs, phases, weights)) / sum(weights)


class PourEffects:
    """Display motion of one recorded task liquid (``pour_liquids`` item) poured into a cylindrical cup."""

    N_DROPS = 128
    N_BUBBLES = 240

    def __init__(self, record_times, states, cup_poses, params: dict, *, source_poses=None, seed: int = 7,
                 style: dict | None = None):
        self.t = np.asarray(record_times, float)
        states = list(states)
        self.pouring = np.array([bool(s.get('pouring')) and s.get('stream_exit_m') is not None for s in states])
        nan3 = [math.nan] * 3
        self.exit = np.array([s.get('stream_exit_m') or nan3 for s in states], float)
        self.v0 = np.array([s.get('stream_velocity_m_s') or nan3 for s in states], float)
        self.landing = np.array([s.get('stream_landing_m') or nan3 for s in states], float)
        self.in_cup = np.array([s.get('landing') == 'cup' for s in states])
        self.flow = np.array([float(s.get('flow_ml_s') or 0.) * ML for s in states])
        self.fill = np.array([float(s.get('cup_fill_m') or 0.) for s in states])
        self.up = np.array([s.get('up_local') or [0., 0., 1.] for s in states], float)
        self.offset = np.array([math.nan if s.get('surface_offset_m') is None else float(s['surface_offset_m'])
                                for s in states])
        self.source_ml = np.array([float(s.get('volume_source_ml') or 0.) for s in states])
        self.cup_poses = np.asarray(cup_poses, float)
        self.source_poses = None if source_poses is None else np.asarray(source_poses, float)
        self.cup_r = float(params.get('cup_inner_radius_m', .0315))
        self.fill_r = self.cup_r - .0004
        self.floor = float(params.get('cup_floor_height_m', .006)) + .0004
        self.rim = float(params.get('cup_rim_height_m', .095))
        self.spout = np.asarray(params.get('spout_point_m', [0., 0., 0.]), float)
        self.spout_half_width = float(params.get('spout_width_m', .022)) / 2.
        style = dict(style or {})
        # Source cavity (the coupling's cylinder) and its spout flare (display geometry of the source asset).
        spout = style.get('source_spout', {})
        self.src_r = float(params.get('inner_radius_m', .0345))
        self.src_floor = float(params.get('floor_height_m', .005))
        self.src_rim = float(params.get('rim_height_m', .135))
        self.flare_start = float(spout.get('flare_start_m', self.src_rim))
        self.flare_half = math.radians(float(spout.get('half_angle_deg', 0.)))
        self.flare_amp = max(float(np.hypot(*self.spout[:2])) - self.src_r, 0.)
        self.scale = {key: float(style.get(key, 1.)) for key in ('splash', 'bubbles', 'ripples', 'disturbance')}
        self.seed = int(style.get('seed', seed))
        rng = np.random.default_rng(self.seed)
        self.phases = rng.uniform(0., 2. * math.pi, 32)
        self.chop_dirs = rng.uniform(0., 2. * math.pi, 4)
        self._arrivals()
        self._history()
        self._drops(rng)
        self._bubbles(rng)
        self._cavity()

    # ----- recorded state ---------------------------------------------------------------------------------------------
    def _nearest(self, times):
        times = np.asarray(times, float)
        right = np.clip(np.searchsorted(self.t, times), 0, len(self.t) - 1)
        left = np.maximum(right - 1, 0)
        return np.where(abs(self.t[left] - times) <= abs(self.t[right] - times), left, right)

    def cup_frame(self, time: float) -> tuple[np.ndarray, np.ndarray]:
        pose = self.cup_poses[int(self._nearest([time])[0])]
        return pose[:3], quat_matrix(pose[3:7])

    def fill_at(self, times):
        return np.interp(times, self.t, self.fill)

    def surface_z(self, times) -> np.ndarray:
        """World height of the mean cup liquid surface (the display fill top)."""
        times = np.atleast_1d(np.asarray(times, float))
        idx = self._nearest(times)
        rz = np.array([quat_matrix(q)[2, 2] for q in self.cup_poses[idx, 3:7]])
        return self.cup_poses[idx, 2] + rz * (self.floor + self.fill_at(times))

    def _emission(self, taus):
        """Pouring flag, exit point, exit velocity, flow, cup landing and landing height of fluid leaving at ``taus``."""
        taus = np.asarray(taus, float)
        j = np.clip(np.searchsorted(self.t, taus), 1, len(self.t) - 1)
        i = j - 1
        w = np.clip((taus - self.t[i]) / np.maximum(self.t[j] - self.t[i], 1.e-9), 0., 1.)
        near = np.where(w < .5, i, j)
        both = self.pouring[i] & self.pouring[j]
        pouring = self.pouring[near] | both

        def blend(values):
            out = values[near].copy()
            mix = values[i] * (1. - w)[:, None] + values[j] * w[:, None] if values.ndim == 2 else \
                values[i] * (1. - w) + values[j] * w
            out[both] = mix[both]
            alone = pouring & ~both
            alone_idx = np.where(self.pouring[i], i, j)
            out[alone] = values[alone_idx][alone]
            return out
        return (pouring, blend(self.exit), blend(self.v0), np.where(pouring, blend(self.flow), 0.),
                self.in_cup[np.where(self.pouring[near], near, np.where(self.pouring[i], i, j))],
                blend(self.landing)[:, 2])

    @staticmethod
    def _fall_time(exit_z, vz, z):
        return (vz + np.sqrt(np.maximum(vz * vz + 2. * G * (exit_z - z), 0.))) / G

    # ----- precomputed arrivals and histories -------------------------------------------------------------------------
    def _arrivals(self):
        """Every emitted sample that lands in the cup: arrival time, point, velocity and flow."""
        if not self.pouring.any():
            self.arr = dict(t=np.zeros(0), tau=np.zeros(0), p=np.zeros((0, 3)), v=np.zeros((0, 3)), q=np.zeros(0))
            return
        start, end = self.t[self.pouring].min() - DE, self.t[self.pouring].max() + DE
        taus = np.arange(start, end, DE)
        pouring, exit_p, v0, flow, in_cup, land_z = self._emission(taus)
        keep = pouring & in_cup & np.isfinite(exit_p).all(axis=1)
        taus, exit_p, v0, flow, land_z = taus[keep], exit_p[keep], v0[keep], flow[keep], land_z[keep]
        a = self._fall_time(exit_p[:, 2], v0[:, 2], land_z)
        a = self._fall_time(exit_p[:, 2], v0[:, 2], self.surface_z(taus + a))
        p = exit_p + v0 * a[:, None] + .5 * GRAVITY * (a * a)[:, None]
        v = v0 + GRAVITY * a[:, None]
        order = np.argsort(taus + a)
        self.arr = dict(t=(taus + a)[order], tau=taus[order], p=p[order], v=v[order], q=flow[order])

    def _history(self):
        """Arriving flow, impact point (cup frame) and drip impulses on a 5 ms grid; stop events for the slosh."""
        dt = .005
        t0 = float(self.t[0]) - 1.
        self.hist_t = np.arange(t0, float(self.t[-1]) + 3., dt)
        rate = np.zeros(len(self.hist_t))
        imp = np.full((len(self.hist_t), 2), np.nan)
        if len(self.arr['t']):
            bins = np.clip(((self.arr['t'] - t0) / dt).astype(int), 0, len(rate) - 1)
            np.add.at(rate, bins, self.arr['q'] * DE / dt)
            c, r = self.cup_frame(float(self.arr['t'][0]))
            local = (self.arr['p'] - c) @ r
            weight = np.zeros(len(rate))
            acc = np.zeros((len(rate), 2))
            np.add.at(weight, bins, self.arr['q'])
            np.add.at(acc, bins, local[:, :2] * self.arr['q'][:, None])
            hit = weight > 0.
            imp[hit] = acc[hit] / weight[hit, None]
        kernel = np.ones(5) / 5.
        self.hist_rate = np.convolve(rate, kernel, mode='same')
        # Impact point: hold the last known point (forward fill), the first known before it.
        known = np.where(np.isfinite(imp[:, 0]))[0]
        if len(known):
            idx = np.maximum.accumulate(np.where(np.isfinite(imp[:, 0]), np.arange(len(imp)), 0))
            idx[:known[0]] = known[0]
            imp = imp[idx]
        else:
            imp[:] = 0.
        self.hist_imp = imp
        # Stops: the end of each contiguous run of arrivals; slosh along the last horizontal arrival velocity.
        self.stops = []
        if len(self.arr['t']):
            gaps = np.where(np.diff(self.arr['t']) > .05)[0]
            for k in list(gaps) + [len(self.arr['t']) - 1]:
                c, r = self.cup_frame(float(self.arr['t'][k]))
                v = r.T @ self.arr['v'][k]
                self.stops.append((float(self.arr['t'][k]), math.atan2(v[1], v[0])))
        self.drip_impulses = []

    def _rate(self, times):
        return np.interp(times, self.hist_t, self.hist_rate, left=0., right=0.)

    def _impact(self, time):
        k = int(np.clip(round((time - self.hist_t[0]) / (self.hist_t[1] - self.hist_t[0])), 0, len(self.hist_t) - 1))
        return self.hist_imp[k]

    def _drops(self, rng):
        """Splash droplets from the arrivals and drips from the lip after each stop (spawn time, point, velocity,
        radius, life, slot)."""
        a = self.arr
        rows = []
        if len(a['t']):
            fill = self.fill_at(a['t'])
            # About 6 droplets per mL arriving (0.6-1.8 mm, visible at the task cameras: smaller refractive droplets
            # vanished in renders); a jet on the bare glass floor or a shallow film
            # splashes more.
            lam = 6. * self.scale['splash'] * a['q'] / ML * DE * np.where(fill < .005, 2., 1.)
            counts = rng.poisson(lam)
            for k in np.nonzero(counts)[0]:
                speed = float(np.linalg.norm(a['v'][k]))
                s_imp = float(np.clip(speed / 1.5, .4, 1.3))
                spread = fill[k] < .003
                jet_r = math.sqrt(a['q'][k] / (math.pi * max(speed, .3)))
                for _ in range(int(counts[k])):
                    phi = rng.uniform(0., 2. * math.pi)
                    uh = rng.uniform(.06, .3) * s_imp * (1.8 if spread else 1.)
                    uz = rng.uniform(.3, .85) * s_imp * (.6 if spread else 1.)
                    radius = math.exp(rng.uniform(math.log(.0006), math.log(.0018)))
                    direction = np.array([math.cos(phi), math.sin(phi), 0.])
                    p0 = a['p'][k] + direction * (jet_r + .001) + [0., 0., .0005]
                    rows.append((float(a['t'][k]) + rng.uniform(0., DE), p0, direction * uh + [0., 0., uz], radius))
        # Drips: after each stop, while the lip is over the cup opening and above the rim.
        if self.source_poses is not None:
            for t_stop, _ in self.stops:
                for delay in (.2, .45, .8):
                    t_drip = t_stop + delay
                    i = int(self._nearest([t_drip])[0])
                    pose = self.source_poses[i]
                    lip = pose[:3] + quat_matrix(pose[3:7]) @ self.spout
                    c, r = self.cup_frame(t_drip)
                    local = r.T @ (lip - c)
                    if math.hypot(local[0], local[1]) > self.cup_r - .006 or local[2] < self.rim:
                        continue
                    i0 = int(self._nearest([t_drip - .04])[0])
                    prev = self.source_poses[i0]
                    lip0 = prev[:3] + quat_matrix(prev[3:7]) @ self.spout
                    velocity = (lip - lip0) / max(self.t[i] - self.t[i0], 1.e-3)
                    radius = rng.uniform(.0016, .0021)
                    rows.append((t_drip, lip - [0., 0., radius], velocity, radius))
                    land = self._fall_time(lip[2], velocity[2], float(self.surface_z(t_drip + .1)[0]))
                    self.drip_impulses.append((t_drip + land, radius))
                    hit = lip + velocity * land + .5 * GRAVITY * land * land
                    for _ in range(3):   # a drip's own small splash
                        phi = rng.uniform(0., 2. * math.pi)
                        direction = np.array([math.cos(phi), math.sin(phi), 0.])
                        rows.append((t_drip + land, hit + direction * .002, direction * rng.uniform(.05, .15)
                                     + [0., 0., rng.uniform(.2, .4)], rng.uniform(.0004, .0008)))
        rows.sort(key=lambda row: row[0])
        self.drop_t = np.array([row[0] for row in rows])
        self.drop_p = np.array([row[1] for row in rows]).reshape(-1, 3)
        self.drop_v = np.array([row[2] for row in rows]).reshape(-1, 3)
        self.drop_r = np.array([row[3] for row in rows])
        # Life: until the droplet falls back to the liquid surface (capped).
        surface = self.surface_z(self.drop_t) if len(rows) else np.zeros(0)
        self.drop_life = np.minimum(self._fall_time(self.drop_p[:, 2], self.drop_v[:, 2], surface - .001), .6) \
            if len(rows) else np.zeros(0)
        # Drip impulses feed the ripples (a 30 ms bump equivalent to 25 mL/s).
        for t_hit, _ in self.drip_impulses:
            bump = np.abs(self.hist_t - t_hit) < .015
            self.hist_rate[bump] += 25. * ML

    def _bubbles(self, rng):
        a = self.arr
        rows = []
        if len(a['t']):
            lam = 3.2 * self.scale['bubbles'] * a['q'] / ML * DE
            counts = rng.poisson(lam)
            fill = self.fill_at(a['t'])
            c, r = self.cup_frame(float(a['t'][0])) if len(a['t']) else (np.zeros(3), np.eye(3))
            for k in np.nonzero(counts)[0]:
                if fill[k] < .002:
                    continue
                local = r.T @ (a['p'][k] - c)
                s_imp = float(np.clip(np.linalg.norm(a['v'][k]) / 1.5, .4, 1.3))
                for _ in range(int(counts[k])):
                    phi = rng.uniform(0., 2. * math.pi)
                    offset = rng.uniform(0., .004) * np.array([math.cos(phi), math.sin(phi)])
                    rows.append((float(a['t'][k]) + rng.uniform(0., DE), local[:2] + offset,
                                 rng.uniform(.004, .02) * s_imp, rng.uniform(.08, .16), rng.uniform(.12, .22),
                                 rng.uniform(.15, .6), phi + rng.uniform(-.8, .8), rng.uniform(.01, .04),
                                 math.exp(rng.uniform(math.log(.0003), math.log(.001))), rng.uniform(0., 6.28)))
        rows.sort(key=lambda row: row[0])
        names = ('t', 'xy', 'depth', 'dive', 'rise', 'foam', 'heading', 'drift', 'r', 'phase')
        self.bub = {name: np.array([row[k] for row in rows]) for k, name in enumerate(names)}
        if not rows:
            self.bub['xy'] = np.zeros((0, 2))
        self.bub['life'] = (self.bub['dive'] + self.bub['depth'] / np.maximum(self.bub['rise'], 1.e-3)
                            + self.bub['foam']) if rows else np.zeros(0)

    # ----- source body ------------------------------------------------------------------------------------------------
    def cavity_radius(self, z, theta):
        """Inset source cavity radius (m) at height ``z`` and azimuth ``theta`` (spout at +X)."""
        rise = np.clip((np.asarray(z, float) - self.flare_start) / max(self.src_rim - self.flare_start, 1.e-9), 0., 1.)
        if self.flare_half > 0.:
            u = np.clip(np.abs(np.angle(np.exp(1j * np.asarray(theta, float)))) / self.flare_half, 0., 1.)
            bump = np.cos(.5 * math.pi * u) ** 2
        else:
            bump = 0.
        return self.src_r - .0004 + self.flare_amp * rise ** 2 * bump

    def _cavity(self, segments: int = 48):
        """Closed inset cavity as a triangle soup (source frame) with split vertex normals: floor, rounded floor edge,
        wall, spout flare and the brim cap 0.4 mm below the rim."""
        floor, rim = self.src_floor + .0004, self.src_rim - .0004
        r0 = self.src_r - .0004
        # The wall ends at the brim cap: a flare start at or above it (the default without ``source_spout``) would
        # climb past the cap and fold the wall back down onto it.
        start = min(self.flare_start, rim)
        zs = [floor + .0026] + list(np.linspace(floor + .015, start, 6))
        if start < rim:
            zs += list(start + (rim - start) * np.linspace(1. / 6., 1., 6))
        th = np.linspace(0., 2. * math.pi, segments, endpoint=False)
        rings = [np.c_[(r0 - .0031) * np.cos(th), (r0 - .0031) * np.sin(th), np.full(segments, floor)],
                 np.c_[(r0 - .0012) * np.cos(th), (r0 - .0012) * np.sin(th), np.full(segments, floor + .0006)]]
        rings += [np.c_[self.cavity_radius(z, th) * np.cos(th), self.cavity_radius(z, th) * np.sin(th),
                        np.full(segments, z)] for z in zs]
        tris, group = [], []
        centre_floor, centre_top = np.array([0., 0., floor]), np.array([0., 0., rim])
        for k in range(segments):
            k1 = (k + 1) % segments
            tris.append((centre_floor, rings[0][k1], rings[0][k])); group.append(0)
            tris.append((centre_top, rings[-1][k], rings[-1][k1])); group.append(2)
            for i in range(len(rings) - 1):
                a, b, c, d = rings[i][k], rings[i][k1], rings[i + 1][k1], rings[i + 1][k]
                tris += [(a, b, c), (a, c, d)]; group += [1, 1]
        tris = np.asarray(tris)
        group = np.asarray(group)
        face = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
        face /= np.maximum(np.linalg.norm(face, axis=1, keepdims=True), 1.e-15)
        normals = np.repeat(face[:, None, :], 3, axis=1)
        normals[group == 0] = [0., 0., -1.]
        normals[group == 2] = [0., 0., 1.]
        # Smooth the wall and flare: average face normals at shared positions (radial plus the flare's slant).
        wall = group == 1
        keys = np.round(tris[wall].reshape(-1, 3) * 1.e6).astype(np.int64)
        _, inverse = np.unique(keys, axis=0, return_inverse=True)
        acc = np.zeros((inverse.max() + 1, 3))
        np.add.at(acc, inverse.ravel(), np.repeat(face[wall], 3, axis=0))
        acc /= np.maximum(np.linalg.norm(acc, axis=1, keepdims=True), 1.e-15)
        normals[wall] = acc[inverse.ravel()].reshape(-1, 3, 3)
        self.cav_tris, self.cav_normals = tris, normals
        self.CAP_SIDES, self.CAP_RINGS = 64, 4
        self.body_triangles = 2 * len(tris) + self.CAP_SIDES * (2 * self.CAP_RINGS - 1)

    def source_plane(self, time: float):
        """Interpolated free-surface plane (unit normal, offset) in the source frame and the source volume (mL)."""
        j = int(np.clip(np.searchsorted(self.t, time), 1, len(self.t) - 1))
        i = j - 1
        w = float(np.clip((time - self.t[i]) / max(self.t[j] - self.t[i], 1.e-9), 0., 1.))
        if not (np.isfinite(self.offset[i]) and np.isfinite(self.offset[j])):
            k = i if np.isfinite(self.offset[i]) else j
            return self.up[k], float(self.offset[k]), float(self.source_ml[k])
        up = self.up[i] * (1. - w) + self.up[j] * w
        return up / np.linalg.norm(up), float(self.offset[i] * (1. - w) + self.offset[j] * w), \
            float(self.source_ml[i] * (1. - w) + self.source_ml[j] * w)

    def source_body(self, time: float):
        """The source liquid (source frame): triangle-soup points and normals (``body_triangles`` * 3), unused
        triangles collapsed onto the floor centre, or None when the source is empty."""
        n, c, volume = self.source_plane(time)
        if volume < .5 or not math.isfinite(c):
            return None
        tri, nor = self.cav_tris, self.cav_normals
        d = tri @ n - c
        inside = d <= 0.
        count = inside.sum(axis=1)
        out_p, out_n = [tri[count == 3]], [nor[count == 3]]
        cut = []

        def lerp(a, b, da, db, na, nb):
            u = (da / (da - db))[:, None]
            normal = na + (nb - na) * u
            return a + (b - a) * u, normal / np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1.e-12)
        for want, odd_inside in ((1, True), (2, False)):
            sel = np.nonzero(count == want)[0]
            if not len(sel):
                continue
            # Rotate each triangle so its odd vertex (the inside one, or the outside one) comes first.
            odd = np.argmax(inside[sel] == odd_inside, axis=1)
            order = (odd[:, None] + np.arange(3)[None, :]) % 3
            p = np.take_along_axis(tri[sel], order[:, :, None], axis=1)
            q = np.take_along_axis(nor[sel], order[:, :, None], axis=1)
            dd = np.take_along_axis(d[sel], order, axis=1)
            iab, nab = lerp(p[:, 0], p[:, 1], dd[:, 0], dd[:, 1], q[:, 0], q[:, 1])
            iac, nac = lerp(p[:, 0], p[:, 2], dd[:, 0], dd[:, 2], q[:, 0], q[:, 2])
            if odd_inside:
                out_p.append(np.stack([p[:, 0], iab, iac], 1)); out_n.append(np.stack([q[:, 0], nab, nac], 1))
            else:
                out_p += [np.stack([iab, p[:, 1], p[:, 2]], 1), np.stack([iab, p[:, 2], iac], 1)]
                out_n += [np.stack([nab, q[:, 1], q[:, 2]], 1), np.stack([nab, q[:, 2], nac], 1)]
            cut += [iab, iac]
        if not cut:
            return None
        loop = np.vstack(cut)
        centre = loop.mean(axis=0)
        e1 = np.cross(n, [1., 0., 0.]) if abs(n[0]) < .9 else np.cross(n, [0., 1., 0.])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(n, e1)
        rel = loop - centre
        ang = np.arctan2(rel @ e2, rel @ e1)
        order = np.argsort(ang)
        ring = loop[order]
        # Resample the cut loop to CAP_SIDES points by perimeter (closed).
        closed = np.vstack([ring, ring[:1]])
        arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(closed, axis=0), axis=1))]
        u = np.linspace(0., arc[-1], self.CAP_SIDES, endpoint=False)
        boundary = np.stack([np.interp(u, arc, closed[:, k]) for k in range(3)], 1)
        fr = np.arange(1, self.CAP_RINGS + 1) / self.CAP_RINGS
        grid = centre + fr[:, None, None] * (boundary - centre)[None]          # (rings, sides, 3)
        # Ripples running to the spout while pouring (zero at the cap edge, so the cap meets the cut wall).
        state = self.pouring[self._nearest([time])[0]]
        lip = self.spout
        amp = .0005 * min(float(np.interp(time, self.t, self.flow)) / FULL_FLOW, 1.) if state else 0.
        pts = np.vstack([centre[None], grid.reshape(-1, 3)])
        f_all = np.r_[0., np.repeat(fr, self.CAP_SIDES)]
        weight = 4. * f_all * (1. - f_all)
        to_lip = pts - lip
        dist = np.linalg.norm(to_lip, axis=1)
        k_w = 2. * math.pi / .018
        phase = k_w * dist + 2. * math.pi * 3.5 * time
        pts = pts + (amp * weight * np.sin(phase))[:, None] * n
        dirs = to_lip / np.maximum(dist[:, None], 1.e-9)
        dirs -= (dirs @ n)[:, None] * n
        cap_n = n - (amp * weight * k_w * np.cos(phase))[:, None] * dirs
        cap_n /= np.linalg.norm(cap_n, axis=1, keepdims=True)
        sides = self.CAP_SIDES
        idx = lambda r, k: 1 + r * sides + (k % sides)
        faces = [(0, idx(0, k), idx(0, k + 1)) for k in range(sides)]
        for r in range(self.CAP_RINGS - 1):
            for k in range(sides):
                a, b, cc, dd_ = idx(r, k), idx(r, k + 1), idx(r + 1, k + 1), idx(r + 1, k)
                faces += [(a, dd_, cc), (a, cc, b)]
        faces = np.asarray(faces)
        cap_p, cap_q = pts[faces], cap_n[faces]
        tri_n = np.cross(cap_p[:, 1] - cap_p[:, 0], cap_p[:, 2] - cap_p[:, 0])
        if float(np.sum(tri_n @ n)) < 0.:                      # wind the cap to face out of the liquid (along n)
            cap_p, cap_q = cap_p[:, ::-1], cap_q[:, ::-1]
        out_p.append(cap_p); out_n.append(cap_q)
        points, normals = np.vstack(out_p), np.vstack(out_n)
        pad = self.body_triangles - len(points)
        hidden = np.array([0., 0., self.src_floor + .001])
        points = np.vstack([points, np.broadcast_to(hidden, (pad, 3, 3))]).reshape(-1, 3)
        normals = np.vstack([normals, np.broadcast_to([0., 0., 1.], (pad, 3, 3))]).reshape(-1, 3)
        return points, normals

    # ----- per-frame geometry -----------------------------------------------------------------------------------------
    def stream(self, time: float, rings: int = 40, sides: int = 20):
        """Tube points (rings * sides + 2 cap centres, world) and outward normals, or None when no stream shows."""
        ages = np.arange(0., .6, DE)
        taus = time - ages
        pouring, exit_p, v0, flow, in_cup, land_z = self._emission(taus)
        if not pouring.any():
            return None
        k0 = int(np.argmax(pouring))
        pos = exit_p + v0 * ages[:, None] + .5 * GRAVITY * (ages * ages)[:, None]
        end_z = np.where(in_cup, float(self.surface_z(time)[0]) - .004, land_z - .002)
        alive = pouring & (pos[:, 2] > end_z)
        if not alive[k0]:
            return None
        k1 = k0
        while k1 + 1 < len(ages) and alive[k1 + 1]:
            k1 += 1
        if k1 - k0 < 2:
            return None
        detached = ages[k0] > .004
        front_in_air = k1 + 1 >= len(ages) or not pouring[k1 + 1]
        block = slice(k0, k1 + 1)
        upstream = None
        if not detached and self.source_poses is not None and self.flare_amp > 0.:
            # Two points upstream of the lip in the brim water of the spout: the stream leaves the source liquid.
            pose = self.source_poses[int(self._nearest([time])[0])]
            radial = self.spout[:2] / max(float(np.hypot(*self.spout[:2])), 1.e-9)
            local = np.asarray([np.r_[self.spout[:2] - radial * back, self.src_rim - .0012] for back in (.008, .004)])
            # Only points at least 1.5 mm under the source's free surface (at a low head the stream starts at the lip).
            n, c, _ = self.source_plane(time)
            local = local[local @ n - c <= -.0015]
            m = len(local)
            if m:
                upstream = pose[:3] + local @ quat_matrix(pose[3:7]).T
                pos = np.vstack([upstream, pos[k0:]])
                ages = np.r_[[ages[k0]] * m, ages[k0:]]
                flow = np.r_[[flow[k0]] * m, flow[k0:]]
                v0 = np.vstack([np.repeat(v0[k0][None], m, 0), v0[k0:]])
                k1 = k1 - k0 + m
                k0 = 0
                block = slice(0, k1 + 1)
        centres_fine = pos[block]
        seg = np.linalg.norm(np.diff(centres_fine, axis=0), axis=1)
        arc = np.r_[0., np.cumsum(seg)]
        u = np.interp(np.linspace(0., arc[-1], rings), arc, np.arange(len(arc)))
        kk = np.arange(k0, k1 + 1)

        def at(values):
            values = values[block]
            if values.ndim == 1:
                return np.interp(u, np.arange(len(values)), values)
            return np.stack([np.interp(u, np.arange(len(values)), values[:, d]) for d in range(values.shape[1])], 1)
        centres = at(pos)
        age = np.interp(u, np.arange(len(kk)), ages[block])
        tau = time - age
        q = at(flow)
        velocity = at(v0) + GRAVITY * age[:, None]
        speed = np.linalg.norm(velocity, axis=1)
        radius = np.clip(np.sqrt(q / (math.pi * np.maximum(speed, .25))), .0005, .009)
        tangent = np.gradient(centres, axis=0)
        tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1.e-12)
        side = np.cross(tangent[0], [0., 0., 1.])
        if np.linalg.norm(side) < 1.e-3:
            side = np.array([1., 0., 0.])
        sides_v = np.zeros_like(centres)
        for i in range(rings):     # parallel transport
            side = side - (side @ tangent[i]) * tangent[i]
            side /= max(np.linalg.norm(side), 1.e-12)
            sides_v[i] = side
        normals_v = np.cross(tangent, sides_v)
        # Sheet at the spout relaxing to a round jet, with an oscillating ellipticity.
        aspect = (1. + 2. * np.exp(-age / .035)) * np.exp(.28 * np.exp(-age / .09) * np.sin(2. * math.pi * age / .05))
        width = np.minimum(radius * np.sqrt(aspect), self.spout_half_width * 1.1)
        thick = radius / np.sqrt(aspect)
        # Disturbances ride with the fluid (functions of the emission time) and grow downstream.
        ph = self.phases
        dist = self.scale['disturbance']
        grow = np.clip(age / .12, 0., 1.)
        low = np.clip((25. * ML - q) / (25. * ML), 0., 1.)
        amp_v = np.minimum(.85, (.04 + .14 * grow + .7 * low * grow) * dist)
        varicose = 1. + amp_v * _noise(tau, (13.1, 21.7, 34.3), ph[0:3], (1., .7, .5))
        varicose = np.maximum(varicose, .12)
        sway = .3 * grow * dist * radius
        offset = (sway * _noise(tau, (7.3, 11.9), ph[3:5], (1., .6)))[:, None] * sides_v + \
                 (sway * _noise(tau, (9.1, 15.7), ph[5:7], (1., .6)))[:, None] * normals_v
        theta = np.linspace(0., 2. * math.pi, sides, endpoint=False)
        bumps = np.zeros((rings, sides))
        for m, f in zip((2, 3, 4, 5), (3.1, 4.7, 6.3, 7.9)):
            bumps += .05 * dist * grow[:, None] * np.cos(m * theta[None, :] + 2. * math.pi * f * tau[:, None] + ph[8 + m])
        taper = np.ones(rings)
        n_t = 4
        cap = np.sqrt(np.clip(1. - (1. - np.arange(n_t) / n_t) ** 2, .02, 1.))
        if detached:
            taper[:n_t] = np.minimum(taper[:n_t], cap)
        if front_in_air:
            taper[-n_t:] = np.minimum(taper[-n_t:], cap[::-1])
        scale = (varicose * taper)[:, None] * (1. + bumps)
        ring = (np.cos(theta)[None, :, None] * (width[:, None, None] * sides_v[:, None, :])
                + np.sin(theta)[None, :, None] * (thick[:, None, None] * normals_v[:, None, :]))
        points = (centres + offset)[:, None, :] + ring * scale[:, :, None]
        points = np.vstack([points.reshape(-1, 3), [centres[0] + offset[0], centres[-1] + offset[-1]]])
        normals = mesh_normals(points, self.stream_faces(rings, sides))
        return points, normals

    @staticmethod
    def stream_faces(rings: int = 40, sides: int = 20) -> np.ndarray:
        faces = [(i * sides + k, i * sides + (k + 1) % sides, (i + 1) * sides + (k + 1) % sides, (i + 1) * sides + k)
                 for i in range(rings - 1) for k in range(sides)]
        top, bottom, last = rings * sides, rings * sides + 1, (rings - 1) * sides
        tris = [(top, (k + 1) % sides, k) for k in range(sides)]
        tris += [(bottom, last + k, last + (k + 1) % sides) for k in range(sides)]
        quads = np.asarray(faces)
        return np.vstack([np.c_[quads[:, 0], quads[:, 1], quads[:, 2]], np.c_[quads[:, 0], quads[:, 2], quads[:, 3]],
                          np.asarray(tris)])

    def surface(self, time: float, radii: np.ndarray, theta: np.ndarray) -> tuple[float, np.ndarray, float]:
        """Mean fill top (cup frame z) and the height offsets on the polar grid ``radii x theta`` (and the centre)."""
        fill = float(self.fill_at(time))
        mean = self.floor + fill
        rr, tt = np.meshgrid(np.r_[0., radii], theta, indexing='ij')
        x, y = rr * np.cos(tt), rr * np.sin(tt)
        h = np.zeros_like(rr)
        depth = float(np.clip(fill / .008, 0., 1.))
        imp = self._impact(time)
        d = np.hypot(x - imp[0], y - imp[1])
        ang = np.arctan2(y - imp[1], x - imp[0])
        ripple = self.scale['ripples']
        if depth > 0.:
            # Outgoing ripples from the impact (retarded source amplitude), crater and chop.
            source = .0009 * ripple * np.sqrt(self._rate(time - d / .2) / FULL_FLOW)
            source = np.minimum(source, .0014)
            wobble = .6 * np.sin(3. * ang + 2.1 * time) + .4 * np.sin(5. * ang - 1.3 * time)
            k1, k2 = 2. * math.pi / .024, 2. * math.pi / .015
            h += depth * source * (np.sin(k1 * d - 58. * time + wobble) + .5 * np.sin(k2 * d - 85. * time + 1.7 + wobble)) \
                * np.exp(-d / .05) / np.sqrt(1. + d / .008)
            now = float(self._rate(time))
            crater = min(.0022 * ripple * math.sqrt(now / FULL_FLOW), .0035, .7 * fill)
            crater *= 1. + .2 * math.sin(2. * math.pi * 9. * time) + .15 * math.sin(2. * math.pi * 14.3 * time + 1.)
            sigma = .004 + math.sqrt(max(now, 0.) / (math.pi * 1.5))
            h += -crater * np.exp(-(d / sigma) ** 2) + .45 * crater * np.exp(-((d - 2. * sigma) / (.8 * sigma)) ** 2)
            chop = .00035 * ripple * math.sqrt(now / FULL_FLOW) * np.exp(-(d / .02) ** 2)
            waves = sum(np.sin(2. * math.pi / (.006 + .001 * n) * (x * math.cos(a) + y * math.sin(a))
                               - (40. + 9. * n) * time + self.phases[20 + n]) for n, a in enumerate(self.chop_dirs))
            h += chop * waves / 2.
            # Slosh after each stop: the first antisymmetric mode, decaying.
            k = 1.841 / self.fill_r
            omega = math.sqrt(G * k * math.tanh(k * max(fill, .001)))
            for t_stop, heading in self.stops:
                if time > t_stop:
                    s = time - t_stop
                    h += .001 * ripple * depth * math.exp(-s / .9) * (rr / self.fill_r) * np.cos(tt - heading) \
                        * math.cos(omega * s)
        h = np.clip(h, -max(fill - .0003, 0.), self.rim - .002 - mean)
        return mean, h, fill

    def droplets(self, time: float):
        """Per pool slot: visible flag, world position, orientation [w, x, y, z] and scale (stretched along motion)."""
        n = self.N_DROPS
        visible = np.zeros(n, bool)
        pos = np.zeros((n, 3))
        quat = np.tile([1., 0., 0., 0.], (n, 1))
        scale = np.full((n, 3), 1.e-4)
        if not len(self.drop_t):
            return visible, pos, quat, scale
        age = time - self.drop_t
        live = np.nonzero((age >= 0.) & (age < self.drop_life))[0]
        if not len(live):
            return visible, pos, quat, scale
        a = age[live][:, None]
        p = self.drop_p[live] + self.drop_v[live] * a + .5 * GRAVITY * a * a
        v = self.drop_v[live] + GRAVITY * a
        c, r = self.cup_frame(time)
        local = (p - c) @ r
        limit = self.cup_r - self.drop_r[live] - .0003
        rad = np.hypot(local[:, 0], local[:, 1])
        squeeze = np.where(rad > limit, limit / np.maximum(rad, 1.e-9), 1.)
        local[:, :2] *= squeeze[:, None]
        p = c + local @ r.T
        slots = live % n            # newer droplets win a shared slot
        visible[slots] = True
        pos[slots] = p
        quat[slots] = quat_z_to(v)
        stretch = 1. + .15 * np.minimum(np.linalg.norm(v, axis=1) / .5, 1.5)
        scale[slots] = np.c_[self.drop_r[live], self.drop_r[live], self.drop_r[live] * stretch]
        return visible, pos, quat, scale

    def bubbles(self, time: float):
        """Per pool slot: visible flag, world position and radius of entrained bubbles and foam."""
        n = self.N_BUBBLES
        visible = np.zeros(n, bool)
        pos = np.zeros((n, 3))
        radius = np.full(n, 1.e-4)
        b = self.bub
        if not len(b['t']):
            return visible, pos, radius
        age = time - b['t']
        live = np.nonzero((age >= 0.) & (age < b['life']))[0]
        if not len(live):
            return visible, pos, radius
        a = age[live]
        dive, depth0, rise = b['dive'][live], b['depth'][live], b['rise'][live]
        diving = a < dive
        depth = np.where(diving, depth0 * (1. - (1. - a / np.maximum(dive, 1.e-6)) ** 2),
                         depth0 - rise * (a - dive))
        r_b = b['r'][live]
        depth = np.where(depth <= 0., -.35 * r_b, depth)
        fill = float(self.fill_at(time))
        depth = np.minimum(depth, fill - r_b - .0004)
        heading = b['heading'][live]
        drift = b['drift'][live] * a
        xy = b['xy'][live] + drift[:, None] * np.c_[np.cos(heading), np.sin(heading)]
        xy += .0006 * np.sin(2. * math.pi * 5. * a + b['phase'][live])[:, None] * np.c_[-np.sin(heading), np.cos(heading)]
        rad = np.hypot(xy[:, 0], xy[:, 1])
        limit = self.cup_r - r_b - .0004
        xy *= np.where(rad > limit, limit / np.maximum(rad, 1.e-9), 1.)[:, None]
        local = np.c_[xy, self.floor + fill - depth]
        c, r = self.cup_frame(time)
        slots = live % n
        visible[slots] = True
        pos[slots] = c + local @ r.T
        radius[slots] = r_b
        return visible, pos, radius
