"""A12 scene contact force limit. Newton forces and normals are in world coordinates."""

import math

RULE = 'a12_scene_normal_sum_v1'
LIMIT_N = 100.0
CHECK = 'scene_force_within_limit'


def scene_load(env):
    """Sum compressive magnitudes, including multiple bodies on one mesh tile."""
    c = env.contacts
    loads = []
    for i, pair in enumerate(c.pairs):
        if pair.body_a == -1:
            body, shape, pt = pair.body_b, pair.shape_a, c.points_a_local_m[i]
        elif pair.body_b == -1:
            body, shape, pt = pair.body_a, pair.shape_b, c.points_b_local_m[i]
        else:
            continue
        if body != env.parcel and body not in env.robot_bodies:
            continue
        if body in env.feet and pt[2] < env.ground + 0.08:
            continue
        force = c.spatial_forces_native[i][:3]
        normal = c.normals_world[i]
        norm = math.hypot(*normal)
        if not (norm > 1e-8 and math.isfinite(norm)):
            raise ValueError('Missing A12 world contact normal')
        load = abs(math.fsum(f * n for f, n in zip(force, normal, strict=True))) / norm
        if not math.isfinite(load):
            raise ValueError('Nonfinite A12 normal load')
        loads.append((env.scene.model.shape_label[shape], env.scene.labels[body].rsplit('/', 1)[-1], load))
    if not loads:
        raise ValueError('A12 scene collision has no matching physical contact')
    return loads


class SceneImpact:
    def __init__(self):
        self.ticks = 0
        self.samples = []
        self.peak = 0.0
        self.peak_at = None
        self.hit = None
        self.contact = {}

    def observe(self, env):
        self.ticks += 1
        if not env.period_reading['scene_contact_shapes']:
            return
        now = float(env.scene.sim_time_s)
        loads = scene_load(env)
        total = math.fsum(row[2] for row in loads)
        self.samples.append([now, total])
        if self.peak_at is None or total > self.peak:
            self.peak, self.peak_at = total, now
        if total > LIMIT_N and self.hit is None:
            self.hit = now
            for index, (shape, body, force) in enumerate(loads):
                self.contact[str(index)] = dict(shape=shape, body=body, normal_force_n=force)
        # The native on_period terminates on this latch. Never clear a prior overload.
        env.first_scene_contact = self.hit
        env.first_scene_contact_detail = self.contact

    def report(self):
        return dict(
            rule=RULE,
            limit_n=LIMIT_N,
            physics_ticks=self.ticks,
            contact_samples_s_n=list(self.samples),
            peak_normal_force_n=self.peak,
            peak_at_s=self.peak_at,
            first_exceedance_s=self.hit,
            contact=self.contact,
        )


def within_limit(m):
    samples = m['contact_samples_s_n']
    if (
        m['rule'] != RULE
        or m['limit_n'] != LIMIT_N
        or not 0 < m['physics_ticks']
        or len(samples) > m['physics_ticks']
    ):
        raise ValueError('Wrong A12 force rule or missing physics samples')
    last = -1.0
    hit = None
    for t, n in samples:
        if not (math.isfinite(t) and t > last and math.isfinite(n) and n >= 0):
            raise ValueError('Invalid A12 force trace')
        last = t
        if n > LIMIT_N and hit is None:
            hit = t
    peak_t, peak = max(samples, key=lambda x: x[1], default=(None, 0.0))
    if (
        peak != m['peak_normal_force_n']
        or peak_t != m['peak_at_s']
        or hit != m['first_exceedance_s']
        or bool(m['contact']) != (hit is not None)
    ):
        raise ValueError('Inconsistent A12 force evidence')
    return hit is None
