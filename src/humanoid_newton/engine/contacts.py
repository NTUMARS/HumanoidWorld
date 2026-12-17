"""Immutable Task contacts read from the native manager-owned contact buffer."""
from dataclasses import dataclass
import math
import operator


@dataclass(frozen=True)
class ContactPair:
    shape_a: int
    shape_b: int
    body_a: int
    body_b: int


@dataclass(frozen=True)
class ContactSnapshot:
    step_id: int
    pairs: tuple[ContactPair, ...]
    overflow: int = 0
    spatial_forces_native: tuple[tuple[float, ...], ...] | None = None
    points_a_local_m: tuple[tuple[float, ...], ...] | None = None
    points_b_local_m: tuple[tuple[float, ...], ...] | None = None
    normals_world: tuple[tuple[float, ...], ...] | None = None
    friction_coefficients: tuple[float, ...] | None = None
    surface_points_a_local_m: tuple[tuple[float, ...], ...] | None = None
    surface_points_b_local_m: tuple[tuple[float, ...], ...] | None = None

    def support_points(self, body, poses_xyzw, other_shapes):
        """Measured points, inward normals, friction and forces on one body.

        Newton reports force on shape A and an A-to-B normal. Points are in
        each body's local frame. Only applied compressive contacts participate.
        """
        import numpy as np
        from scipy.spatial.transform import Rotation
        if any(value is None for value in (self.surface_points_a_local_m, self.surface_points_b_local_m,
                                           self.normals_world, self.friction_coefficients)):
            return ()

        def world_point(owner, local):
            if owner < 0:
                return np.asarray(local)
            pose = np.asarray(poses_xyzw[owner], float)
            return pose[:3]+Rotation.from_quat(pose[3:]).apply(local)

        rows = []
        for i, pair in self.force_bearing_pairs():
            if pair.body_a == body and pair.shape_b in other_shapes:
                sign = 1.
            elif pair.body_b == body and pair.shape_a in other_shapes:
                sign = -1.
            else:
                continue
            force = sign*np.asarray(self.spatial_forces_native[i][:3])
            normal = -sign*np.asarray(self.normals_world[i])
            normal /= np.linalg.norm(normal)
            if force@normal <= 0.:
                continue
            point = .5*(world_point(pair.body_a, self.surface_points_a_local_m[i])+
                        world_point(pair.body_b, self.surface_points_b_local_m[i]))
            rows.append((point, normal,
                         self.friction_coefficients[i], force))
        return tuple(rows)

    def force_bearing_pairs(self) -> tuple[tuple[int, ContactPair], ...]:
        """Indexed rows with nonzero applied linear force; raw proximity rows remain intact.

        A native contact-buffer row can have zero force. It is not evidence of
        load transfer or support. No arbitrary force threshold is introduced.
        """
        if self.spatial_forces_native is None:
            raise ValueError('Applied contact forces are required to identify force-bearing pairs')
        return tuple((i, pair) for i, pair in enumerate(self.pairs)
                     if any(value != 0. for value in self.spatial_forces_native[i][:3]))

    @classmethod
    def from_arrays(cls, step_id, shape_a, shape_b, shape_body, body_count,
                    overflow=0, forces=None, points0=None, points1=None, normals=None, friction=None,
                    surface0=None, surface1=None):
        if step_id < 0 or overflow:
            raise ValueError(f'Invalid contact step/status: step={step_id}, overflow={overflow}')
        if len(shape_a) != len(shape_b):
            raise ValueError('Contact shape arrays have different lengths')
        if (points0 is None) != (points1 is None):
            raise ValueError('Both native contact point arrays are required together')

        def finite_rows(value, width, name):
            if value is None:
                return None
            try:
                rows = tuple(tuple(float(item) for item in row) for row in value)
            except (TypeError, ValueError) as error:
                raise ValueError(f'Invalid active {name}') from error
            if (len(rows) != len(shape_a) or any(len(row) != width
                    or any(not math.isfinite(item) for item in row) for row in rows)):
                raise ValueError(f'Nonfinite or mismatched active {name}')
            return rows

        forces = finite_rows(forces, 6, 'contact forces')
        points0 = finite_rows(points0, 3, 'contact points0')
        points1 = finite_rows(points1, 3, 'contact points1')
        normals = finite_rows(normals, 3, 'contact normals')
        surface0 = finite_rows(surface0, 3, 'surface points0')
        surface1 = finite_rows(surface1, 3, 'surface points1')
        if friction is not None:
            friction = tuple(float(v) for v in friction)
            if len(friction) != len(shape_a) or any(not math.isfinite(v) or v < 0. for v in friction):
                raise ValueError('Nonfinite or mismatched contact friction')
        pairs = []
        for a, b in zip(shape_a, shape_b):
            a, b = operator.index(a), operator.index(b)
            if not (0 <= a < len(shape_body) and 0 <= b < len(shape_body)):
                raise ValueError(f'Contact shape index out of bounds: {a}, {b}')
            ba, bb = operator.index(shape_body[a]), operator.index(shape_body[b])
            # Newton uses -1 for an explicitly world-owned static shape.
            if not (-1 <= ba < body_count and -1 <= bb < body_count):
                raise ValueError(f'Contact shape has no valid body: {ba}, {bb}')
            pairs.append(ContactPair(a, b, ba, bb))
        return cls(step_id, tuple(pairs), int(overflow), forces, points0, points1, normals, friction, surface0, surface1)


class NewtonContactReader:
    """Call capture once after an action; use monotonic IDs across resets too."""
    def __init__(self, manager):
        self.manager = manager
        self.sensor_key = manager.add_contact_sensor(body_names_expr='.*')
        self.shape_body = manager.get_model().shape_body.numpy().copy()
        self.body_count = manager.get_model().body_count
        model = manager.get_model()
        self.shape_mu = model.shape_material_mu.numpy().copy()
        self.shape_margin = model.shape_margin.numpy().copy()
        priority = getattr(getattr(model, 'mujoco', None), 'geom_priority', None)
        self.shape_priority = None if priority is None else priority.numpy().copy()
        self.step_id = -1

    def _advance(self, step_id):
        if step_id <= self.step_id:
            raise ValueError(f'Contact step must advance beyond {self.step_id}: {step_id}')
        self.step_id = step_id

    def capture(self, step_id):
        import numpy as np
        status = self.manager.status_snapshot()
        if status['use_mujoco_cpu'] or status['overflow']:
            raise RuntimeError(f'Invalid contact solver status: {status}')
        contacts = self.manager.get_contacts()
        if contacts is None:
            raise RuntimeError('Native manager has no contact buffer')
        count = int(contacts.rigid_contact_count.numpy()[0])
        if not 0 <= count <= contacts.rigid_contact_shape0.shape[0]:
            raise ValueError(f'Native contact count out of bounds: {count}')
        # Copy only the active rows to the host: the buffers are sized for the scene's contact capacity, and copying
        # them whole every step dominated debug control loops.
        active = {}
        for name in ('rigid_contact_shape0', 'rigid_contact_shape1', 'rigid_contact_point0', 'rigid_contact_point1',
                     'rigid_contact_normal', 'rigid_contact_force', 'force'):
            value = getattr(contacts, name)
            active[name] = None if value is None else value[:count].numpy()
        for name in ('rigid_contact_point0', 'rigid_contact_point1', 'rigid_contact_normal',
                     'rigid_contact_force', 'force'):
            if active[name] is not None and not np.isfinite(active[name]).all():
                raise ValueError(f'Nonfinite active contact field: {name}')
        if contacts.force is None:
            raise RuntimeError('Catch-all native sensor did not enable contact force output')
        # Newton 1.5.1 MuJoCo contact_params: higher-priority material wins;
        # equal priority uses max friction. A positive per-contact scale applies
        # to sliding friction. This reads plant properties; it never changes them.
        from newton._src.solvers.mujoco.constants import MJ_MINMU
        a, b = active['rigid_contact_shape0'], active['rigid_contact_shape1']
        mu = np.maximum(self.shape_mu[a], self.shape_mu[b])
        if self.shape_priority is not None:
            pa, pb = self.shape_priority[a], self.shape_priority[b]
            mu = np.where(pa > pb, self.shape_mu[a], np.where(pb > pa, self.shape_mu[b], mu))
        mu = np.maximum(mu, MJ_MINMU)
        scale = getattr(contacts, 'rigid_contact_friction', None)
        if scale is not None:
            scale = scale[:count].numpy()
            mu *= np.where(scale > 0., scale, 1.)
        surfaces = []
        for side, shapes in ((0, a), (1, b)):
            margin = getattr(contacts, f'rigid_contact_margin{side}')[:count].numpy()
            offset = getattr(contacts, f'rigid_contact_offset{side}')[:count].numpy()
            ratio = np.divide(margin-self.shape_margin[shapes], margin,
                              out=np.zeros_like(margin), where=margin != 0.)
            surfaces.append(active[f'rigid_contact_point{side}']+offset*ratio[:, None])
        snapshot = ContactSnapshot.from_arrays(
            step_id, active['rigid_contact_shape0'], active['rigid_contact_shape1'],
            self.shape_body, self.body_count, forces=active['force'],
            points0=active['rigid_contact_point0'], points1=active['rigid_contact_point1'],
            normals=active['rigid_contact_normal'], friction=mu, surface0=surfaces[0], surface1=surfaces[1])
        self._advance(step_id)
        return snapshot

    def reset(self, step_id):
        contacts = self.manager.get_contacts()
        if contacts is None:
            raise RuntimeError('Cannot reset missing native contacts')
        contacts.clear()
        contacts.rigid_contact_force.zero_()
        if contacts.force is not None:
            contacts.force.zero_()
        return self.capture(step_id)
