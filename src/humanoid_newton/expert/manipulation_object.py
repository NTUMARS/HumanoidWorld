"""Measured rigid-box or native free-volume manipulation geometry and contact evidence.

The soft frame is a least-squares fit for planning/angle reporting, never a rigid
constraint. Enclosure uses the current particle envelope; support/hand evidence
uses the native VBD final-iterate contact law, not collision candidates.
"""
import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation


def fit_frame(rest, points, reference_rotation):
    rest, points = np.asarray(rest, float), np.asarray(points, float)
    if rest.shape != points.shape or rest.ndim != 2 or rest.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError('Invalid measured soft-volume frame')
    center = points.mean(0)
    u, _, vt = np.linalg.svd((rest-rest.mean(0)).T@(points-center))
    correction = np.eye(3)
    correction[2, 2] = np.linalg.det(vt.T@u.T)
    rotation = vt.T@correction@u.T@reference_rotation
    return center, rotation, np.abs((points-center)@rotation).max(0)


def volume_screen(side, points_hand, *, open_only=False):
    """Conservative current convex envelope against official hand closure hulls.

    Open intersections prevent approach completion. Predicted opposite contacts
    only qualify geometry; actual contacts, stop, lift and retention remain separate.
    """
    from .box_pick import _hulls
    points = np.asarray(points_hand, float)
    envelope = ConvexHull(points).equations
    low, high, center = points.min(0), points.max(0), points.mean(0)
    contacts, open_hits = {}, set()
    for step in range(1 if open_only else 11):
        for digit, vertices, equations in _hulls(side, step/10):
            if np.any(vertices.min(0)>high) or np.any(vertices.max(0)<low):
                continue
            constraints = np.vstack((envelope, equations))
            result = linprog(np.zeros(3), A_ub=constraints[:, :3], b_ub=-constraints[:, 3],
                             bounds=[(None, None)]*3, method='highs')
            if result.success:
                if step == 0:
                    open_hits.add(digit)
                elif digit not in contacts:
                    contacts[digit] = dict(closure=step/10, point_hand_m=result.x.tolist())
        if 'thumb' in contacts and any(d in contacts for d in ('index', 'middle')):
            break
    thumb = contacts.get('thumb')
    opposing = bool(thumb and any(
        (np.asarray(thumb['point_hand_m'])-center)@(np.asarray(contacts[d]['point_hand_m'])-center)<0.
        for d in ('index', 'middle') if d in contacts))
    return dict(open_intersections=sorted(open_hits), predicted_contacts=contacts,
                opposing_prediction=opposing, geometry='current native-particle convex envelope')


class ManipulationObject:
    def __init__(self, env, label):
        self.env, self.label = env, label
        self.volume = next((v for v in getattr(env.scene.model, 'soft_volumes', ()) if v.name == label), None)
        self.soft = self.volume is not None
        if self.soft:
            from humanoid_newton.runtime.project_catalog import asset_metadata
            metadata = asset_metadata(self.volume.asset_id)
            instance = next(i for i in env.scene.definition['instances'] if i['name'] == label)
            basis = metadata['geometry'].get('manipulation_frame_rotation_deg', [0., 0., 0.])
            self.reference_rotation = (Rotation.from_euler('xyz', instance['rotation_deg'], degrees=True)
                                       * Rotation.from_euler('xyz', basis, degrees=True)).as_matrix()
            self.bodies = []
        else:
            from .grasp import object_bodies
            self.bodies = object_bodies(env, label)
        self._frame_step, self._contact_step = None, None

    def points(self):
        return self.env.scene.host('particle_q')[self.volume.start:self.volume.stop]

    def frame(self):
        if not self.soft:
            from .box_pick import measured_box
            return measured_box(self.env, self.label)
        step = self.env.scene.physics_step
        if self._frame_step != step:
            self._frame = fit_frame(self.volume.points, self.points(), self.reference_rotation)
            self._frame_step = step
        return self._frame

    def pose(self):
        center, rotation, _ = self.frame()
        return np.r_[center, Rotation.from_matrix(rotation).as_quat()]

    def screen(self, side, position, rotation, *, open_only=False):
        if self.soft:
            return volume_screen(side, (self.points()-position)@rotation, open_only=open_only)
        from .box_pick import finite_box_screen
        center, r, half = self.frame()
        return finite_box_screen(side, rotation.T@(center-position), rotation.T@r, half)

    def native_contacts(self):
        if not self.soft:
            return []
        step = self.env.scene.physics_step
        if self._contact_step != step:
            from humanoid_newton.engine.home_soft.soft_contact_diagnostics import contact_diagnostics
            diagnostic = contact_diagnostics(self.env.scene.manager._solver, all_contacts=True, active_only=True)
            v = self.volume
            self._contacts = [row for row in diagnostic['pairs'] if row['normal_force_n'] > 0.
                and any(v.start <= i < v.stop for i in row['particle_indices'] if i >= 0)]
            self._contact_step = step
        return self._contacts

    def contacts(self, side):
        if not self.soft:
            from .grasp import hand_contacts
            return hand_contacts(self.env, side, self.bodies)
        fingers, force = set(), {}
        for row in self.native_contacts():
            name = row['body'] or ''
            if not name.startswith(side+'_hand_'):
                continue
            digit = next((d for d in ('thumb', 'index', 'middle', 'ring', 'pinky')
                          if name.startswith(side+'_hand_'+d)), 'palm')
            force[digit] = force.get(digit, 0.)+row['normal_force_n']
            fingers.add(digit)
        return dict(thumb='thumb' in fingers, fingers=sorted(fingers & {'index', 'middle', 'ring', 'pinky'}),
                    palm='palm' in fingers, normal_force_by_digit_n=force,
                    scope='native VBD final soft destination iterate; positive normal force')

    def supported(self, table_label):
        if self.soft:
            return any(table_label in row['shape_label'].split('/') for row in self.native_contacts())
        table_bodies = {i for i, name in enumerate(self.env.scene.labels) if table_label in name.split('/')}
        return any((p.body_a in self.bodies and p.body_b in table_bodies)
                   or (p.body_b in self.bodies and p.body_a in table_bodies) for p in self.env.contacts.pairs)

    def bottom_gap(self, top, normal):
        if self.soft:
            return float(((self.points()-top)@normal).min()-self.volume.particle_radius_m)
        center, rotation, half = self.frame()
        return float(normal@(center-top)-np.abs(normal@rotation)@half)


class RigidShapeObject(ManipulationObject):
    """A measured single-collider grip region on a compound rigid object.

    The complete body retains its collision geometry and dynamics. Only grasp
    framing and contact evidence select the named region, e.g. a handle bar.
    Its oriented bounding box must be a suitable finite grasp approximation.
    """

    def __init__(self, env, label, shape_suffix, *, max_closure=1.):
        super().__init__(env, label)
        if self.soft:
            raise ValueError('A rigid shape target requires a rigid body')
        self.shape_suffix, self.max_closure = shape_suffix, max_closure
        model = env.scene.model
        owners = model.shape_body.numpy()
        self.shapes = [i for i, name in enumerate(model.shape_label)
                       if owners[i] in self.bodies and name.endswith('/'+shape_suffix)]
        if len(self.shapes) != 1:
            raise ValueError(f'Expected one rigid grasp shape: {label}/{shape_suffix}')
        self.approach_exclude = tuple(model.shape_label[i] for i in self.shapes)
        self.lift_exclude = tuple(name for i, name in enumerate(model.shape_label) if owners[i] in self.bodies)

    def frame(self):
        from .box_pick import measured_box
        return measured_box(self.env, self.label, shape_suffix=self.shape_suffix)

    def screen(self, side, position, rotation, *, open_only=False):
        from .box_pick import finite_box_screen
        center, r, half = self.frame()
        return finite_box_screen(side, rotation.T@(center-position), rotation.T@r, half,
                                 max_closure=self.max_closure)

    def contacts(self, side):
        from .grasp import hand_contacts
        return hand_contacts(self.env, side, self.bodies, loaded_only=True, shapes=self.shapes)


def manipulation_object(env, label):
    cache = getattr(env, '_manipulation_objects', None)
    if cache is None:
        cache = env._manipulation_objects = {}
    if label not in cache:
        cache[label] = ManipulationObject(env, label)
    return cache[label]
