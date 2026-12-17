"""INSPIRE thumb-index web frame computed from the official RH56DFX collision geometry.

Every grasp opens the fingers and rotates the thumb fully into opposition before
the approach, and the grasp is planned with the thumb-index web as its reference: the object's grasp axis lies on the
centre of the thumb-index window, never near its edge. This module derives that window from the robot MJCF
(``inspire_controller_mjcf``, the official INSPIRE-ROBOTS URDF rebuilt by ``evaluation/runners/inspire_official_mjcf.py``):
the convex collision hulls of one hand are posed at the given thumb rotation by MuJoCo forward kinematics (coupled
joints through the model's joint equalities) and expressed in that hand's ``hand_base_link`` frame. Nothing here is a
hand-tuned offset.

Frames (per side, all in ``<side>_hand_base_link`` coordinates):

- window axis ``w``: the mean flexion axis of the four fingers (the object axis of a wrap lies along it), signed
  towards the thumb along the object axis;
- approach ``a`` (``x`` of the web frame): the bisector of the open thumb and index finger lines (thumb rotation pivot
  to thumb tip, index joint to index tip) projected onto the plane normal to ``w``. It points out of the web through
  the opening between the thumb tip and the index tip: the hand moves along ``+a`` during the approach, so relative to
  the hand the object moves along ``-a``, into the web towards the palm;
- web frame axes: ``x = a``, ``y = w`` (towards the thumb), ``z = x × y``. The left hand mirrors the right one, so ``z``
  points to the back of the right hand and to the palm side of the left hand; ``palm_normal_h`` gives the palm side
  of either hand explicitly.

The window for a round object of radius ``r`` (a cylinder whose axis is along ``w``; a long object such as a bottle or
a handle bar crosses the whole hand, so the hulls are projected along ``w``) is the set of axis positions that are

1. inside the thumb-index V (thumb pivot, thumb tip, index tip, index joint),
2. reached without contact while the open hand slides along ``+a`` (the object comes in from beyond the opening and
   touches no hull of the open hand, palm and finger roots included), and
3. enclosed when the hand closes: at the selected closing geometry (by default the INSPIRE limits: thumb bend
   0.523 rad, fingers 1.344 rad) the thumb and
   at least three fingers reach ``closure_depth_m`` into the object, so closure meets it before the limits.

The web frame origin is the window's inner centre (the point farthest from the window's edge, ``window_margin_m``
from it) on the plane through the middle of the thumb's and the index finger's overlap along ``w``. With a slide
along the fingers (``window(r, slide_direction_h=(0, 1, 0))``) a 40 mm round bar's window is x_h -60.5..-43.4 mm,
y_h 86.4..130.1 mm, centre (-52.0, 108.2) mm. The slide along the web bisector
(35 deg from the fingers towards the palm side at full thumb rotation) passes about twice as many axis positions (4567
against 2143 cells for that bar): the object enters through the widest part of the opening, not past the fingertips.
Limits: static geometry only (no dynamics, friction or self-locking); closure is evaluated at the joint limits, not
along the closing sweep; the projection treats the object as long enough to span the hand.

For a short finite block, ``pinch_center`` instead uses the first closing aperture matching its projected width
between the thumb distal and index/middle intermediate hulls. Their midpoint average is an object-size-dependent
TCP candidate. It does not use the fully curled empty-hand centre; finite-box screening and measured physical
enclosure/retention remain necessary.

MuJoCo (CPU) loads in ``inspire_web``; the results are cached per side and thumb rotation.
"""
from dataclasses import dataclass, field
from functools import lru_cache
import math

import numpy as np

from humanoid_newton.env.robot import INSPIRE_RANGES_RAD

SIDES = ('left', 'right')
FINGERS = ('index', 'middle', 'ring', 'pinky')
# Thumb rotation fully into opposition: the vendor joint limit, reached by the INSPIRE thumb_rotation command 0
# (1.310384 rad = 75.1 deg).
THUMB_OPPOSED_RAD = INSPIRE_RANGES_RAD[5][1]
THUMB_BEND_CLOSED_RAD = INSPIRE_RANGES_RAD[4][1]  # 0.523477 rad
FINGER_CLOSED_RAD = INSPIRE_RANGES_RAD[0][1]  # 1.344277 rad
# INSPIRE command (env.robot.INSPIRE_ORDER, 1 = open) for the grasp preshape: fingers and thumb bend open, thumb rotated
# fully into opposition.
OPEN_THUMB_OPPOSED = np.array([1., 1., 1., 1., 1., 0.])
GRID_M = .0005  # raster of the projected hulls; distances are good to about half a cell
BORDER_M = .08  # raster margin around the hand (more than the largest object radius the web fits)
CLOSURE_DEPTH_M = .002  # how far the closed thumb and fingers must reach into the object to count as enclosing it
MIN_CLOSING_FINGERS = 3


def _unit(v) -> np.ndarray:
    v = np.asarray(v, float)
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        raise ValueError('zero-length direction')
    return v/n


def _side(side: str) -> str:
    if side not in SIDES:
        raise ValueError(f'side must be left or right: {side!r}')
    return side


# ---------------------------------------------------------------------------------------------------------------------
# hand geometry (MuJoCo)


@lru_cache(maxsize=1)
def _model():
    import mujoco
    from humanoid_newton.runtime.project_catalog import asset_file
    path = asset_file('robot:g1', 'inspire_controller_mjcf')
    return mujoco.MjModel.from_xml_path(str(path)), str(path)


def _digit(body_name: str) -> str:
    for name in ('thumb', *FINGERS):
        if f'_hand_{name}' in body_name:
            return name
    return 'palm'


def hand_mesh_hulls(model):
    """Complete canonical hand mesh bounds, in each owning body frame.

    These are read-only
    visibility bounds, not new collision or display geometry. Occlusion still
    requires rendered review.
    """
    import mujoco
    from scipy.spatial import ConvexHull
    from scipy.spatial.transform import Rotation
    points = {side: [] for side in SIDES}
    for gi in range(model.ngeom):
        name = model.body(int(model.geom_bodyid[gi])).name
        side = next((s for s in points if name.startswith(s+'_hand_')),None)
        if side is None or model.geom_type[gi]!=mujoco.mjtGeom.mjGEOM_MESH:
            continue
        mesh = int(model.geom_dataid[gi]); first = int(model.mesh_vertadr[mesh])
        vertices = np.asarray(model.mesh_vert[first:first+int(model.mesh_vertnum[mesh])],float)
        vertices = vertices[ConvexHull(vertices).vertices]
        rotation = Rotation.from_quat(model.geom_quat[gi][[1,2,3,0]])
        points[side].append((name,rotation.apply(vertices)+model.geom_pos[gi]))
    return points


def hand_geometry(side: str, thumb_rotation_rad: float, thumb_bend_rad: float = 0., fingers_rad: float = 0.,
                  *, finger_positions=None) -> dict:
    """Collision hull vertices of one INSPIRE hand in its ``hand_base_link`` frame at the given joint angles (rad,
    0 = open), grouped per geom, plus the joint axes and anchors in that frame.

    Returns dict(geoms=[(digit, body, vertices (n, 3))], axes={joint: axis (3,)}, anchors={joint: point (3,)},
    joints={joint: angle}, mjcf=path). ``joints`` includes canonical leaders and
    coupled followers for CPU FK replay. ``digit`` is thumb, index, middle,
    ring, pinky or palm (the hand base: palm, wrist cylinder)."""
    import mujoco
    side = _side(side)
    model, path = _model()
    data = mujoco.MjData(model)
    data.qpos[:] = model.qpos0
    values = {f'{side}_hand_thumb_yaw_joint': thumb_rotation_rad, f'{side}_hand_thumb_pitch_joint': thumb_bend_rad,
              **{f'{side}_hand_{f}_joint': (fingers_rad if finger_positions is None else finger_positions[f])
                 for f in FINGERS}}
    for name, value in values.items():
        data.qpos[model.joint(name).qposadr[0]] = value
    for e in range(model.neq):  # coupled joints follow the model's joint equalities (polynomial in the leader)
        if model.eq_type[e] != mujoco.mjtEq.mjEQ_JOINT or model.eq_obj2id[e] < 0:
            continue
        follower, leader = model.eq_obj1id[e], model.eq_obj2id[e]
        if model.joint(follower).name.startswith(f'{side}_hand'):
            q = data.qpos[model.jnt_qposadr[leader]]
            data.qpos[model.jnt_qposadr[follower]] = sum(c*q**k for k, c in enumerate(model.eq_data[e, :5]))
    mujoco.mj_kinematics(model, data)
    base = model.body(f'{side}_hand_base_link').id
    r0, p0 = data.xmat[base].reshape(3, 3), data.xpos[base].copy()
    geoms = []
    for g in range(model.ngeom):
        body = model.body(model.geom_bodyid[g]).name
        if not body.startswith(f'{side}_hand') or not (model.geom_contype[g] or model.geom_conaffinity[g]):
            continue
        if model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            raise ValueError(f'unexpected non-mesh INSPIRE collision geom on {body}')
        k = model.geom_dataid[g]
        v = model.mesh_vert[model.mesh_vertadr[k]:model.mesh_vertadr[k] + model.mesh_vertnum[k]]
        world = v @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g]
        geoms.append((_digit(body), body, (world - p0) @ r0))
    axes, anchors = {}, {}
    for j in range(model.njnt):
        name = model.joint(j).name
        if name.startswith(f'{side}_hand'):
            axes[name] = r0.T @ data.xaxis[j]
            anchors[name] = r0.T @ (data.xanchor[j] - p0)
    joints = {model.joint(j).name: float(data.qpos[model.jnt_qposadr[j]]) for j in range(model.njnt)
              if model.joint(j).name.startswith(f'{side}_hand')}
    return dict(geoms=geoms, axes=axes, anchors=anchors, joints=joints, mjcf=path)


def pinch_center(side, box_rotation_h, half):
    """Object-size-dependent pinch TCP between thumb distal and index/middle intermediate collision hulls.

    Find the first closing-branch aperture matching the box's projected width for each opposed pair, then average
    their midpoints. A fully curled empty hand is not the same aperture as a hand holding a finite block.
    This is a static candidate, not evidence of enclosure or contact; callers still screen the finite box and
    verify the measured hand, stop and retained physical contacts.
    """
    from scipy.optimize import LinearConstraint, brentq, minimize
    from scipy.spatial import ConvexHull
    side = _side(side)
    rotation, half = np.asarray(box_rotation_h, float), np.asarray(half, float)
    rows = []
    for finger in ('index', 'middle'):
        def aperture(closure):
            geometry = hand_geometry(side, THUMB_OPPOSED_RAD, closure*THUMB_BEND_CLOSED_RAD,
                                     closure*FINGER_CLOSED_RAD)
            vertices = {name: np.vstack([v for _, body, v in geometry['geoms'] if body == name])
                        for name in (f'{side}_hand_thumb_distal', f'{side}_hand_{finger}_intermediate')}
            thumb, digit = vertices.values()
            a, b = ConvexHull(thumb).equations, ConvexHull(digit).equations
            matrix = np.vstack((np.c_[a[:, :3], np.zeros((len(a), 3))],
                                np.c_[np.zeros((len(b), 3)), b[:, :3]]))
            result = minimize(lambda x: .5*np.sum((x[:3]-x[3:])**2),
                np.r_[thumb.mean(0), digit.mean(0)], jac=lambda x: np.r_[x[:3]-x[3:], x[3:]-x[:3]],
                constraints=LinearConstraint(matrix, -np.inf, -np.r_[a[:, 3], b[:, 3]]),
                method='SLSQP', options={'ftol': 1e-14, 'maxiter': 300})
            if not result.success:
                raise ValueError(f'{side} {finger} pinch aperture did not converge: {result.message}')
            delta = result.x[3:]-result.x[:3]
            gap = float(np.linalg.norm(delta))
            width = float(2*np.sum(np.abs(rotation.T @ (delta/max(gap, 1e-12)))*half))
            return gap-width, result.x, gap, width
        previous, bracket = aperture(0.)[0], None
        if previous <= 0:
            raise ValueError('Box does not fit the open opposed-finger aperture')
        for closure in np.linspace(0., 1., 21)[1:]:
            value = aperture(closure)[0]
            if value <= 0 < previous:
                bracket = (closure-.05, closure)
                break
            previous = value
        if bracket is None:
            raise ValueError(f'No first-closing-branch {finger} aperture for this box')
        closure = brentq(lambda x: aperture(x)[0], *bracket, xtol=1e-6)
        _, witnesses, gap, width = aperture(closure)
        rows.append(dict(finger=finger, closure=float(closure), thumb_point_h=witnesses[:3],
                         finger_point_h=witnesses[3:], midpoint_h=(witnesses[:3]+witnesses[3:])/2,
                         gap_m=gap, projected_box_width_m=width))
    return dict(method='model_pinch', center_h=np.mean([row['midpoint_h'] for row in rows], axis=0),
                pairs=rows, model=hand_geometry(side, THUMB_OPPOSED_RAD)['mjcf'])


# ---------------------------------------------------------------------------------------------------------------------
# 2D raster of the projected hulls


def _hull_2d(points):
    """Counter-clockwise convex hull of 2D points (monotone chain)."""
    pts = sorted(set(map(tuple, np.round(points, 9))))
    if len(pts) < 3:
        return np.asarray(pts, float)

    def half(seq):
        out = []
        for p in seq:
            while len(out) >= 2 and ((out[-1][0] - out[-2][0])*(p[1] - out[-2][1])
                                     - (out[-1][1] - out[-2][1])*(p[0] - out[-2][0])) <= 0:
                out.pop()
            out.append(p)
        return out
    lower, upper = half(pts), half(reversed(pts))
    return np.asarray(lower[:-1] + upper[:-1], float)


class _Raster:
    """Axis-aligned grid over plane coordinates (s along the approach, t along the web normal)."""

    def __init__(self, lo, hi, cell=GRID_M):
        self.cell = cell
        self.lo = np.asarray(lo, float)
        self.shape = tuple(int(math.ceil((h - l)/cell)) + 1 for l, h in zip(self.lo, hi))
        self.s = self.lo[0] + cell*np.arange(self.shape[0])
        self.t = self.lo[1] + cell*np.arange(self.shape[1])

    def fill(self, polygons):
        """Boolean grid: cell centres inside any convex polygon (ccw)."""
        occupied = np.zeros(self.shape, bool)
        for poly in polygons:
            if len(poly) < 3:
                continue
            (s0, t0), (s1, t1) = poly.min(0), poly.max(0)
            i0, i1 = np.searchsorted(self.s, [s0, s1])
            j0, j1 = np.searchsorted(self.t, [t0, t1])
            if i1 <= i0 or j1 <= j0:
                continue
            gs, gt = np.meshgrid(self.s[i0:i1], self.t[j0:j1], indexing='ij')
            inside = np.ones(gs.shape, bool)
            for a, b in zip(poly, np.roll(poly, -1, 0)):
                inside &= (b[0] - a[0])*(gt - a[1]) - (b[1] - a[1])*(gs - a[0]) >= 0
            occupied[i0:i1, j0:j1] |= inside
        return occupied

    def distance(self, occupied):
        """Distance (m) from each cell centre to the nearest occupied region (0 inside), about half a cell low."""
        from scipy.ndimage import distance_transform_edt
        return np.maximum(distance_transform_edt(~occupied)*self.cell - self.cell/2, 0.)

    def point(self, i, j):
        return np.array([self.s[i], self.t[j]])


# ---------------------------------------------------------------------------------------------------------------------
# web geometry and frames


@dataclass(frozen=True)
class WebFrame:
    """The thumb-index web frame for one hand, thumb rotation and object radius.

    ``hand_from_web`` (4x4) maps web coordinates to ``hand_base_link`` coordinates: columns approach (x), window axis
    towards the thumb (y), their normal (z); translation = the window centre (the object axis point at the grasp).
    """
    side: str
    thumb_rotation_rad: float
    object_radius_m: float
    hand_from_web: np.ndarray
    window_margin_m: float  # distance from the origin to the window's edge (how far the axis may miss)
    window_depth_m: tuple  # window extent along the approach, relative to the origin (min, max)
    window_width_m: tuple  # window extent along the web normal, relative to the origin (min, max)
    window_cells: int
    hand_extent_along_axis_m: tuple  # open hand extent along the window axis relative to the origin (min, max)
    palm_normal_h: np.ndarray  # unit, hand frame: the side the palm faces
    fingers_h: np.ndarray  # unit, hand frame: mean open-finger direction (the forearm's line at a neutral wrist)
    open_hand_points_h: np.ndarray = field(repr=False)  # (n, 3) open-hand hull vertices (thumb rotated), hand frame
    closed_thumb_bend_rad: float = THUMB_BEND_CLOSED_RAD
    closed_fingers_rad: float = FINGER_CLOSED_RAD

    @property
    def origin_h(self) -> np.ndarray:
        return self.hand_from_web[:3, 3].copy()

    @property
    def rotation_h(self) -> np.ndarray:
        return self.hand_from_web[:3, :3].copy()

    @property
    def approach_h(self) -> np.ndarray:
        return self.hand_from_web[:3, 0].copy()

    @property
    def axis_h(self) -> np.ndarray:
        return self.hand_from_web[:3, 1].copy()

    @property
    def normal_h(self) -> np.ndarray:
        return self.hand_from_web[:3, 2].copy()

    def hand_pose(self, web_position, web_rotation):
        """World ``hand_base_link`` pose (position (3,), rotation matrix (3, 3)) that puts this web frame at the given
        world pose (web_rotation columns: approach, window axis towards the thumb, normal)."""
        r_web = np.asarray(web_rotation, float)
        r_hand = r_web @ self.rotation_h.T
        return np.asarray(web_position, float) - r_hand @ self.origin_h, r_hand


@dataclass(frozen=True)
class HandWeb:
    """Object-independent geometry of the open thumb-index web at one thumb rotation (hand frame, metres)."""
    side: str
    thumb_rotation_rad: float
    approach_h: np.ndarray
    axis_h: np.ndarray  # window axis, towards the thumb
    normal_h: np.ndarray
    axis_origin_m: float  # coordinate along axis_h of the thumb-index plane
    thumb_root_h: np.ndarray  # thumb rotation joint anchor
    thumb_tip_h: np.ndarray  # thumb hull vertex farthest from the pivot, seen down the window axis
    index_root_h: np.ndarray  # index joint anchor
    index_tip_h: np.ndarray
    tip_gap_m: float  # thumb tip to index tip, seen down the window axis
    thumb_index_angle_deg: float
    largest_object_diameter_m: float  # largest round object that fits between the open hulls inside the V
    largest_object_center_h: np.ndarray
    palm_normal_h: np.ndarray
    fingers_h: np.ndarray
    hand_extent_along_axis_m: tuple
    mjcf: str
    open_hand_points_h: np.ndarray = field(repr=False)
    _raster: object = field(repr=False, compare=False, default=None)
    _maps: dict = field(repr=False, compare=False, default=None)
    closed_thumb_bend_rad: float = THUMB_BEND_CLOSED_RAD
    closed_fingers_rad: float = FINGER_CLOSED_RAD

    def to_hand(self, st, axis_coordinate=None) -> np.ndarray:
        """Hand-frame point of plane coordinates (s along the approach, t along the normal)."""
        s, t = st
        w = self.axis_origin_m if axis_coordinate is None else axis_coordinate
        return s*self.approach_h + t*self.normal_h + w*self.axis_h

    def window(self, object_radius_m: float, *, closure_depth_m: float = CLOSURE_DEPTH_M,
               slide_direction_h=None) -> np.ndarray:
        """Boolean raster (``raster_points()`` coordinates) of the passing axis positions for a round object of this
        radius (see the module docstring). ``slide_direction_h``: the hand's direction of travel for the slide-in
        test, hand frame (default the approach; (0, 1, 0) slides along the fingers)."""
        r = float(object_radius_m)
        if not r > 0:
            raise ValueError('object_radius_m must be positive')
        maps = self._maps
        reach = r - closure_depth_m
        closing = sum((maps[f] <= reach).astype(int) for f in FINGERS)
        window = maps['region'] & (maps['open'] >= r) & (maps['thumb'] <= reach) & (closing >= MIN_CLOSING_FINGERS)
        if slide_direction_h is None:
            # Slide along +a: the object, ahead of the hand, passes every cell from the far raster edge down to its
            # place; the raster's s axis is the approach, so that is a reverse running minimum along axis 0.
            return window & (np.minimum.accumulate(maps['open'][::-1], axis=0)[::-1] >= r)
        from scipy.ndimage import map_coordinates
        d = np.asarray(slide_direction_h, float)
        d = _unit([d @ self.approach_h, d @ self.normal_h])
        raster = self._raster
        cells = np.argwhere(window).astype(float)
        clear = np.ones(len(cells), bool)
        for step in np.arange(1., float(np.hypot(*raster.shape)), 1.):  # one cell per step to beyond the raster
            # outside the raster the nearest edge cell is read: farther than BORDER_M from the hand, so clear
            clear &= map_coordinates(maps['open'], [cells[:, 0] + step*d[0], cells[:, 1] + step*d[1]],
                                     order=1, mode='nearest') >= r
        window[tuple(cells[~clear].astype(int).T)] = False
        return window

    def window_contains(self, object_radius_m: float, points_h, *, closure_depth_m: float = CLOSURE_DEPTH_M):
        """Whether hand-frame points (object axis positions, seen down the window axis) lie in this object's window."""
        window = self.window(object_radius_m, closure_depth_m=closure_depth_m)
        raster = self._raster
        pts = np.atleast_2d(np.asarray(points_h, float))
        i = np.round((pts @ self.approach_h - raster.lo[0])/raster.cell).astype(int)
        j = np.round((pts @ self.normal_h - raster.lo[1])/raster.cell).astype(int)
        valid = (i >= 0) & (i < raster.shape[0]) & (j >= 0) & (j < raster.shape[1])
        out = np.zeros(len(pts), bool)
        out[valid] = window[i[valid], j[valid]]
        return out

    def raster_points(self) -> np.ndarray:
        """(rows, cols, 3) hand-frame points of the raster cells on the thumb-index plane (``window`` coordinates)."""
        raster = self._raster
        s, t = np.meshgrid(raster.s, raster.t, indexing='ij')
        return (s[..., None]*self.approach_h + t[..., None]*self.normal_h + self.axis_origin_m*self.axis_h)

    def frame(self, object_radius_m: float, *, closure_depth_m: float = CLOSURE_DEPTH_M) -> WebFrame:
        """Web frame whose origin is the inner centre of the window for this object radius; ValueError when the
        object does not fit the web at this thumb rotation."""
        from scipy.ndimage import distance_transform_edt
        window = self.window(object_radius_m, closure_depth_m=closure_depth_m)
        raster = self._raster
        if not window.any():
            raise ValueError(f'no {self.side} INSPIRE web window for a {2e3*object_radius_m:.0f} mm round object at '
                             f'thumb rotation {math.degrees(self.thumb_rotation_rad):.1f} deg')
        inner = distance_transform_edt(np.pad(window, 1))[1:-1, 1:-1]
        i, j = np.unravel_index(int(np.argmax(inner)), inner.shape)
        centre = raster.point(i, j)
        cells = np.argwhere(window)
        s, t = raster.s[cells[:, 0]] - centre[0], raster.t[cells[:, 1]] - centre[1]
        transform = np.eye(4)
        transform[:3, :3] = np.column_stack((self.approach_h, self.axis_h, self.normal_h))
        transform[:3, 3] = self.to_hand(centre)
        lo, hi = self.hand_extent_along_axis_m
        return WebFrame(side=self.side, thumb_rotation_rad=self.thumb_rotation_rad,
                        object_radius_m=float(object_radius_m), hand_from_web=transform,
                        window_margin_m=float(inner[i, j]*raster.cell - raster.cell/2),
                        window_depth_m=(float(s.min()), float(s.max())),
                        window_width_m=(float(t.min()), float(t.max())),
                        window_cells=int(window.sum()), hand_extent_along_axis_m=(lo, hi),
                        palm_normal_h=self.palm_normal_h.copy(), fingers_h=self.fingers_h.copy(),
                        open_hand_points_h=self.open_hand_points_h,
                        closed_thumb_bend_rad=self.closed_thumb_bend_rad,
                        closed_fingers_rad=self.closed_fingers_rad)


def _farthest_in_plane(points, origin, axis):
    """The vertex farthest from ``origin`` in the plane normal to ``axis`` (a digit's tip seen down the axis)."""
    d = points - origin
    d = d - np.outer(d @ axis, axis)
    return points[int(np.argmax(np.linalg.norm(d, axis=1)))].copy()


@lru_cache(maxsize=32)
def _inspire_web(side: str, thumb_rotation_rad: float, closed_thumb_bend_rad: float,
                 closed_fingers_rad: float) -> HandWeb:
    open_hand = hand_geometry(side, thumb_rotation_rad)
    closed = hand_geometry(side, thumb_rotation_rad, closed_thumb_bend_rad, closed_fingers_rad)
    axes, anchors = open_hand['axes'], open_hand['anchors']
    # Window axis: mean finger flexion axis, signed towards the thumb.
    flex = [axes[f'{side}_hand_{f}_joint'] for f in FINGERS]
    w = _unit(sum(a*np.sign(a @ flex[0]) for a in flex))
    digits = {}
    for digit, _, pts in open_hand['geoms']:
        digits.setdefault(digit, []).append(pts)
    digits = {k: np.vstack(v) for k, v in digits.items()}
    fingers = np.vstack([digits[f] for f in FINGERS])
    finger_mid = (float((fingers @ w).min()) + float((fingers @ w).max()))/2
    if float((digits['thumb'] @ w).mean()) < finger_mid:
        w = -w

    def plane(v):
        v = np.asarray(v, float)
        return v - (v @ w)*w
    t_root = anchors[f'{side}_hand_thumb_yaw_joint']
    i_root = anchors[f'{side}_hand_index_joint']
    t_tip = _farthest_in_plane(digits['thumb'], t_root, w)
    i_tip = _farthest_in_plane(digits['index'], i_root, w)
    thumb_dir, index_dir = _unit(plane(t_tip - t_root)), _unit(plane(i_tip - i_root))
    approach = _unit(thumb_dir + index_dir)
    normal = np.cross(approach, w)
    # Thumb-index plane along the window axis: the middle of the thumb's and index finger's overlap (or of the thumb).
    t_lo, t_hi = float((digits['thumb'] @ w).min()), float((digits['thumb'] @ w).max())
    i_lo, i_hi = float((digits['index'] @ w).min()), float((digits['index'] @ w).max())
    lo, hi = max(t_lo, i_lo), min(t_hi, i_hi)
    axis_origin = (lo + hi)/2 if hi > lo else (t_lo + t_hi)/2
    all_open = np.vstack([p for _, _, p in open_hand['geoms']])
    extent = (float((all_open @ w).min()) - axis_origin, float((all_open @ w).max()) - axis_origin)

    def st(points):
        return np.column_stack((points @ approach, points @ normal))
    open_polys = [_hull_2d(st(p)) for _, _, p in open_hand['geoms']]
    closed_polys = {}
    for digit, _, p in closed['geoms']:
        closed_polys.setdefault(digit, []).append(_hull_2d(st(p)))
    every = np.vstack([*open_polys, *[q for v in closed_polys.values() for q in v]])
    raster = _Raster(every.min(0) - BORDER_M, every.max(0) + BORDER_M)
    region_pts = st(np.array([t_root, t_tip, i_tip, i_root]))
    maps = dict(open=raster.distance(raster.fill(open_polys)), region=raster.fill([_hull_2d(region_pts)]))
    for digit in ('thumb', *FINGERS):
        maps[digit] = raster.distance(raster.fill(closed_polys[digit]))
    clear = np.where(maps['region'], maps['open'], -1.)
    i, j = np.unravel_index(int(np.argmax(clear)), clear.shape)
    # Palm side: normal to the open fingers' mean direction in the web plane, on the side the fingers curl to.
    finger_dir = _unit(sum(_unit(plane(_farthest_in_plane(digits[f], anchors[f'{side}_hand_{f}_joint'], w)
                                       - anchors[f'{side}_hand_{f}_joint'])) for f in FINGERS))
    curl = np.vstack([p for d, _, p in closed['geoms'] if d in FINGERS]).mean(0) - fingers.mean(0)
    palm = np.cross(w, finger_dir)
    palm = palm*np.sign(palm @ curl)
    web = HandWeb(side=side, thumb_rotation_rad=float(thumb_rotation_rad), approach_h=approach, axis_h=w,
                  normal_h=normal, axis_origin_m=axis_origin, thumb_root_h=t_root, thumb_tip_h=t_tip,
                  index_root_h=i_root, index_tip_h=i_tip,
                  tip_gap_m=float(np.linalg.norm(plane(t_tip - i_tip))),
                  thumb_index_angle_deg=float(np.degrees(np.arccos(np.clip(thumb_dir @ index_dir, -1., 1.)))),
                  largest_object_diameter_m=float(2.*clear[i, j]), largest_object_center_h=None,
                  palm_normal_h=palm, fingers_h=finger_dir, hand_extent_along_axis_m=extent, mjcf=open_hand['mjcf'],
                  open_hand_points_h=all_open, _raster=raster, _maps=maps,
                  closed_thumb_bend_rad=closed_thumb_bend_rad, closed_fingers_rad=closed_fingers_rad)
    object.__setattr__(web, 'largest_object_center_h', web.to_hand(raster.point(i, j)))
    return web


def inspire_web(side: str = 'right', thumb_rotation_rad: float = THUMB_OPPOSED_RAD, *,
                closed_thumb_bend_rad: float = THUMB_BEND_CLOSED_RAD,
                closed_fingers_rad: float = FINGER_CLOSED_RAD) -> HandWeb:
    """Open web with enclosure predicted at the specified closing geometry.

    Defaults use the full-joint-range enclosure. Callers using a
    smaller hardware closure must pass its converted thumb/finger radians; this
    changes the geometric screen, never the actuator commands or joint limits.
    """
    rotation = float(thumb_rotation_rad)
    if not 0. <= rotation <= THUMB_OPPOSED_RAD + 1e-9:
        raise ValueError(f'thumb rotation {rotation} rad outside the INSPIRE range 0..{THUMB_OPPOSED_RAD}')
    thumb, fingers = float(closed_thumb_bend_rad), float(closed_fingers_rad)
    if not math.isfinite(thumb) or not 0. <= thumb <= THUMB_BEND_CLOSED_RAD+1e-9:
        raise ValueError('closed thumb bend outside the registered INSPIRE range')
    if not math.isfinite(fingers) or not 0. <= fingers <= FINGER_CLOSED_RAD+1e-9:
        raise ValueError('closed fingers outside the registered INSPIRE range')
    return _inspire_web(_side(side), round(rotation, 6), thumb, fingers)


@lru_cache(maxsize=2)
def palm_surface(side):
    """Frame, contact point and projected outline of the official INSPIRE palm pad.

    The vendor mesh is named ``inspire_plam``. Wrist cylinders and fingers are
    excluded. The thin mesh axis gives its actual surface normal; the web's
    finger-joint frame is not a flat-palm surface frame.
    """
    import mujoco
    from scipy.spatial import ConvexHull
    side = _side(side)
    model, _ = _model()
    data = mujoco.MjData(model)
    data.qpos[:] = model.qpos0
    mujoco.mj_kinematics(model, data)
    base = model.body(side+'_hand_base_link').id
    r0, p0 = data.xmat[base].reshape(3, 3), data.xpos[base]
    points = []
    for g in np.flatnonzero(model.geom_bodyid == base):
        if not (model.geom_contype[g] or model.geom_conaffinity[g]):
            continue
        mesh = int(model.geom_dataid[g])
        if int(model.geom_type[g]) != 7 or model.mesh(mesh).name != 'inspire_plam':
            continue
        start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
        world = model.mesh_vert[start:start+count] @ data.geom_xmat[g].reshape(3,3).T + data.geom_xpos[g]
        points.append((world-p0) @ r0)
    if not points:
        raise ValueError('Registered INSPIRE palm pad mesh missing for '+side)
    vertices = np.concatenate(points)
    centre = vertices.mean(axis=0)
    normal = np.linalg.svd(vertices-centre, full_matrices=False)[2][-1]
    web = inspire_web(side, 0.)
    if normal @ web.palm_normal_h < 0.:
        normal = -normal
    finger = _unit(web.fingers_h-normal*float(normal@web.fingers_h))
    tangent = np.column_stack((finger, np.cross(normal, finger)))
    point = centre + (float(np.max(vertices@normal))-float(centre@normal))*normal
    hull = ConvexHull(vertices@tangent)
    return dict(normal_h=normal, fingers_h=finger, point_h=point,
                tangent_h=tangent, outline_equations=hull.equations, vertices_h=vertices,
                front_halfspace_m=float((np.min(vertices@normal)+np.max(vertices@normal))/2))


def palm_surface_contains(side, point_h):
    """Whether a hand-base contact lies on the palmar half, rather than back or wrist."""
    pad = palm_surface(side)
    equations = pad['outline_equations']
    uv = np.asarray(point_h) @ pad['tangent_h']
    return bool(np.all(equations[:,:2]@uv+equations[:,2] <= 1e-8) and
                float(np.asarray(point_h)@pad['normal_h'])>=pad['front_halfspace_m']-1e-8)


@lru_cache(maxsize=64)
def _open_palmar_halfspace(side, body_name):
    """Registered palmar half of a hand link, in that link's own frame.

    Finger hinges carry this local frame with the physical finger. The caller
    controls whether the flat thumb may contribute as an auxiliary contact.
    Wrist links are excluded.
    """
    import mujoco
    side = _side(side)
    base_name = side+'_hand_base_link'
    if body_name == base_name:
        pad = palm_surface(side)
        return pad['normal_h'], pad['front_halfspace_m']
    if not any(body_name.startswith(side+'_hand_'+digit+'_')
               for digit in ('index','middle','ring','pinky','thumb')):
        return None
    model, _ = _model()
    try:
        body = model.body(body_name).id
    except KeyError:
        return None
    data = mujoco.MjData(model)
    data.qpos[:] = model.qpos0
    mujoco.mj_kinematics(model, data)
    body_r = data.xmat[body].reshape(3,3)
    base_r = data.xmat[model.body(base_name).id].reshape(3,3)
    normal = body_r.T @ base_r @ palm_surface(side)['normal_h']
    points = []
    for geom in np.flatnonzero(model.geom_bodyid == body):
        if not (model.geom_contype[geom] or model.geom_conaffinity[geom]):
            continue
        if int(model.geom_type[geom]) != 7:
            continue
        mesh = int(model.geom_dataid[geom])
        start,count = model.mesh_vertadr[mesh],model.mesh_vertnum[mesh]
        world = model.mesh_vert[start:start+count] @ data.geom_xmat[geom].reshape(3,3).T + data.geom_xpos[geom]
        points.append((world-data.xpos[body]) @ body_r)
    if not points:
        return None
    projection = np.concatenate(points) @ normal
    return normal, float((projection.min()+projection.max())/2)


@lru_cache(maxsize=2)
def _hand_base_collision_meshes(side):
    """Names of native collision shapes resolved from the registered MJCF.

    Newton enumerates colliders separately from visual geoms; the scene builder
    verifies their order against these authored collision geoms.
    """
    model,_ = _model()
    base = _side(side)+'_hand_base_link'
    body = model.body(base).id
    geoms = [g for g in np.flatnonzero(model.geom_bodyid==body)
             if model.geom_contype[g] or model.geom_conaffinity[g]]
    return {(model.geom(g).name or f'{base}_geom_{index}'):
            model.mesh(int(model.geom_dataid[g])).name
            for index,g in enumerate(geoms) if int(model.geom_type[g])==7}


def open_palmar_contact_contains(side, body_name, point_local_m, *, hand_side=False,
                                 collision_shape_label=None):
    """Classify a native hand contact as palmar rather than dorsal or wrist.

    Open finger pads may touch first and share the
    clasp with the hand's palmar side. This is a contact-region classifier,
    never evidence of enclosure, retention, or a natural measured wrist.
    The existing central-pad classifier remains available separately. Optional
    ``hand_side`` also recognizes palmar housing collision meshes (never the
    wrist cylinder) and the flat thumb pad. A caller must separately require
    primary palm/four-finger participation before counting auxiliary thumb load.
    """
    side = _side(side)
    if body_name == side+'_hand_base_link':
        if not hand_side or collision_shape_label is None:
            return palm_surface_contains(side, point_local_m)
        mesh = _hand_base_collision_meshes(side).get(collision_shape_label.rsplit('/',1)[-1])
        if mesh=='inspire_plam':
            return palm_surface_contains(side, point_local_m)
        if mesh is None or 'wrist' in mesh or 'hand_base_collision_' not in mesh:
            return False
        pad = palm_surface(side)
        return bool(np.asarray(point_local_m)@pad['normal_h']>=pad['front_halfspace_m']-1e-8)
    if body_name.startswith(side+'_hand_thumb_') and not hand_side:
        return False
    frame = _open_palmar_halfspace(side, body_name)
    return bool(frame is not None and
                np.asarray(point_local_m) @ frame[0] >= frame[1]-1e-8)


def palm_side_overlap(side, hand_to_wall, depth_m, height_m, half_depth_m, wall_height_m):
    """Whether the measured front pad projects onto a finite side wall.

    Coordinates match ``palm_side_support``. Test the whole convex front-pad
    projection, rather than requiring its centre to lie inside the wall or
    confusing overlapping bounding boxes with overlapping surfaces. This is
    an approach prerequisite, never evidence of loaded contact or retention.
    """
    from scipy.spatial import ConvexHull
    pad = palm_surface(side)
    vertices = pad['vertices_h']
    front = vertices @ pad['normal_h'] >= pad['front_halfspace_m']
    transform = np.asarray(hand_to_wall, float).reshape(3, 3)
    points = (vertices[front]-pad['point_h']) @ transform[1:].T + [depth_m, height_m]
    lo, hi = np.array([-half_depth_m, 0.]), np.array([half_depth_m, wall_height_m])
    if np.any(points.max(axis=0) < lo-1e-9) or np.any(points.min(axis=0) > hi+1e-9):
        return False
    hull = ConvexHull(points)
    axes = hull.equations[:, :2]
    projected = points[hull.vertices] @ axes.T
    rectangle_min = np.sum(np.where(axes >= 0., lo, hi)*axes, axis=1)
    rectangle_max = np.sum(np.where(axes >= 0., hi, lo)*axes, axis=1)
    return not bool(np.any(rectangle_min > projected.max(axis=0)+1e-9) or
                    np.any(rectangle_max < projected.min(axis=0)-1e-9))


@lru_cache(maxsize=64)
def palm_side_support(side, hand_to_wall, depth_m, height_m, half_depth_m, wall_height_m):
    """First pad contact on a finite side wall for the registered open hand.

    ``hand_to_wall`` maps hand vectors to inward-normal/forward/up coordinates.
    The nominal pad centre is at (0, depth_m, height_m). Return the actual
    supporting local point and its wall coordinates. Convex-face clipping,
    including edges crossing the wall bounds, avoids vertex-only estimates.
    This is static planning geometry, not evidence of native loaded contact.
    """
    from scipy.optimize import linprog
    transform = np.asarray(hand_to_wall, float).reshape(3, 3)
    pad = palm_surface(side)
    offset = np.array([0., depth_m, height_m])-transform@pad['point_h']

    def support(vertices, equations):
        world = vertices @ transform.T + offset
        if (world[:,1].min()>half_depth_m or world[:,1].max()<-half_depth_m or
                world[:,2].min()>wall_height_m or world[:,2].max()<0.):
            return None
        clip = np.array([transform[1],-transform[1],transform[2],-transform[2]])
        bounds = np.array([half_depth_m-offset[1],half_depth_m+offset[1],
                           wall_height_m-offset[2],offset[2]])
        result = linprog(-transform[0],
            A_ub=np.vstack((equations[:,:3],clip)),
            b_ub=np.r_[-equations[:,3],bounds],
            bounds=[(None,None)]*3,method='highs')
        return None if not result.success else (result.x,transform@result.x+offset)

    hulls = _palm_side_hulls(side)
    contact = support(*hulls[0])
    if contact is None:
        raise ValueError('Palm pad does not overlap the finite side wall')
    other = []
    for vertices, equations in hulls[1:]:
        candidate = support(vertices,equations)
        if candidate is not None:
            other.append(candidate[1][0])
    return dict(point_h=contact[0], point_wall=contact[1],
                front_facing=palm_surface_contains(side,contact[0]),
                clearance_m=None if not other else float(contact[1][0]-max(other)))


@lru_cache(maxsize=2)
def _palm_side_hulls(side):
    """Reuse immutable registered open-hand hulls across measured poses."""
    from scipy.spatial import ConvexHull
    pad = palm_surface(side)['vertices_h']
    vertices = [pad]
    for _, _, points in hand_geometry(side,0.)['geoms']:
        if points.shape != pad.shape or not np.allclose(points,pad,atol=1e-12):
            vertices.append(points)
    result = []
    for points in vertices:
        hull = ConvexHull(points)
        result.append((points[hull.vertices],hull.equations))
    return tuple(result)


def palm_rotation(side, palm_normal_world, fingers_world, *, thumb_rotation_rad=0., surface=False):
    """Hand-base rotation aligning the registered palm and open fingers in world.

    The mirrored official hands' palm/finger axes are not raw hand-base X/Y.
    Project the requested finger direction into the palm plane; the result is
    a proper rotation, with no change to the hand's geometry or thumb command.
    """
    web = inspire_web(side, thumb_rotation_rad)
    normal_h = _unit(palm_surface(side)['normal_h'] if surface else web.palm_normal_h)
    finger_h = _unit(web.fingers_h-normal_h*float(normal_h@web.fingers_h))
    normal_w = _unit(palm_normal_world)
    finger = np.asarray(fingers_world, float)
    finger_w = _unit(finger-normal_w*float(normal_w@finger))
    local = np.column_stack((normal_h,finger_h,np.cross(normal_h,finger_h)))
    world = np.column_stack((normal_w,finger_w,np.cross(normal_w,finger_w)))
    return world@local.T


@lru_cache(maxsize=64)
def _web_frame(side, object_radius_m, thumb_rotation_rad, closure_depth_m, closed_thumb_bend_rad, closed_fingers_rad):
    return inspire_web(side, thumb_rotation_rad, closed_thumb_bend_rad=closed_thumb_bend_rad,
                       closed_fingers_rad=closed_fingers_rad).frame(object_radius_m, closure_depth_m=closure_depth_m)


def web_frame(side: str, object_radius_m: float, thumb_rotation_rad: float = THUMB_OPPOSED_RAD, *,
              closure_depth_m: float = CLOSURE_DEPTH_M,
              closed_thumb_bend_rad: float = THUMB_BEND_CLOSED_RAD,
              closed_fingers_rad: float = FINGER_CLOSED_RAD) -> WebFrame:
    """The web frame of one hand for a round object of ``object_radius_m`` (cached); see the module docstring."""
    return _web_frame(_side(side), round(float(object_radius_m), 6), round(float(thumb_rotation_rad), 6),
                      float(closure_depth_m), float(closed_thumb_bend_rad), float(closed_fingers_rad))
