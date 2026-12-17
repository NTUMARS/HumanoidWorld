"""cuRobo arm reaches for TaskEnv experts: plan a collision-free arm path to a hand pose, stream it through SONIC.

Planning uses the registered planner (``configs/planning/g1_inspire_curobo.json``, cuRobo v0.7.7 MotionGen in the
isolated ``.venv_curobo`` worker ``planning/curobo_arm_worker.py``) in its complete-path mode: the request is built by
``planning/arm_request.build_request`` from the measured joints (waist locked at its measured value, the other arm and
all fingers locked as measured, so the opened hand with the thumb rotated is in the collision model), the goal is the
``<side>_hand_base_link`` world pose, and the obstacles are the built scene's collision shapes as boxes (the scan's
static boxes, the fixtures at their current joint state, the task props at their current poses; ``collision_boxes``).
The worker returns the joint path at the 20 ms control period. One worker process serves a TaskEnv: ``arm_planner``
starts it once and ``TaskEnv.close`` stops it.

Execution streams the path through ``RobotManager.command(upper_body=...)`` one row per control period, with a
measured-hand correction: SONIC leaves
forward reaches 12-25 cm short, so every 0.1 s, while the planned hand moves slower than 0.15 m/s, the 6D error between
the planned and the measured hand pose is turned into an arm-joint bias by damped least squares on the robot MJCF
(integral gain 0.3 per update, at most 0.6 rad per joint), low-passed into the stream, and every streamed row passes a
critically damped second-order filter with joint speed and acceleration limits. After the path the correction keeps
running until the hand is within the planner profile's ``execution_limits`` or ``settle_timeout_s`` has passed; the
outcome is returned, not raised: the calling skill decides.

Limits: cuRobo sees boxes only (mesh shapes are boxed in their own frame, so curved fixtures are padded). The target
object is excluded from the final approach world; the thumb-index window screen covers the planned slide, while
SONIC tracking and measured enclosure still require physical validation. The worker keeps MotionGen warm for a
compatible planning problem (cold plan 9.3 s, warm 2.0-3.1 s in the recorded checks). The URDF mesh origins and
collision spheres were regenerated against the MJCF. Those
model checks and planned clearances do not establish a contact-free executed approach or natural wrist posture.
"""
from dataclasses import dataclass, field, replace
from datetime import datetime
import math
import os
from pathlib import Path
import subprocess
import time

import numpy as np

from humanoid_newton.runtime.project_catalog import REPO_ROOT, _read

from .grasp_pose import pose7, quat_xyzw_to_rotation, rotation_to_quat_xyzw

ARM_JOINTS = ('shoulder_pitch', 'shoulder_roll', 'shoulder_yaw', 'elbow', 'wrist_roll', 'wrist_pitch', 'wrist_yaw')
PLANNING_RADIUS_M = 1.5  # obstacles farther than this from the pelvis are left out of the cuRobo world
REACH_SPEED_MPS = .25  # straight-line hand speed that sets the requested duration (the plan is only ever slowed)
MIN_REACH_S = 1.
# Clearance the plans keep from every obstacle box (the boxes are padded by it): about 2 cm for transits (the
# unpadded transit to a counter bottle passed its thumb 2.3 mm over the counter), less on the final
# straight approach, whose path the thumb-index window screen covers. A start already inside the padding falls back
# to half, then none, with a notice.
TRANSIT_CLEARANCE_M = .02
APPROACH_CLEARANCE_M = .005
APPROACH_SPEED_MPS = .10  # the straight slide onto the object
MIN_LINE_S = .5
# Measured-hand correction.
CORRECT_EVERY = 5  # control periods: 10 Hz
CORRECT_MAX_SPEED_MPS = .15  # integrate only while the planned hand moves slower than this
CORRECT_GAIN = .3  # per update (the drink reach used 0.2)
BIAS_LIMIT_RAD = .6
BIAS_ALPHA = .2  # per-period low pass of the bias sent to SONIC (~0.1 s)
DLS_DAMPING = .05
ARM_OMEGA, ARM_SPEED, ARM_ACCEL = 12., 2., 10.  # rad/s, rad/s, rad/s^2: the stream's second-order filter
SETTLE_CALM_PERIODS = 10  # within the final limits this long ends the settle early
# execute_reach(still=...): the settle as still holds and single smooth corrections (see its docstring)
STILL_DEFAULTS = dict(speed_mps=.015, window_s=.1, min_wait_s=.3, max_wait_s=.8, corrections=2, gain=.7, ramp_s=.3)


def arm_joint_names(side: str) -> tuple:
    if side not in ('left', 'right'):
        raise ValueError(f'side must be left or right: {side!r}')
    return tuple(f'{side}_{joint}_joint' for joint in ARM_JOINTS)


def _notice(env, text):
    env.notices.append(text)
    print('NOTICE', text, flush=True)


# ---------------------------------------------------------------------------------------------------------------------
# planner process


def _main_checkout(root: Path):
    """The main checkout of a linked git worktree (it holds the shared environments), else None."""
    try:
        common = subprocess.run(['git', '-C', str(root), 'rev-parse', '--git-common-dir'], capture_output=True,
                                text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    main = (root/common).resolve().parent if not Path(common).is_absolute() else Path(common).resolve().parent
    return main if main != root.resolve() else None


def planner_config(repo_root=REPO_ROOT, *, check_runtime=True) -> dict:
    """The registered cuRobo profile for complete paths (``execution_mode: trajectory``, waist locked as measured).

    The interpreter is ``HB_CUROBO_PYTHON`` if set, else the registered ``.venv_curobo``, else (in a linked worktree)
    the main checkout's; the cuRobo source checkout likewise (``HB_CUROBO_SOURCE``)."""
    from humanoid_newton.planning.arm_request import resolve_arm_planner
    root = Path(repo_root).resolve()
    registered = _read(root/'configs/planning/g1_inspire_curobo.json')
    python = os.environ.get('HB_CUROBO_PYTHON')
    source = os.environ.get('HB_CUROBO_SOURCE')
    main = _main_checkout(root)
    if python is None and not (root/registered['python']).is_file() and main is not None:
        python = str(main/registered['python'])
    if source is None and not (root/registered['source_directory']).is_dir() and main is not None:
        source = str(main/registered['source_directory'])
    config = resolve_arm_planner(root, python=python, source_directory=source, check_runtime=check_runtime)
    # planned_arm: self-collision only where a one-arm plan can change it (curobo_arm_worker.planned_arm_self_collision)
    config.update(execution_mode='trajectory', waist_mode='locked_measured', self_collision_scope='planned_arm')
    return config


def motion_action(side: str, hand_pose, duration_s: float, hands_closure=None) -> dict:
    """The ``planning/arm_request`` action for a standing reach: idle planner fields, the held INSPIRE closures
    (left, right; 0 = open) and the ``arm_motion`` goal (hand_pose x y z qx qy qz qw, world)."""
    left, right = hands_closure if hands_closure is not None else (np.zeros(6), np.zeros(6))
    pose = np.asarray(hand_pose, float)
    return dict(mode=0, movement=[0., 0., 0.], facing=[1., 0., 0.], speed_m_s=0.,
                left_closure=[float(v) for v in np.clip(left, 0., 1.)],
                right_closure=[float(v) for v in np.clip(right, 0., 1.)],
                arm_motion=dict(side=side, position_world_m=[float(v) for v in pose[:3]],
                                quaternion_world_xyzw=[float(v) for v in pose[3:7]/np.linalg.norm(pose[3:7])],
                                duration_s=float(duration_s)))


class ArmPlanner:
    """One persistent cuRobo worker (``planning/arm_client.CuroboArmClient``) answering complete-path requests."""

    def __init__(self, directory, *, repo_root=REPO_ROOT, config=None):
        from humanoid_newton.planning.arm_client import CuroboArmClient
        self.root = Path(repo_root).resolve()
        self.config = config if config is not None else planner_config(self.root)
        self.client = CuroboArmClient(self.config, directory, repo_root=self.root)
        self.directory = Path(directory)

    def wait_ready(self, poll_s=.1) -> float:
        started = time.monotonic()
        while not self.client.ready():
            time.sleep(poll_s)
        return time.monotonic() - started

    def plan(self, snapshot: dict, side: str, hand_pose, duration_s: float, *, hands_closure=None) -> 'ReachPlan':
        """Plan the ``side`` hand_base_link to ``hand_pose`` (x y z qx qy qz qw, world) from the snapshot's measured
        joints; blocks until the worker answers. ``hands_closure``: (left, right) INSPIRE closures (0 = open) of the
        held hand commands, recorded with the request."""
        self.wait_ready()
        self.client.submit(snapshot, motion_action(side, hand_pose, duration_s, hands_closure))
        while (result := self.client.poll()) is None:
            time.sleep(.01)
        request, response = result
        return ReachPlan.from_exchange(request, response, self.config)

    def close(self):
        self.client.close()


def arm_planner(env) -> ArmPlanner:
    """The TaskEnv's planner: started on first use (worker startup, cuRobo import), stopped by ``env.close()``."""
    planner = getattr(env, '_arm_planner', None)
    if planner is None:
        directory = Path(env.out_dir)/'arm_planner'/f'{datetime.now():%Y%m%d_%H%M%S}_{os.getpid()}'
        planner = ArmPlanner(directory)
        env._arm_planner = planner

        def close():
            env._arm_planner = None
            planner.close()
        env.on_close.append(close)
    return planner


# ---------------------------------------------------------------------------------------------------------------------
# obstacles: the built scene's collision shapes as boxes


def _signed_box_distance(local_points, half_extents):
    offset = np.abs(local_points) - half_extents
    return np.linalg.norm(np.maximum(offset, 0.), axis=-1) + np.minimum(offset.max(-1), 0.)


def _signed_capsule_distance(local_points, half_extents):
    radius = half_extents[..., 0]
    axial = np.maximum(np.abs(local_points[..., 2]) - (half_extents[..., 2] - radius), 0.)
    return np.sqrt(np.sum(local_points[..., :2]**2, axis=-1) + axial**2) - radius


@dataclass(frozen=True)
class Box:
    """Oriented box: centre (3,), half extents (3,), orientation x y z w."""
    name: str
    center: np.ndarray
    half: np.ndarray
    quat_xyzw: np.ndarray
    capsule: bool = False

    @property
    def rotation(self) -> np.ndarray:
        return quat_xyzw_to_rotation(self.quat_xyzw)

    def yaw_only(self, tolerance=1e-6) -> bool:
        return abs(self.rotation[2, 2] - 1.) < tolerance

    def yaw_deg(self) -> float:
        r = self.rotation
        return math.degrees(math.atan2(r[1, 0], r[0, 0]))

    def corners_local(self) -> np.ndarray:
        signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
        return signs*self.half

    def signed_distance(self, points) -> np.ndarray:
        """Signed obstacle distance (m) for points (n, 3), negative inside."""
        q = (np.asarray(points, float) - self.center) @ self.rotation
        if self.capsule:
            return _signed_capsule_distance(q, self.half)
        return _signed_box_distance(q, self.half)


@dataclass(frozen=True)
class ConvexHullGeometry:
    """A CPU collision hull from canonical mesh vertices; no model conversion.

    Box queries use the complete polyhedron/box separating axes, including edge
    cross products. Vertex containment alone misses face/edge intersections.
    """
    points: np.ndarray
    normals: np.ndarray
    edges: np.ndarray
    _box_axes_cache: dict = field(default_factory=dict, repr=False, compare=False)

    @staticmethod
    def _directions(axes):
        axes = np.asarray(axes, float).reshape(-1, 3)
        norms = np.linalg.norm(axes, axis=1)
        axes = axes[norms > 1e-12] / norms[norms > 1e-12, None]
        if not len(axes):
            return axes
        first = np.argmax(np.abs(axes) > 1e-12, axis=1)
        axes *= np.sign(axes[np.arange(len(axes)), first])[:, None]
        _, keep = np.unique(np.round(axes, 12), axis=0, return_index=True)
        return axes[keep]

    @classmethod
    def from_points(cls, points):
        from scipy.spatial import ConvexHull
        points = np.asarray(points, float)
        hull = ConvexHull(points)
        pairs = np.vstack([hull.simplices[:, [0, 1]], hull.simplices[:, [1, 2]],
                           hull.simplices[:, [2, 0]]])
        arrays = (points[hull.vertices].copy(), cls._directions(hull.equations[:, :3]),
                  cls._directions(points[pairs[:, 1]] - points[pairs[:, 0]]))
        for array in arrays:
            array.setflags(write=False)
        return cls(*arrays)

    def box_clearance(self, box, position, rotation):
        """Signed separating-axis gap (m), not Euclidean distance when apart.

        Negative means intersecting hulls; positive proves separation. An AABB
        early-out is sufficient only when already separated on a box axis.
        """
        relative = box.rotation.T @ np.asarray(rotation)
        translation = (np.asarray(position) - box.center) @ box.rotation
        # Numerical body projection repeatedly perturbs translations and joints
        # unrelated to this geom. Reuse exact rotation-dependent supports; no
        # angle rounding, tolerance change or interpolation enters the query.
        key = relative.tobytes()
        prepared = self._box_axes_cache.pop(key, None)
        if prepared is None:
            points = self.points @ relative.T
            lower, upper = points.min(0), points.max(0)
        else:
            self._box_axes_cache[key] = prepared
            lower, upper, axes, minimum, maximum = prepared
        box_gap = np.maximum(lower + translation - box.half, -box.half - upper - translation)
        if box_gap.max() > 0.:
            return float(box_gap.max())
        if prepared is None:
            edges = self.edges @ relative.T
            cross = np.cross(edges[:, None, :], np.eye(3)[None, :, :]).reshape(-1, 3)
            axes = self._directions(np.vstack([np.eye(3), self.normals @ relative.T, cross]))
            projection = points @ axes.T
            minimum, maximum = projection.min(0), projection.max(0)
            if len(self._box_axes_cache) >= 8:
                self._box_axes_cache.pop(next(iter(self._box_axes_cache)))
            self._box_axes_cache[key] = lower, upper, axes, minimum, maximum
        offset = translation @ axes.T
        radius = np.abs(axes) @ box.half
        return float(np.maximum(minimum + offset - radius, -radius - maximum - offset).max())


class MeshBoxPenetration:
    """Maximum exact hull/box penetration with a conservative broad phase.

    The hull list uses ``collision_mesh_hulls`` tuples. Each local bounding
    sphere contains every hull vertex. A sphere separated from the box proves
    that its hull contributes zero penetration; all remaining hulls still use
    the original complete separating-axis query. This does not approximate
    positive clearance, change collision tolerances or omit near contacts.
    """
    def __init__(self, hulls, box):
        self.hulls = tuple(hulls)
        self.box = box
        self.indices = np.array([geom for geom, _, _ in self.hulls], dtype=int)
        self.centers = np.array([(h.points.min(0) + h.points.max(0)) / 2.
                                 for _, _, h in self.hulls]).reshape(-1, 3)
        self.radii = np.array([np.linalg.norm(h.points - center, axis=1).max()
                               for (_, _, h), center in zip(self.hulls, self.centers)])

    def __call__(self, positions, rotations):
        if not self.hulls:
            return 0.
        positions = np.asarray(positions)
        rotations = np.asarray(rotations).reshape(-1, 3, 3)
        centers = (np.einsum('nij,nj->ni', rotations[self.indices], self.centers)
                   + positions[self.indices])
        # Box distance is 1-Lipschitz: distance(center) > radius proves that
        # every point of the sphere, hence the hull, is outside. Roundoff only
        # adds exact narrow-phase calls; it never changes their acceptance.
        candidates = np.flatnonzero(self.box.signed_distance(centers) <= self.radii + 1e-10)
        return max((max(0., -self.hulls[i][2].box_clearance(self.box,
                    positions[self.indices[i]], rotations[self.indices[i]]))
                    for i in candidates), default=0.)


def collision_mesh_hulls(model, *, body_prefixes=()):
    """Canonical MuJoCo collision meshes as (geom id, body name, CPU hull).

    Non-mesh primitives are deliberately outside this mesh-only query. Callers
    retain their existing primitive, room and physical contact checks.
    """
    import mujoco
    result = []
    for geom in range(model.ngeom):
        name = model.body(int(model.geom_bodyid[geom])).name
        if body_prefixes and not name.startswith(tuple(body_prefixes)):
            continue
        if not (model.geom_contype[geom] or model.geom_conaffinity[geom]):
            continue
        if model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        mesh = int(model.geom_dataid[geom])
        first, count = int(model.mesh_vertadr[mesh]), int(model.mesh_vertnum[mesh])
        result.append((geom, name, ConvexHullGeometry.from_points(model.mesh_vert[first:first+count])))
    return result


@dataclass
class CollisionShapes:
    """Colliding shapes of a built scene, boxed in their parent frame (a body, or the world for body -1)."""
    labels: list
    body: np.ndarray  # (n,) parent body index, -1 static
    center: np.ndarray  # (n, 3) box centre in the parent frame
    quat_xyzw: np.ndarray  # (n, 4) box orientation in the parent frame
    half: np.ndarray  # (n, 3)
    skipped: dict = field(default_factory=dict)  # shape kind -> count of shapes without a box (planes, fields)
    capsule_labels: frozenset[str] = frozenset()


def _quat_mul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([aw*bx + ax*bw + ay*bz - az*by, aw*by - ax*bz + ay*bw + az*bx,
                     aw*bz + ax*by - ay*bx + az*bw, aw*bw - ax*bx - ay*by - az*bz])


def shape_box(kind: str, scale, vertices=None):
    """(centre offset (3,), half extents (3,)) of one Newton shape in its own frame; None for unbounded kinds.
    Newton 1.5 scales: box half extents; sphere radius; capsule, cylinder, cone (radius, half height) along z;
    ellipsoid semi-axes; meshes scale their vertices."""
    s = np.asarray(scale, float)
    if kind == 'box':
        return np.zeros(3), s.copy()
    if kind == 'sphere':
        return np.zeros(3), np.full(3, s[0])
    if kind == 'capsule':
        return np.zeros(3), np.array([s[0], s[0], s[1] + s[0]])
    if kind in ('cylinder', 'cone'):
        return np.zeros(3), np.array([s[0], s[0], s[1]])
    if kind == 'ellipsoid':
        return np.zeros(3), s.copy()
    if kind in ('mesh', 'convex_mesh') and vertices is not None and len(vertices):
        v = np.asarray(vertices, float)*s
        lo, hi = v.min(0), v.max(0)
        return (lo + hi)/2, np.maximum((hi - lo)/2, 1e-4)
    return None


def collision_shapes(model, *, exclude=(), robot_prefix: str | None = '/g1/', include_bodies=None) -> CollisionShapes:
    """Colliding shapes of a Newton model (``SceneManager.model``) as boxes in their parent frames, without the robot's
    own shapes (parent body labelled with ``robot_prefix``, as ``SceneManager`` labels the robot; the robot's shape
    labels do not carry it) and shapes whose label contains an ``exclude`` substring. Pass ``robot_prefix=None`` to
    include robot shapes and ``include_bodies`` to select parent body indices. Computed once per model."""
    import newton
    kinds = {int(v): k.lower() for k, v in newton.GeoType.__members__.items()}
    labels = list(getattr(model, 'shape_label', None) or model.shape_key)
    kind = model.shape_type.numpy()
    flags = model.shape_flags.numpy()
    body = model.shape_body.numpy()
    xform = model.shape_transform.numpy()
    scale = model.shape_scale.numpy()
    sources = model.shape_source
    body_labels = list(getattr(model, 'body_label', None) or [])
    robot = {b for b, label in enumerate(body_labels) if robot_prefix is not None and robot_prefix in label}
    included = None if include_bodies is None else set(include_bodies)
    out = dict(labels=[], body=[], center=[], quat=[], half=[])
    skipped = {}
    capsules = set()
    collide = int(newton.ShapeFlags.COLLIDE_SHAPES)
    for i, label in enumerate(labels):
        parent = int(body[i])
        if (not int(flags[i]) & collide or parent in robot or (included is not None and parent not in included)
                or any(token in label for token in exclude)):
            continue
        name = kinds.get(int(kind[i]), str(int(kind[i])))
        source = sources[i] if sources is not None and i < len(sources) else None
        boxed = shape_box(name, scale[i], None if source is None else getattr(source, 'vertices', None))
        if boxed is None:
            skipped[name] = skipped.get(name, 0) + 1
            continue
        offset, half = boxed
        p, q = xform[i, :3], xform[i, 3:7]
        out['labels'].append(label)
        out['body'].append(int(body[i]))
        out['center'].append(p + quat_xyzw_to_rotation(q) @ offset)
        out['quat'].append(np.asarray(q, float))
        out['half'].append(half)
        if name == 'capsule':
            capsules.add(label)
    return CollisionShapes(labels=out['labels'], body=np.asarray(out['body'], int).reshape(-1),
                           center=np.asarray(out['center'], float).reshape(-1, 3),
                           quat_xyzw=np.asarray(out['quat'], float).reshape(-1, 4),
                           half=np.asarray(out['half'], float).reshape(-1, 3), skipped=skipped,
                           capsule_labels=frozenset(capsules))


def _short(label: str) -> str:
    prefix = '/World/envs/env_0/'
    return label[len(prefix):] if label.startswith(prefix) else label.lstrip('/')


def collision_boxes(shapes: CollisionShapes, body_q, *, near=None, radius_m: float | None = PLANNING_RADIUS_M,
                    exclude=(), exclude_bodies=(), exact_capsules: bool = False) -> list:
    """World boxes of the shapes at the bodies' current poses (``body_q``: (n, 7) x y z qx qy qz qw), without labels
    containing any ``exclude`` substring or parented to an ``exclude_bodies`` index, within ``radius_m`` of ``near``
    when given. ``exact_capsules`` retains the rounded shape for CPU clearance checks."""
    body_q = np.asarray(body_q, float)
    skip = {int(b) for b in exclude_bodies}
    boxes = []
    for i, label in enumerate(shapes.labels):
        if any(token in label for token in exclude) or int(shapes.body[i]) in skip:
            continue
        center, quat = shapes.center[i], shapes.quat_xyzw[i]
        b = int(shapes.body[i])
        if b >= 0:
            pose = body_q[b]
            center = pose[:3] + quat_xyzw_to_rotation(pose[3:7]) @ center
            quat = _quat_mul(pose[3:7], quat)
        box = Box(f'{i:05d}:{_short(label)}', np.asarray(center, float), shapes.half[i].copy(),
                  np.asarray(quat, float)/np.linalg.norm(quat), capsule=exact_capsules and label in shapes.capsule_labels)
        if near is not None and radius_m is not None:
            if float(box.signed_distance(np.asarray(near, float)[None])[0]) > radius_m:
                continue
        boxes.append(box)
    return boxes


# ---------------------------------------------------------------------------------------------------------------------
# planning snapshot (the arm_request input) from a measured state


def pad_boxes(boxes, margin_m: float) -> list:
    """The boxes grown by ``margin_m`` on every side (a plan clear of them keeps that clearance from the originals)."""
    if margin_m <= 0.:
        return list(boxes)
    return [Box(b.name, b.center, b.half + margin_m, b.quat_xyzw, capsule=b.capsule) for b in boxes]


def native_state(joint_labels, joint_q_start, joint_q, body_labels, body_q, joint_qd_start=None, joint_qd=None) -> dict:
    """``privileged_info.native_state`` as ``planning/arm_request`` reads it (labels, q/qd layout, body x y z qx qy qz
    qw)."""
    q = np.asarray(joint_q, float)
    out = dict(joint_labels=list(joint_labels), joint_q_start=[int(v) for v in joint_q_start], joint_q=q.tolist(),
               body_labels=list(body_labels), body_q=np.asarray(body_q, float).tolist())
    out['joint_qd_start'] = [int(v) for v in (joint_qd_start if joint_qd_start is not None else joint_q_start)]
    out['joint_qd'] = (np.zeros_like(q) if joint_qd is None else np.asarray(joint_qd, float)).tolist()
    return out


def env_native_state(env) -> dict:
    """The measured state of a TaskEnv's scene (Newton labels and buffers)."""
    scene = env.scene
    model = scene.model
    return native_state(scene.joint_labels, model.joint_q_start.numpy(), scene.host('joint_q'), scene.labels,
                        scene.body_q(), model.joint_qd_start.numpy(), scene.host('joint_qd'))


def planning_snapshot(native: dict, boxes, *, step: int, sim_time_s: float = 0., environment_id=None) -> dict:
    """The snapshot ``planning/arm_request.build_request`` takes: measured native state plus obstacles (yaw-only boxes
    as static obstacles, other orientations as rigid objects; both reach cuRobo as cuboids)."""
    obstacles, objects = [], {}
    for box in boxes:
        if box.yaw_only():
            obstacles.append(dict(name=box.name, position_m=box.center.tolist(), size_m=(2.*box.half).tolist(),
                                  yaw_deg=box.yaw_deg()))
        else:
            objects[box.name] = dict(representation='rigid',
                                     pose_world_xyz_xyzw=[*box.center.tolist(), *box.quat_xyzw.tolist()],
                                     extent_points_m=box.corners_local().tolist())
    return dict(step=int(step), sim_time_s=float(sim_time_s), environment_id=environment_id,
                privileged_info=dict(native_state=native, obstacles=obstacles, objects=objects))


def planning_boxes(env, *, exclude=(), exclude_bodies=(), radius_m: float | None = PLANNING_RADIUS_M) -> list:
    """The TaskEnv scene's collision boxes around the pelvis (shapes boxed once per process, posed now)."""
    shapes = getattr(env, '_collision_shapes', None)
    if shapes is None:
        shapes = env._collision_shapes = collision_shapes(env.scene.model)
        if shapes.skipped:
            _notice(env, f'cuRobo world: shapes without a box left out: {shapes.skipped}')
    pelvis = env.robot.pelvis_pose()[0]
    return collision_boxes(shapes, env.scene.body_q(), near=pelvis, radius_m=radius_m, exclude=exclude,
                           exclude_bodies=exclude_bodies)


# ---------------------------------------------------------------------------------------------------------------------
# kinematics on the robot MJCF (CPU)


class ArmKinematics:
    """Forward kinematics and arm Jacobians of the G1 + INSPIRE MJCF (MuJoCo, CPU): the planned hand poses, the
    measured-hand correction and path metrics. Base pose layout: x y z qw qx qy qz (MuJoCo free joint, SONIC's
    ``floating_base_pose``)."""

    def __init__(self, mjcf=None):
        import mujoco
        from humanoid_newton.runtime.project_catalog import asset_file
        self._mj = mujoco
        self.path = str(mjcf or asset_file('robot:g1', 'inspire_controller_mjcf'))
        self.model = mujoco.MjModel.from_xml_path(self.path)
        self.data = mujoco.MjData(self.model)
        self.data.qpos[:] = self.model.qpos0
        self.qadr, self.dofadr = {}, {}
        for j in range(self.model.njnt):
            if self.model.jnt_type[j] in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE):
                name = self.model.joint(j).name
                self.qadr[name], self.dofadr[name] = int(self.model.jnt_qposadr[j]), int(self.model.jnt_dofadr[j])
        self._spheres = None
        # Kinematic calls receive the measured actuator joints. MuJoCo's
        # mj_kinematics does not solve equality followers, so stale closed
        # fingertips must not survive a later measured opening.
        self._joint_followers = []
        for e in range(self.model.neq):
            if (self.model.eq_active0[e] and self.model.eq_type[e] == mujoco.mjtEq.mjEQ_JOINT
                    and self.model.eq_obj2id[e] >= 0):
                follower = self.model.joint(self.model.eq_obj1id[e]).name
                leader = self.model.joint(self.model.eq_obj2id[e]).name
                self._joint_followers.append((follower, leader, self.model.eq_data[e, :5].copy()))

    def set(self, base_pose=None, joints=None):
        if base_pose is not None:
            self.data.qpos[:7] = np.asarray(base_pose, float)
        for name, value in (joints or {}).items():
            if name in self.qadr:
                self.data.qpos[self.qadr[name]] = float(value)
        supplied = joints or {}
        for follower, leader, coefficients in self._joint_followers:
            # Explicit complete native snapshots retain their measured follower;
            # actuator-only snapshots use the registered equality polynomial.
            if leader in supplied and follower not in supplied:
                value = self.data.qpos[self.qadr[leader]]
                self.data.qpos[self.qadr[follower]] = np.polynomial.polynomial.polyval(value, coefficients)
        self._mj.mj_kinematics(self.model, self.data)
        self._mj.mj_comPos(self.model, self.data)

    def body_pose(self, name: str):
        i = self.model.body(name).id
        return self.data.xpos[i].copy(), self.data.xmat[i].reshape(3, 3).copy()

    def hand_pose(self, side: str):
        return self.body_pose(f'{side}_hand_base_link')

    def jacobian(self, body: str, joints, *, point_h=None) -> np.ndarray:
        """World [linear; angular] Jacobian at the body origin or a body-local control point."""
        jp, jr = np.zeros((3, self.model.nv)), np.zeros((3, self.model.nv))
        if point_h is None:
            self._mj.mj_jacBody(self.model, self.data, jp, jr, self.model.body(body).id)
        else:
            point = np.asarray(point_h, float)
            if point.shape != (3,) or not np.isfinite(point).all():
                raise ValueError('A Jacobian control point must be a finite body-local XYZ vector')
            p, r = self.body_pose(body)
            self._mj.mj_jac(self.model, self.data, jp, jr, p+r @ point, self.model.body(body).id)
        dofs = [self.dofadr[n] for n in joints]
        return np.vstack((jp, jr))[:, dofs]

    def native_state(self) -> dict:
        """This model state as a planning snapshot's ``native_state`` (MJCF joint and body names)."""
        m, d = self.model, self.data
        labels = [m.joint(j).name for j in range(m.njnt)]
        body_q = np.column_stack((d.xpos, d.xquat[:, [1, 2, 3, 0]]))
        return native_state(labels, m.jnt_qposadr, d.qpos, [m.body(b).name for b in range(m.nbody)], body_q,
                            m.jnt_dofadr, d.qvel)

    def spheres(self, links=None):
        """Planner collision spheres {link: (centres (n, 3) link frame, radii (n,))} from the registered cuRobo
        config."""
        if self._spheres is None:
            from humanoid_newton.runtime.project_catalog import asset_file
            config = _read(asset_file('robot:g1', 'inspire_arm_planner_config'))['robot_cfg']['kinematics']
            self._spheres = {link: (np.array([s['center'] for s in rows], float),
                                    np.array([s['radius'] for s in rows], float))
                             for link, rows in config['collision_spheres'].items() if rows}
        return {k: v for k, v in self._spheres.items() if links is None or k in links}

    def sphere_points(self, links=None):
        """World sphere centres (n, 3), radii (n,) and link names at the current state."""
        centres, radii, names = [], [], []
        for link, (c, r) in self.spheres(links).items():
            p, rot = self.body_pose(link)
            centres.append(p + c @ rot.T)
            radii.append(r)
            names += [link]*len(r)
        return np.vstack(centres), np.concatenate(radii), names


def _rotation_from_rotvec(v) -> np.ndarray:
    v = np.asarray(v, float)
    angle = float(np.linalg.norm(v))
    if angle < 1e-12:
        return np.eye(3)
    k = v/angle
    skew = np.array([[0., -k[2], k[1]], [k[2], 0., -k[0]], [-k[1], k[0], 0.]])
    return np.eye(3) + math.sin(angle)*skew + (1. - math.cos(angle))*skew @ skew


def _rotvec(rotation) -> np.ndarray:
    """Rotation vector of a rotation matrix."""
    r = np.asarray(rotation, float)
    angle = math.acos(float(np.clip((np.trace(r) - 1.)/2., -1., 1.)))
    if angle < 1e-9:
        return np.zeros(3)
    axis = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    norm = np.linalg.norm(axis)
    if norm < 1e-9:  # angle near pi
        w, v = np.linalg.eigh((r + r.T)/2.)
        axis = v[:, int(np.argmax(w))]
        return axis*angle
    return axis/norm*angle


def pose_error(goal_p, goal_r, p, r, *, control_point_h=None) -> np.ndarray:
    """6D world error at the body origin or the same body-local point on both poses."""
    delta = np.asarray(goal_p, float)-p
    if control_point_h is not None:
        delta = delta+(np.asarray(goal_r)-np.asarray(r)) @ np.asarray(control_point_h)
    return np.r_[delta, _rotvec(np.asarray(goal_r, float) @ np.asarray(r, float).T)]


def _skew(v) -> np.ndarray:
    return np.array([[0., -v[2], v[1]], [v[2], 0., -v[0]], [-v[1], v[0], 0.]])


def dls_step(jacobian, error, damping=DLS_DAMPING) -> np.ndarray:
    j = np.asarray(jacobian, float)
    return j.T @ np.linalg.solve(j @ j.T + damping**2*np.eye(j.shape[0]), np.asarray(error, float))


# ---------------------------------------------------------------------------------------------------------------------
# plans


@dataclass
class ReachPlan:
    """A cuRobo answer: success, status and, on success, the arm path at ``dt_s`` (rows of ``joint_names``)."""
    side: str
    success: bool
    status: str
    joint_names: list
    positions: np.ndarray
    dt_s: float
    planning_wall_time_s: float
    goal_pose: np.ndarray  # x y z qx qy qz qw
    limits: dict
    request: dict = field(repr=False)
    response: dict = field(repr=False)
    clearance_m: float = 0.  # obstacle padding the plan was made with
    time_scale: float = 1.  # execution slowdown, including the joint-reference filter and correction

    @classmethod
    def from_exchange(cls, request, response, config):
        goal = request['goal']
        ok = bool(response['success'])
        return cls(side=goal['side'], success=ok, status=str(response.get('status', '')),
                   joint_names=list(response.get('joint_names') or request['planned_joint_names']),
                   positions=np.asarray(response['positions'], float) if ok else np.zeros((0, 7)),
                   dt_s=float(config['interpolation_dt_s']),
                   planning_wall_time_s=float(response['planning_wall_time_s']),
                   goal_pose=np.r_[goal['position_world_m'], goal['quaternion_world_xyzw']],
                   limits=dict(config.get('execution_limits') or {}), request=request, response=response)

    @property
    def duration_s(self) -> float:
        return max(0, len(self.positions) - 1)*self.dt_s

    def end_joints(self) -> dict:
        return dict(zip(self.joint_names, self.positions[-1]))

    def slowed(self, factor: float):
        """Keep the joint-space polyline and control period, increasing its duration without changing endpoints."""
        if not np.isfinite(factor) or factor < 1.:
            raise ValueError('Reach time scale must be finite and at least one')
        if len(self.positions) < 2:
            return replace(self, positions=self.positions.copy(), time_scale=self.time_scale*factor)
        intervals = int(math.ceil((len(self.positions)-1)*factor))
        samples = np.linspace(0., len(self.positions)-1, intervals+1)
        positions = np.column_stack([np.interp(samples, np.arange(len(self.positions)), column)
                                     for column in self.positions.T])
        return replace(self, positions=positions, time_scale=self.time_scale*intervals/(len(self.positions)-1))

    def hand_path(self, kinematics: ArmKinematics):
        """Planned world hand poses [(p, R)] per row: the request's pelvis and locked joints, the planned arm."""
        req = self.request
        pelvis = np.asarray(req['pelvis_pose_world_xyz_xyzw'], float)
        base = np.r_[pelvis[:3], pelvis[6], pelvis[3:6]]
        kinematics.set(base, req['start_q'])
        poses = []
        for row in self.positions:
            kinematics.set(None, dict(zip(self.joint_names, row)))
            poses.append(kinematics.hand_pose(self.side))
        return poses

    def round_trip(self, kinematics: ArmKinematics, cycles: int = 1):
        """Repeat a smooth outgoing path and its reversal in one uninterrupted reference stream.

        The input must already stop smoothly at both ends. Reversal shares its endpoint row, so it adds
        no dwell, new measured-state plan or reference-bias reset at the turnaround.
        """
        if not isinstance(cycles, int) or cycles < 1 or len(self.positions) < 2:
            raise ValueError('Round trips need a positive integer cycle count and at least two path rows')
        positions = [self.positions]
        for cycle in range(cycles):
            positions.append(self.positions[-2::-1])
            if cycle + 1 < cycles:
                positions.append(self.positions[1:])
        p, r = self.hand_path(kinematics)[0]
        goal = pose7(p, r)
        request = dict(self.request, goal=dict(side=self.side, position_world_m=p.tolist(),
                                              quaternion_world_xyzw=goal[3:].tolist()))
        return replace(self, positions=np.vstack(positions), goal_pose=goal, request=request,
                       response=dict(self.response, round_trip_cycles=cycles))


def plan_metrics(plan: ReachPlan, kinematics: ArmKinematics, boxes, *, line=None) -> dict:
    """Hand path length, joint path length and the smallest clearance between the moving arm's planner spheres and
    the boxes along the path; ``line`` (start, end) adds the hand's largest deviation from that straight segment."""
    if not plan.success:
        return dict(success=False, status=plan.status, planning_wall_time_s=plan.planning_wall_time_s)
    poses = plan.hand_path(kinematics)
    hand = np.array([p for p, _ in poses])
    links = [link for link in kinematics.spheres() if link.startswith(plan.side + '_')]
    best = dict(clearance_m=math.inf, link=None, obstacle=None, row=None)
    req = plan.request
    pelvis = np.asarray(req['pelvis_pose_world_xyz_xyzw'], float)
    kinematics.set(np.r_[pelvis[:3], pelvis[6], pelvis[3:6]], req['start_q'])
    for k, row in enumerate(plan.positions):
        kinematics.set(None, dict(zip(plan.joint_names, row)))
        centres, radii, names = kinematics.sphere_points(links)
        for box in boxes:
            d = box.signed_distance(centres) - radii
            i = int(np.argmin(d))
            if d[i] < best['clearance_m']:
                best = dict(clearance_m=float(d[i]), link=names[i], obstacle=box.name, row=k)
    out = dict(success=True, status=plan.status, planning_wall_time_s=plan.planning_wall_time_s,
               duration_s=plan.duration_s, rows=len(plan.positions),
               hand_path_length_m=float(np.linalg.norm(np.diff(hand, axis=0), axis=1).sum()),
               joint_path_length_rad=float(np.abs(np.diff(plan.positions, axis=0)).sum()),
               end_position_error_m=float(np.linalg.norm(hand[-1] - plan.goal_pose[:3])),
               min_obstacle_clearance=best, obstacles=len(boxes))
    if line is not None:
        a, b = (np.asarray(v, float) for v in line)
        u = (b - a)/max(np.linalg.norm(b - a), 1e-9)
        rel = hand - a
        out['max_line_deviation_m'] = float(np.linalg.norm(rel - np.outer(rel @ u, u), axis=1).max())
    return out


def reach_duration(start, goal, speed_mps: float = REACH_SPEED_MPS, minimum_s: float = MIN_REACH_S) -> float:
    return max(float(minimum_s), float(np.linalg.norm(np.asarray(goal)[:3] - np.asarray(start)[:3]))/speed_mps)


def plan_reach(env, side: str, hand_pose, *, duration_s: float | None = None, speed_mps: float = REACH_SPEED_MPS,
               exclude=(), clearance_m: float = TRANSIT_CLEARANCE_M, planner: ArmPlanner | None = None) -> ReachPlan:
    """Plan the ``side`` hand_base_link from the TaskEnv's measured state to ``hand_pose`` (x y z qx qy qz qw,
    world) around the scene's collision boxes padded by ``clearance_m`` (labels containing an ``exclude`` substring
    left out, e.g. the object being grasped). A failed plan is retried with half the clearance, then none, each with
    a notice (a start or goal inside the padding cannot be planned otherwise). Physics does not advance while the
    worker plans (SONIC's heartbeat holds). ``plan.clearance_m`` records the clearance used."""
    planner = planner or arm_planner(env)
    native = env_native_state(env)
    boxes = planning_boxes(env, exclude=exclude)
    if duration_s is None:
        hand_now, _ = env.scene.body_pose(f'g1/{side}_hand_base_link')
        duration_s = reach_duration(hand_now, hand_pose, speed_mps)
    cmd = env.robot.hand_cmd()
    margins = [clearance_m, clearance_m/2, 0.] if clearance_m > 0 else [0.]
    for k, margin in enumerate(margins):
        snapshot = planning_snapshot(native, pad_boxes(boxes, margin), step=env.robot.lockstep_step,
                                     sim_time_s=env.scene.sim_time_s, environment_id=env.id)
        plan = planner.plan(snapshot, side, hand_pose, duration_s, hands_closure=(1. - cmd['left'], 1. - cmd['right']))
        plan.clearance_m = margin
        if plan.success:
            if k:
                _notice(env, f'cuRobo {side} reach planned with {1e3*margin:.0f} mm clearance instead of '
                             f'{1e3*clearance_m:.0f} mm')
            return plan
        _notice(env, f'cuRobo {side} reach not planned with {1e3*margin:.0f} mm clearance: {plan.status}')
    return plan


def line_plan(kinematics: ArmKinematics, side: str, start_joints: dict, pelvis_pose, goal_pose, *, start_pose=None,
              speed_mps: float = APPROACH_SPEED_MPS, dt_s: float = .02, limits=None,
              min_s: float = MIN_LINE_S, preferred_joints=None) -> ReachPlan:
    """A straight Cartesian hand path by damped least squares on the robot MJCF (CPU): from ``start_pose`` (default
    the hand at ``start_joints``) to ``goal_pose`` (x y z qx qy qz qw, world), position along the segment and
    orientation slerped, both with a minimum-jerk time law at ``speed_mps`` average; the arm starts from
    ``start_joints`` (every joint by name; the other joints stay fixed) on the base ``pelvis_pose`` (x y z qx qy qz
    qw). ``response`` holds the largest deviation of the solved hand from the segment and the IK residuals."""
    started = time.perf_counter()
    kin = kinematics
    names = list(arm_joint_names(side))
    pelvis = np.asarray(pelvis_pose, float)
    kin.set(np.r_[pelvis[:3], pelvis[6], pelvis[3:6]], start_joints)
    start_q = {name: float(kin.data.qpos[adr]) for name, adr in kin.qadr.items()}  # every joint, as solved from
    p_hand, r_hand = kin.hand_pose(side)
    if start_pose is not None:
        p0, r0 = np.asarray(start_pose[:3], float), quat_xyzw_to_rotation(start_pose[3:7])
    else:
        p0, r0 = p_hand, r_hand
    goal = np.asarray(goal_pose, float)
    p1, r1 = goal[:3], quat_xyzw_to_rotation(goal[3:7])
    turn = _rotvec(r1 @ r0.T)
    steps = max(1, int(math.ceil(max(min_s, np.linalg.norm(p1 - p0)/speed_mps)/dt_s)))
    ranges = np.array([kin.model.jnt_range[kin.model.joint(n).id] for n in names])
    q = np.array([start_q[n] for n in names], float)
    preferred = dict(preferred_joints or {})
    if any(n not in names or not np.isfinite(v) for n, v in preferred.items()):
        raise ValueError('Preferred posture must contain finite joints from the planned arm')
    preference = np.array([preferred.get(n, q[i]) for i, n in enumerate(names)])
    weights = np.array([float(n in preferred) for n in names])
    rows, residual, deviation = [], 0., 0.
    u = (p1 - p0)/max(np.linalg.norm(p1 - p0), 1e-9)
    for k in range(steps + 1):
        t = k/steps
        s = t**3*(10. - 15.*t + 6.*t*t)
        p_goal = p0 + s*(p1 - p0)
        r_goal = _rotation_from_rotvec(s*turn) @ r0
        if preferred and k:
            # Resolve the redundant arm posture without moving the hand to first order.
            # The ordinary pose solve and all downstream collision checks remain authoritative.
            kin.set(None, dict(zip(names, q)))
            jac = kin.jacobian(f'{side}_hand_base_link', names)
            null = np.eye(len(names))-np.linalg.pinv(jac) @ jac
            q = np.clip(q+null @ (weights*(preference-q))*min(1., ARM_SPEED*dt_s),
                        ranges[:, 0], ranges[:, 1])
        for _ in range(50):
            kin.set(None, dict(zip(names, q)))
            p, r = kin.hand_pose(side)
            error = pose_error(p_goal, r_goal, p, r)
            if np.linalg.norm(error[:3]) < 1e-4 and np.linalg.norm(error[3:]) < 1e-3:
                break
            q = np.clip(q + dls_step(kin.jacobian(f'{side}_hand_base_link', names), error, damping=.01),
                        ranges[:, 0], ranges[:, 1])
        kin.set(None, dict(zip(names, q)))
        p, r = kin.hand_pose(side)
        error = pose_error(p_goal, r_goal, p, r)
        residual = max(residual, float(np.linalg.norm(error[:3])))
        rel = p - p0
        deviation = max(deviation, float(np.linalg.norm(rel - (rel @ u)*u)))
        rows.append(q.copy())
    end = pose_error(p1, r1, p, r)
    ok = np.linalg.norm(end[:3]) < 2e-3 and np.linalg.norm(end[3:]) < .02 and residual < 2e-3
    request = dict(pelvis_pose_world_xyz_xyzw=pelvis.tolist(), start_q=start_q, planned_joint_names=names,
                   goal=dict(side=side, position_world_m=p1.tolist(), quaternion_world_xyzw=goal[3:7].tolist()))
    response = dict(preferred_joints=preferred, success=bool(ok), status='LINE_IK' if ok else 'LINE_IK_RESIDUAL', max_line_deviation_m=deviation,
                    max_ik_residual_m=residual, end_position_error_m=float(np.linalg.norm(end[:3])),
                    end_rotation_error_rad=float(np.linalg.norm(end[3:])))
    plan = ReachPlan(side=side, success=bool(ok), status=response['status'], joint_names=names,
                     positions=np.array(rows), dt_s=dt_s, planning_wall_time_s=time.perf_counter() - started,
                     goal_pose=goal.copy(), limits=dict(limits or {}), request=request, response=response)
    return plan


def joint_plan(kinematics: ArmKinematics, side: str, start_joints: dict, pelvis_pose, goal_arm: dict, *,
               speed_mps: float = APPROACH_SPEED_MPS, dt_s: float = .02, limits=None) -> ReachPlan:
    """An arm path in joint space (CPU): each arm joint from ``start_joints`` to ``goal_arm`` (joint name -> rad) on
    a minimum-jerk time law, its duration from the hand's path length at ``speed_mps`` average; the other joints stay
    at ``start_joints`` on the base ``pelvis_pose`` (x y z qx qy qz qw). A person's reach turns the joints towards a
    chosen arm pose; a straight hand line from the start leaves that pose to the line's damped least squares.
    Same request and response fields as line_plan."""
    started = time.perf_counter()
    kin = kinematics
    names = list(arm_joint_names(side))
    pelvis = np.asarray(pelvis_pose, float)
    kin.set(np.r_[pelvis[:3], pelvis[6], pelvis[3:6]], start_joints)
    start_q = {name: float(kin.data.qpos[adr]) for name, adr in kin.qadr.items()}
    q0 = np.array([start_q[n] for n in names], float)
    q1 = np.array([float(goal_arm[n]) for n in names], float)
    points = []
    for s in np.linspace(0., 1., 41):
        kin.set(None, dict(zip(names, q0 + s*(q1 - q0))))
        points.append(kin.hand_pose(side)[0])
    length = float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())
    steps = max(1, int(math.ceil(max(MIN_LINE_S, length/speed_mps)/dt_s)))
    t = np.linspace(0., 1., steps + 1)[:, None]
    rows = q0 + t**3*(10. - 15.*t + 6.*t*t)*(q1 - q0)
    kin.set(None, dict(zip(names, q1)))
    p1, r1 = kin.hand_pose(side)
    goal = np.r_[p1, rotation_to_quat_xyzw(r1)]
    request = dict(pelvis_pose_world_xyz_xyzw=pelvis.tolist(), start_q=start_q, planned_joint_names=names,
                   goal=dict(side=side, position_world_m=p1.tolist(), quaternion_world_xyzw=goal[3:7].tolist()))
    response = dict(success=True, status='JOINT_PATH', hand_path_m=length)
    return ReachPlan(side=side, success=True, status='JOINT_PATH', joint_names=names, positions=rows, dt_s=dt_s,
                     planning_wall_time_s=time.perf_counter() - started, goal_pose=goal, limits=dict(limits or {}),
                     request=request, response=response)


def plan_joints(env, side: str, goal_arm: dict, *, start_arm=None, speed_mps: float = APPROACH_SPEED_MPS, exclude=(),
                exclude_bodies=(), clearance_m: float = APPROACH_CLEARANCE_M, limits=None) -> ReachPlan:
    """``joint_plan`` from the TaskEnv's state (the measured joints, the arm at ``start_arm`` when given, the
    measured pelvis), its planner spheres checked against the scene's boxes as ``plan_line``'s."""
    kin = getattr(env, '_arm_kinematics', None)
    if kin is None:
        kin = env._arm_kinematics = ArmKinematics()
    joints = measured_joints(env)
    joints.update(start_arm or {})
    position, quat_wxyz = env.robot.pelvis_pose()
    pelvis = np.r_[position, quat_wxyz[1:], quat_wxyz[0]]
    profile = limits if limits is not None else dict((getattr(getattr(env, '_arm_planner', None), 'config', None)
                                                      or {}).get('execution_limits') or {})
    plan = joint_plan(kin, side, joints, pelvis, goal_arm, speed_mps=speed_mps, limits=profile)
    return _check_clearance(env, kin, plan, side, exclude, exclude_bodies, clearance_m)


def measured_joints(env) -> dict:
    """The robot's measured joints by name: the 29 body joints and both INSPIRE hands (simulated joint order)."""
    from humanoid_newton.env.robot import INSPIRE_SIM_JOINTS
    robot = env.robot
    joints = dict(zip(robot.names, np.asarray(robot.obs['body_q'], float)))
    for side, q in robot.hand_q_rad().items():
        joints.update({f'{side}_hand_{name}_joint': float(v) for name, v in zip(INSPIRE_SIM_JOINTS, q)})
    return joints


def plan_line(env, side: str, goal_pose, *, start_pose=None, start_arm=None, speed_mps: float = APPROACH_SPEED_MPS,
              exclude=(), exclude_bodies=(), clearance_m: float = APPROACH_CLEARANCE_M, limits=None,
              min_s: float = MIN_LINE_S, preferred_joints=None) -> ReachPlan:
    """A straight hand path (``line_plan``) from the TaskEnv's state: the measured joints with the arm at
    ``start_arm`` (joint name -> rad; e.g. the end of the previous plan, so the bias of that reach carries over),
    the measured pelvis. The planner spheres are checked against the scene's boxes (``exclude`` left out): a path
    through a box fails (``LINE_COLLISION``); one inside ``clearance_m`` of a box gets a notice."""
    kin = getattr(env, '_arm_kinematics', None)
    if kin is None:
        kin = env._arm_kinematics = ArmKinematics()
    joints = measured_joints(env)
    joints.update(start_arm or {})
    position, quat_wxyz = env.robot.pelvis_pose()
    pelvis = np.r_[position, quat_wxyz[1:], quat_wxyz[0]]
    profile = limits if limits is not None else dict((getattr(getattr(env, '_arm_planner', None), 'config', None)
                                                      or {}).get('execution_limits') or {})
    plan = line_plan(kin, side, joints, pelvis, goal_pose, start_pose=start_pose, speed_mps=speed_mps, limits=profile,
                     min_s=min_s, preferred_joints=preferred_joints)
    return _check_clearance(env, kin, plan, side, exclude, exclude_bodies, clearance_m)


def _check_clearance(env, kin, plan: ReachPlan, side, exclude, exclude_bodies, clearance_m) -> ReachPlan:
    """The planner spheres along a successful plan against the scene's boxes: through one fails the plan
    (``LINE_COLLISION``), inside ``clearance_m`` gives a notice."""
    plan.clearance_m = clearance_m
    kind = 'joint path' if plan.status == 'JOINT_PATH' else 'straight approach'
    if plan.success:
        metrics = plan_metrics(plan, kin, planning_boxes(env, exclude=exclude, exclude_bodies=exclude_bodies))
        plan.response['min_obstacle_clearance'] = metrics['min_obstacle_clearance']
        clearance = metrics['min_obstacle_clearance']['clearance_m']
        if clearance < 0.:
            plan.success, plan.status = False, 'LINE_COLLISION'
            plan.response.update(success=False, status='LINE_COLLISION')
            _notice(env, f'{side} {kind} passes {1e3*-clearance:.0f} mm into '
                         f'{metrics["min_obstacle_clearance"]["obstacle"]}')
        elif clearance < clearance_m:
            _notice(env, f'{side} {kind} keeps only {1e3*clearance:.1f} mm from '
                         f'{metrics["min_obstacle_clearance"]["obstacle"]}')
    return plan


# ---------------------------------------------------------------------------------------------------------------------
# execution through SONIC


def execute_reach(env, plan: ReachPlan, *, kinematics: ArmKinematics | None = None, correct: bool = True,
                  gain: float = CORRECT_GAIN, settle_s: float | None = None, initial_bias=None,
                  position_tolerance_m: float | None = None, settle: bool = True, tracking='joint',
                  control_point_h=None, arrival_check=None, position_offset=None, advance_when=None,
                  arrival_after_path=False,
                  correction_every=CORRECT_EVERY, position_correction_matrix=None,
                  position_error_transform=None, pose_target_transform=None,
                  decay_initial_bias=False, rotation_tolerance_rad: float | None = None,
                  correct_every: int | None = None, point_h=None, point_rot_weight: float = 1.,
                  path_gain: float | None = None, path_correct_every: int | None = None, stop=None,
                  still: dict | None = None, initial_velocity=None, reference_offset=None, settle_ready=None,
                  streamed_upper_body: bool = False, input_correction=None, decay_reference_offset: bool = False,
                  bias_velocity_reference: bool = False, nominal_trace=None,
                  joint_space_correction: bool = False) -> dict:
    """Stream a successful plan through ``env.robot.command(upper_body=...)`` (one row per 20 ms period) with the
    measured-hand correction, then settle on the goal. The held planner mode, facing and height are kept; the other
    streamed joints hold their current command (or measured value when nothing was streamed). Returns the measured
    outcome (``reached`` within the profile's final hand limits, errors, periods, the final bias to pass on to the
    next reach of the same arm); never raises on a missed goal. ``settle=False`` streams the path only.
    ``point_h`` (hand frame, m) corrects and measures the position of that point of the hand instead of the hand
    base's (e.g. the thumb-index web origin, where a wrist rotation error turns into a position error);
    ``point_rot_weight`` then weighs the rotation rows of that correction against its metres. ``path_gain`` and
    ``path_correct_every`` (default ``gain`` and ``correct_every``) apply while the path moves, the others in the
    settle: SONIC's arm offset changes with the posture, so a moving arm needs frequent small updates, while a
    standing one hunts unless each update has landed first. ``stop`` (no argument, called after each
    period): True ends the reach there, path or settle (``stopped`` in the result).
    Optional ``arrival_check()`` replaces precise goal convergence with a caller-owned measured predicate,
    checked at 10 Hz. On success the current reference is held with zero joint-reference velocity; the caller
    remains responsible for physical stillness, enclosure and retained grasp. ``plan.slowed`` also slows the
    joint filter, speed/acceleration limits and integrating correction, without changing motor gains.
    ``control_point_h`` selects the same hand-local point for the measured position error and its Jacobian in
    joint mode as well as native pose mode. Orientation still describes the hand frame; wrist error is reported
    separately when a control point is supplied.
    Joint mode's optional ``position_offset()`` returns a measured world XYZ correction for the Cartesian
    target at correction ticks, e.g. tool/support normal following; the existing DLS/filter still owns references.
    With an offset, arrival uses the adjusted target and the nominal position error is reported separately.
    Optional ``advance_when()`` pauses nominal path progress while correction and physics continue, for
    contact-dependent motion. Existing reference filtering smooths the transition; the task episode clock applies.
    ``correction_every`` changes feedback cadence with proportional per-update gain scaling; an optional world
    XYZ ``position_correction_matrix`` weights position errors, e.g. support-normal tracking during wiping.
    ``position_error_transform(error_xyz)`` can replace selected components using measured contact geometry,
    for example zeroing support-normal integration when a table carries the tool to avoid integral windup.
    ``pose_target_transform(planned_p, planned_r, measured_p, measured_r)`` returns a corrected world hand
    target, e.g. to track a held tool's nominal pose when its measured transform within the hand changes.
    ``decay_initial_bias=True`` smoothly removes a prior delivered-reference offset
    across an uncorrected joint path. This preserves the initial command handoff
    without carrying an obsolete Cartesian servo offset into the new endpoint.
    These affect the reference correction only, never motor gains or physics.
    ``still`` (dict, keys of STILL_DEFAULTS; default None: the periodic correction): the settle holds the command
    until the arm measurably rests (the corrected point of the hand under ``speed_mps`` over ``window_s``, after at
    least ``min_wait_s`` and at most ``max_wait_s``), measures the goal error once, and if outside the limits moves
    the correction (``gain`` of it) in over ``ramp_s`` with a smooth step, then rests again, at most ``corrections``
    times; ``settle_s`` is then unused. The periodic updates kept the hand moving 0.1-0.4 rad/s through every settle
    so no still stretch to cut a review video at; the rests are still (``still`` in the result: per
    rest the wait, whether it calmed, the error)."""
    if point_h is not None:
        if control_point_h is not None and not np.array_equal(control_point_h, point_h):
            raise ValueError('point_h and control_point_h must identify the same hand-local point')
        control_point_h = point_h
    main_servo = correct_every is not None or point_h is not None or path_gain is not None or path_correct_every is not None
    if correct_every is not None:
        correction_every = correct_every
    if decay_initial_bias and (correct or tracking != 'joint'):
        raise ValueError('Initial bias decay requires an uncorrected joint path')
    if not isinstance(correction_every, int) or correction_every < 1:
        raise ValueError('Correction cadence must be a positive integer number of control periods')
    weights = np.eye(3) if position_correction_matrix is None else np.asarray(position_correction_matrix, float)
    if weights.shape != (3, 3) or not np.isfinite(weights).all():
        raise ValueError('Position correction matrix must be a finite world XYZ 3 by 3 matrix')
    if tracking != 'joint':
        raise ValueError(f'Unknown SONIC reach tracking: {tracking!r}')
    if not plan.success or not len(plan.positions):
        raise ValueError(f'execute_reach needs a successful plan: {plan.status}')
    robot = env.robot
    kin = kinematics or getattr(env, '_arm_kinematics', None)
    if kin is None:
        kin = env._arm_kinematics = ArmKinematics()
    side, names = plan.side, list(plan.joint_names)
    point = None if control_point_h is None else np.asarray(control_point_h, float)
    if point is not None and (point.shape != (3,) or not np.isfinite(point).all()):
        raise ValueError('Hand control point must be a finite local XYZ vector')
    planned = plan.hand_path(kin)
    body_names = list(robot.names)
    arm_idx = [body_names.index(n) for n in names]
    held = robot.held_command()
    q29 = np.asarray(robot.obs['body_q'], float).copy()
    if held.get('upper_body') is not None:
        from humanoid_newton.env.robot import UPPER_BODY
        for name, value in zip(UPPER_BODY, held['upper_body'][0]):
            q29[body_names.index(name)] = value
    x = q29[arm_idx].copy()
    start_jump = float(np.abs(plan.positions[0] - x).max())  # plan start against the streamed command (rad)
    row_step = float(np.abs(np.diff(plan.positions, axis=0)).max()) if len(plan.positions) > 1 else 0.
    v = np.zeros(len(names)) if initial_velocity is None else np.asarray(initial_velocity,float).copy()
    if v.shape != (len(names),) or not np.isfinite(v).all() or np.any(np.abs(v)>ARM_SPEED+1e-10):
        raise ValueError('initial_velocity must be finite, match the arm order and respect ARM_SPEED')
    initial_v = v.copy()
    bias = np.zeros(len(names)) if initial_bias is None else np.asarray(initial_bias, float).copy()
    handoff_bias = bias.copy()
    applied = bias.copy()
    offset=None if reference_offset is None else np.asarray(reference_offset,float).copy()
    if offset is not None and (offset.shape!=(len(names),) or not np.isfinite(offset).all()):
        raise ValueError('reference_offset must be finite and match the arm joint order')
    input_start_jump=float(np.abs(plan.positions[0]+applied+(0. if offset is None else offset)-x).max())
    dt = plan.dt_s
    limits = plan.limits
    pos_tol, rot_tol = limits.get('final_hand_position_m', .02), limits.get('final_hand_rotation_rad', .10)
    if position_tolerance_m is not None:
        pos_tol = float(position_tolerance_m)
    if rotation_tolerance_rad is not None:
        rot_tol = float(rotation_tolerance_rad)
    settle_s = limits.get('settle_timeout_s', 2.) if settle_s is None else settle_s
    if not settle:  # the path only: the caller measures the outcome itself
        settle_s = 0.
    rows = len(plan.positions)
    still_mode = bool(still is not None and correct and settle)
    total = rows if still_mode else rows + int(round(settle_s/dt))
    goal_p, goal_r = planned[-1]
    calm, periods, worst_bias, stopped = 0, 0, 0., False
    ready = settle_ready is None
    trace = []  # per correction update: frame, planned and measured position of the corrected point, step norm
    arrived = False
    omega = ARM_OMEGA/plan.time_scale
    speed_limit, acceleration_limit = ARM_SPEED/plan.time_scale, ARM_ACCEL/plan.time_scale**2
    bias_alpha = 1.-(1.-BIAS_ALPHA)**(1./plan.time_scale)
    error = None
    offset = np.zeros(3)
    def transformed_target(p, r, measured_p, measured_r):
        if pose_target_transform is None:
            return p, r
        target_p, target_r = pose_target_transform(p.copy(), r.copy(), measured_p.copy(), measured_r.copy())
        target_p, target_r = np.asarray(target_p, float), np.asarray(target_r, float)
        if (target_p.shape != (3,) or target_r.shape != (3, 3) or
                not np.isfinite(target_p).all() or not np.isfinite(target_r).all() or
                not np.allclose(target_r.T@target_r, np.eye(3), atol=1e-6) or np.linalg.det(target_r) <= 0.):
            raise ValueError('Transformed pose target must be a finite world XYZ and proper rotation matrix')
        return target_p, target_r
    k, cursor, paused_periods = 0, 0, 0
    while cursor < total:
        advancing = advance_when is None or cursor >= rows or bool(advance_when())
        paused_periods += not advancing
        i = min(cursor, rows - 1)
        row = plan.positions[i]
        if decay_initial_bias:
            phase = i/max(1, rows-1)
            blend = phase**3*(10.-15.*phase+6.*phase**2)
            bias = (1.-blend)*handoff_bias
        moving = cursor < rows - 1
        every = (path_correct_every or correction_every) if moving else correction_every
        if correct and k % every == 0:
            p_plan, r_plan = planned[i]
            speed = np.linalg.norm(p_plan - planned[max(i - every, 0)][0])/(every*dt)
            if not advancing:
                speed = 0.
            if speed < CORRECT_MAX_SPEED_MPS:
                if position_offset is not None:
                    offset = np.asarray(position_offset(), float)
                    if offset.shape != (3,) or not np.isfinite(offset).all():
                        raise ValueError('Measured position offset must be a finite world XYZ vector')
                    p_plan = p_plan + offset
                kin.set(robot.obs['floating_base_pose'], dict(zip(body_names, robot.obs['body_q'])))
                p_meas, r_meas = kin.hand_pose(side)
                p_plan, r_plan = transformed_target(p_plan, r_plan, p_meas, r_meas)
                jacobian = kin.jacobian(f'{side}_hand_base_link', names, point_h=point)
                correction_error = pose_error(p_plan, r_plan, p_meas, r_meas, control_point_h=point)
                correction_error[:3] = weights @ correction_error[:3]
                if position_error_transform is not None:
                    adjusted = np.asarray(position_error_transform(correction_error[:3].copy()), float)
                    if adjusted.shape != (3,) or not np.isfinite(adjusted).all():
                        raise ValueError('Transformed position error must be a finite world XYZ vector')
                    correction_error[:3] = adjusted
                row_weights = np.r_[np.ones(3), np.full(3, point_rot_weight if point is not None else 1.)]
                step = dls_step(jacobian*row_weights[:, None], correction_error*row_weights)
                planned_point = p_plan if point is None else p_plan+r_plan @ point
                measured_point = p_meas if point is None else p_meas+r_meas @ point
                trace.append([k, *np.round(planned_point, 4).tolist(), *np.round(measured_point, 4).tolist(),
                              round(float(np.linalg.norm(step)), 4)])
                phase_gain = path_gain if moving and path_gain is not None else gain
                update_gain = phase_gain/plan.time_scale*(1. if main_servo else every/CORRECT_EVERY)
                bias = np.clip(bias + update_gain*step, -BIAS_LIMIT_RAD, BIAS_LIMIT_RAD)
        applied += bias_alpha*(bias - applied)
        target = row + applied
        feed = np.clip((plan.positions[min(i + 1, rows - 1)] - row)/dt, -speed_limit, speed_limit)
        if not advancing:
            feed = np.zeros_like(feed)
        a = np.clip(omega**2*(target - x) + 2.*omega*(feed - v), -acceleration_limit, acceleration_limit)
        v = np.clip(v + a*dt, -speed_limit, speed_limit)
        x = x + v*dt
        q29[arm_idx] = x
        v29 = np.zeros_like(q29)
        v29[arm_idx] = v
        robot.command(mode=held.get('mode', 0), height=held.get('height'), upper_body=q29.copy(),
                      upper_body_velocity=v29)
        if streamed_upper_body and getattr(robot, '_motion', None) is not None:
            robot.send_command_now()
        if input_correction is not None and hasattr(input_correction, 'submitted'):
            input_correction.submitted(q29.copy(), v29.copy())
        env.control_period(1)
        periods += 1
        if stop is not None and stop():
            stopped = True
            break
        worst_bias = max(worst_bias, float(np.abs(applied).max()))
        check_arrival = (arrival_check is not None and k % CORRECT_EVERY == 0
                         and (not arrival_after_path or i >= rows-1))
        if cursor >= rows - 1 or check_arrival:
            kin.set(robot.obs['floating_base_pose'], dict(zip(body_names, robot.obs['body_q'])))
            p_meas, r_meas = kin.hand_pose(side)
            target_p, target_r = transformed_target(goal_p + offset, goal_r, p_meas, r_meas)
            error = pose_error(target_p, target_r, p_meas, r_meas, control_point_h=point)
            if check_arrival and arrival_check():
                robot.command(mode=held.get('mode', 0), height=held.get('height'), upper_body=q29.copy(),
                              upper_body_velocity=np.zeros_like(q29))
                arrived = True
                break
            inside = (arrival_check is None and cursor >= rows-1 and
                      np.linalg.norm(error[:3]) <= pos_tol and np.linalg.norm(error[3:]) <= rot_tol)
            calm = calm + 1 if inside else 0
            ready = settle_ready is None or bool(settle_ready())
            if calm >= SETTLE_CALM_PERIODS and ready:
                break
        cursor += advancing
        k += 1
    reached = arrived or calm >= SETTLE_CALM_PERIODS
    rests = []
    if still_mode and not stopped and not arrived:
        cfg = dict(STILL_DEFAULTS, **still)
        # the rests' own limits (still.position_tolerance_m / rotation_tolerance_rad), e.g. a grasp slide corrected
        # only when it lands far enough off for the window
        pos_tol = float(cfg.get('position_tolerance_m', pos_tol))
        rot_tol = float(cfg.get('rotation_tolerance_rad', rot_tol))
        row, n_win = plan.positions[-1], max(1, int(round(cfg['window_s']/dt)))
        ramp_n = max(1, int(round(cfg['ramp_s']/dt)))
        history, waited, ramp_k, start = [], 0, None, applied.copy()
        reached = False
        while True:
            if ramp_k is not None:  # the correction moved in with a smooth step
                ramp_k += 1
                f = ramp_k/ramp_n
                applied = start + f*f*(3. - 2.*f)*(bias - start)
                if ramp_k >= ramp_n:
                    ramp_k, history, waited = None, [], 0
            else:
                applied += bias_alpha*(bias - applied)
            a = np.clip(omega**2*(row + applied - x) - 2.*omega*v, -acceleration_limit, acceleration_limit)
            v = np.clip(v + a*dt, -speed_limit, speed_limit)
            x = x + v*dt
            q29[arm_idx] = x
            v29 = np.zeros_like(q29)
            v29[arm_idx] = v
            robot.command(mode=held.get('mode', 0), height=held.get('height'), upper_body=q29.copy(),
                          upper_body_velocity=v29)
            env.control_period(1)
            periods += 1
            worst_bias = max(worst_bias, float(np.abs(applied).max()))
            if stop is not None and stop():
                stopped = True
                break
            if ramp_k is not None:
                continue
            waited += 1
            kin.set(robot.obs['floating_base_pose'], dict(zip(body_names, robot.obs['body_q'])))
            p_meas, r_meas = kin.hand_pose(side)
            # the arm still lags the ramp's end: joint speeds under SONIC's sway (0.05-0.15 rad/s) and a rest measured
            # 0.12 s after the ramp left the correction unseen
            history.append(p_meas + (r_meas @ point if point is not None else 0.))
            rest = len(history) > n_win and waited*dt >= cfg['min_wait_s'] and \
                float(np.linalg.norm(history[-1] - history[-1 - n_win]))/(n_win*dt) < cfg['speed_mps']
            if not (rest or waited*dt >= cfg['max_wait_s']):
                continue
            target_p, target_r = transformed_target(goal_p + offset, goal_r, p_meas, r_meas)
            error = pose_error(target_p, target_r, p_meas, r_meas, control_point_h=point)
            reached = bool(np.linalg.norm(error[:3]) <= pos_tol and np.linalg.norm(error[3:]) <= rot_tol)
            rests.append(dict(wait_s=round(waited*dt, 2), rested=bool(rest),
                              error_m=round(float(np.linalg.norm(error[:3])), 4),
                              error_rad=round(float(np.linalg.norm(error[3:])), 4)))
            if reached or len(rests) > cfg['corrections']:
                break
            jacobian = kin.jacobian(f'{side}_hand_base_link', names, point_h=point)
            row_weights = np.r_[np.ones(3), np.full(3, point_rot_weight if point is not None else 1.)]
            step = dls_step(jacobian*row_weights[:, None], error*row_weights)
            start, ramp_k = applied.copy(), 0
            bias = np.clip(bias + cfg['gain']*step, -BIAS_LIMIT_RAD, BIAS_LIMIT_RAD)
    if error is None:
        kin.set(robot.obs['floating_base_pose'], dict(zip(body_names, robot.obs['body_q'])))
        p_meas, r_meas = kin.hand_pose(side)
        target_p, target_r = transformed_target(goal_p + offset, goal_r, p_meas, r_meas)
        error = pose_error(target_p, target_r, p_meas, r_meas, control_point_h=point)
    if not reached and settle and not stopped:
        _notice(env, f'{side} reach: hand {1e3*np.linalg.norm(error[:3]):.0f} mm / '
                     f'{math.degrees(np.linalg.norm(error[3:])):.1f} deg from the goal after '
                     + (f'{len(rests)} still rests' if still_mode else f'{settle_s:.1f} s settle'))
    outcome = dict(reached=reached, stopped_on_arrival=arrived, time_scale=plan.time_scale,
                position_error_m=float(np.linalg.norm(error[:3])),
                rotation_error_rad=float(np.linalg.norm(error[3:])), periods=periods, path_rows=rows,
                max_bias_rad=worst_bias, bias=bias.tolist(), command=dict(zip(names, x.tolist())), trace=trace,
                reference_offset_rad=None if offset is None else offset.tolist(),
                decay_reference_offset=bool(decay_reference_offset),
                bias_velocity_reference=bool(bias_velocity_reference),
                initial_reference_velocity_rad_s=None if initial_velocity is None else initial_v.tolist(),
                nominal_reference_trace=nominal_trace,
                correction_space=getattr(input_correction,'correction_space','sonic_input_model') if input_correction is not None else
                    'joint' if joint_space_correction else 'cartesian',
                input_start_jump_rad=input_start_jump,
                planned_start=np.round(planned[0][0], 4).tolist(), planned_end=np.round(goal_p, 4).tolist(),
                start_jump_rad=start_jump, max_row_step_rad=row_step, stopped=stopped)
    if decay_initial_bias:
        outcome['initial_bias_decayed'] = True
    if still_mode:
        outcome['still'] = rests
    if point is not None:
        outcome.update(control_point_h=point.tolist(), hand_base_position_error_m=float(np.linalg.norm(target_p-p_meas)))
    if position_offset is not None or pose_target_transform is not None:
        outcome['nominal_position_error_m'] = float(np.linalg.norm(goal_p-p_meas))
    if pose_target_transform is not None:
        outcome['nominal_rotation_error_rad'] = float(np.linalg.norm(pose_error(goal_p,goal_r,p_meas,r_meas)[3:]))
    if advance_when is not None:
        outcome['contact_wait_periods'] = paused_periods
    return outcome


def reach_hand(env, side: str, hand_pose, *, exclude=(), speed_mps: float = REACH_SPEED_MPS, correct: bool = True,
               gain: float = CORRECT_GAIN, initial_bias=None, clearance_m: float = TRANSIT_CLEARANCE_M) -> dict:
    """Plan and execute one reach (``plan_reach`` then ``execute_reach``). A failed plan returns
    ``dict(planned=False, status=...)`` with the robot unmoved."""
    plan = plan_reach(env, side, hand_pose, speed_mps=speed_mps, exclude=exclude, clearance_m=clearance_m)
    if not plan.success:
        return dict(planned=False, status=plan.status, planning_wall_time_s=plan.planning_wall_time_s)
    outcome = execute_reach(env, plan, correct=correct, gain=gain, initial_bias=initial_bias)
    return dict(outcome, planned=True, status=plan.status, planning_wall_time_s=plan.planning_wall_time_s)


__all__ = ['ArmKinematics', 'ArmPlanner', 'Box', 'CollisionShapes', 'ReachPlan', 'arm_joint_names', 'arm_planner',
           'collision_boxes', 'collision_shapes', 'env_native_state', 'execute_reach', 'joint_plan', 'line_plan',
           'measured_joints', 'motion_action', 'native_state', 'pad_boxes', 'plan_joints', 'plan_line', 'plan_metrics',
           'plan_reach', 'planning_boxes', 'planning_snapshot', 'pose7', 'reach_duration', 'reach_hand',
           'rotation_to_quat_xyzw']
