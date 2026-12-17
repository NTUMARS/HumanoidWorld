"""Hanging garments as one-way VBD cloth beside the robot's MuJoCo solver, reduced to what a task needs to take a
garment off its stand, carry it and put it down.

A scene definition's ``garments`` entries (a task layout's ``add_garments``, runtime/task_scene_layout.py) each name a
portable physics file (evaluation/runners/task_data/a4/tools/scene/build_garment.py: a coarse 600-vertex mesh at its
settled hang, the package's linen material with the measured mass, the stiffened gathered top, the stand's hook and
tubes; all in the stand instance's frame) and the scene instance (``stand``) of the stand it hangs on.

Physics: MuJoCo steps every rigid body on the full model (native order, as SONIC requires); VBD then moves the
particles against the bodies' new poses, once per physics tick. One-way coupling, as Newton's robot-cloth example:
the 0.3 kg garment does not push back on the robot.

What is NOT physical here (say so when reporting):

- ``frozen``: a garment is not simulated until a hand comes within ``wake_distance_m`` (its particles inactive).
- the hook rail: a hanging garment does not hang by contact (the
  2.5 cm coarse edges slide off the 6 mm branch). Its top vertices (the file's pins) are placed after every cloth step
  at their hung rest plus the top's mean lift (perpendicular to the branch, never below it) and mean slide (towards
  the tip, with a position-level Coulomb friction while it rests on the branch); the hook bunch rides along. The
  garment is ``free`` once every top vertex has cleared the branch's top or passed its tip: the hand must lift it
  and pull it out. Touching, holding or pulling it down does not release it.
- the grip pin: with one-way
  coupling a closing hand meets no cloth and squeezes the fabric out of the pinch. Once a hand holds the garment
  (thumb or palm against a finger, mean contact normals ``pinch_opposition_deg`` apart, index and middle closed past
  ``hold_closure``, through ``hold_checks`` checks), the particles then in contact with both sides become kinematic in
  the palm's frame; they are released when that hand opens below ``hold_closure``. No load limit.
- hand depenetration: after each cloth step a simulated particle inside a hand collision hull is put back outside it.

Not modelled: the face pass of the hand depenetration, the edge pass
against the stand's tubes (tube_edge_clear), contact between two garments, the hamper's cloth walls. Cloth contact
uses cloth-only copies of the robot's collision hulls (no COLLIDE_SHAPES), so provisioning their SDFs cannot change a
rigid contact (Newton routes a rigid pair to its SDF path when both shapes carry one).

Cost: the step is GPU-launch bound (one kernel launch per VBD iteration and colour group). The cloth steps once per
``every`` solver calls (the task's physics substeps: once per 5 ms tick) and is replayed inside Isaac Lab's outer CUDA
graph, frozen or not; the host-side checks (``update``) run every ``check_every`` physics steps from SceneManager.step.
"""
from dataclasses import dataclass, field
import json

import numpy as np
import warp as wp

from humanoid_newton.runtime.task_scene_layout import GARMENT_FIELDS

FROZEN, HANGING, FREE = 'frozen', 'hanging', 'free'
HAND_PARTS = ('thumb', 'index', 'middle', 'ring', 'pinky', 'base_link')  # INSPIRE link name stems, palm last
HOOK_FRICTION = .4          # linen on the stand's painted steel tube
HOOK_LIFT_FREE_M = .01      # lifted further than this the top is off the branch and slides freely
HOOK_REST_PRESS_M = .0006   # the resting top's pressed displacement per cloth step standing for its weight
HOOK_CLOTH_MU = .65         # the stand's cloth contact friction (the garment package's value)
SOFT_CONTACT_MARGIN_M = .008

def is_robot(label):
    """Robot shape and body labels start with 'g1/' (MJCF import) or contain '/g1/' (USD paths)."""
    return label.startswith('g1/') or '/g1/' in label


@dataclass
class Garment:
    name: str
    stand: str                  # the scene instance of the stand it hangs on
    rest: np.ndarray            # (n, 3) rest shape, world
    points: np.ndarray          # (n, 3) settled hang, world: the start
    faces: np.ndarray
    edges: np.ndarray           # (e, 4) bending elements, garment-local vertex indices (-1: boundary)
    tri_materials: np.ndarray
    edge_bending: np.ndarray
    edge_rest_angle: np.ndarray
    body_edge_bending: np.ndarray       # the bending before the gathered top was stiffened (relax_top_free)
    body_edge_rest_angle: np.ndarray
    pins: np.ndarray            # garment-local top vertices the hook rail carries and judges by
    bunch: np.ndarray           # the gathered top beyond them, riding along
    hook_start: np.ndarray      # the hook's branch, world
    hook_end: np.ndarray
    hook_radius_m: float
    capsules: list              # the stand's tubes: (a, b, radius), world
    hook_mesh: tuple            # the stand's exact mesh round the hook: (vertices world, faces)
    cfg: dict                   # the garment package's physics values
    mass_kg: float
    source: str = ''            # the garment's name in its package (its display prim on the stand, its texture)
    colliders: list = field(default_factory=list)  # scene object names whose collision shapes the cloth meets
    collider_skip: list = field(default_factory=list)  # ... but not the shapes whose label holds one of these
    friction: float = 1.        # the model's soft contact friction (hand-cloth friction, not calibrated)
    iterations: int = 12
    floor_z_m: float | None = 0.
    body_contact: bool = True   # cloth meets every robot link, not only the hands
    wake_distance_m: float = .10
    pinch_opposition_deg: float = 110.
    hold_checks: int = 3
    hold_closure: float = .25
    check_every: int = 10
    grip_pin: bool = True
    pin_rule: str = 'both'      # the particles a confirmed hold pins: 'both' (in contact with the thumb side and the
                                # finger side at once; with edge and face contact records) or 'either' (every particle
                                # the closed hand touches: with vertex contact alone 'both' found 1-3 particles, and
                                # the garment stretched from them instead of leaving its hook)
    hand_depenetrate: bool = True
    relax_top_free: bool = True
    full_surface_contact: bool = True
    # With full_surface_contact: the shapes the cloth's edges and faces meet too: 'all' or 'hands' (the hand
    # links only; the stand's tubes, the other robot links and the floor then meet the vertices alone, a third of
    # the edge and face pairs: fingers are what passes between the vertices of a 2.6 cm mesh)
    surface_contact_shapes: str = 'all'
    # The grasp without the grip pin. True:
    # the fingers stall on the cloth the hand squeezes (hand_feedback.ClampFeedback: of the cloth's contact forces
    # only the share the hand's other links press back through the cloth reaches the fingers, as an inelastic
    # self-locking stall at the motors' torque), so the closed hand holds the fabric with its motors' force and VBD's
    # contact friction carries the garment. The hold is then that squeeze (GarmentSolver.hold): its friction can
    # carry the garment's weight. False: the hand does not feel the cloth (the grip pin holds it).
    clamp_stall: bool = False
    # (edge, face, line search) iterations of Newton's edge / face contact search (full_surface_contact); None: its
    # own (24, 24, 16), with which a hand in the cloth costs 3.4-3.7 ms of each physics tick. Newton's own note: the
    # edge search is accurate, the face search's error falls as 1 / iterations. Measured on recorded hand contacts
    # against Newton's own counts: (12, 8, 8) searches in 1.0 ms, the pressing records' depth 0.03-0.05 mm off on
    # average, their summed penalty force 0-16 % lower; (16, 12, 12) in 1.6 ms, 0.01-0.03 mm, 3-12 % lower.
    surface_contact_iters: tuple | None = None
    start: int = 0              # particle interval in the model
    tri_start: int = 0
    edge_start: int = 0

    @property
    def stop(self):
        return self.start + len(self.points)


def load_garments(definition, repo_root=None):
    """The scene definition's ``garments`` with their physics files placed by their stand instance's pose."""
    from scipy.spatial.transform import Rotation
    from humanoid_newton.runtime.project_catalog import REPO_ROOT
    root = REPO_ROOT if repo_root is None else repo_root
    instances = {i['name']: i for key in ('instances', 'fixed_objects') for i in definition.get(key, [])}
    garments = []
    for spec in definition.get('garments', []):
        if spec['stand'] not in instances:
            raise ValueError(f"Garment {spec['name']}: no scene instance {spec['stand']!r} to hang on")
        stand = instances[spec['stand']]
        rotation = Rotation.from_euler('xyz', stand['rotation_deg'], degrees=True).as_matrix()
        translation = np.asarray(stand['position_m'], float)

        def world(x):
            return np.asarray(x, float)@rotation.T + translation
        with np.load(root/spec['file'], allow_pickle=False) as data:
            d = {k: np.asarray(data[k]) for k in data.files}
        options = {k: v for k, v in spec.items() if k in GARMENT_FIELDS - {'name', 'file', 'stand'}}
        garments.append(Garment(
            name=spec['name'], stand=spec['stand'], rest=world(d['rest']), points=world(d['start']),
            faces=d['faces'].astype(np.int32), edges=d['edges'].astype(np.int32),
            tri_materials=d['tri_materials'].astype(float), edge_bending=d['edge_bending'].astype(float),
            edge_rest_angle=d['edge_rest_angle'].astype(float), body_edge_bending=d['body_edge_bending'].astype(float),
            body_edge_rest_angle=d['body_edge_rest_angle'].astype(float), pins=d['pins'].astype(int),
            bunch=d['bunch'].astype(int), hook_start=world(d['hook_start']), hook_end=world(d['hook_end']),
            hook_radius_m=float(d['hook_radius_m']),
            capsules=[(world(a), world(b), float(r)) for a, b, r in zip(d['capsule_a'], d['capsule_b'], d['capsule_radius_m'])],
            hook_mesh=(world(d['hook_mesh_vertices']), d['hook_mesh_faces'].astype(np.int32)),
            cfg=json.loads(str(d['cfg'])), mass_kg=float(d['mass_kg']), source=str(d['name']), **options))
    return garments


def _body_frame(builder, name):
    """A scene prop's body and (world point -> body frame, world direction quaternion -> body frame) at the build
    pose; (-1, identity) for a static prop."""
    from scipy.spatial.transform import Rotation
    ids = [i for i, label in enumerate(builder.body_label) if f'/objects/{name}/' in label + '/']
    if len(ids) != 1:
        return -1, Rotation.identity(), np.zeros(3)
    pose = np.asarray(builder.body_q[ids[0]], float)
    return ids[0], Rotation.from_quat(pose[3:7]), pose[:3]


def add_garments(builder, garments):
    """The cloth (frozen at its hang), the cloth-only colliders and the cloth collision flags."""
    import newton
    from scipy.spatial.transform import Rotation
    collide, rigid = int(newton.ShapeFlags.COLLIDE_PARTICLES), int(newton.ShapeFlags.COLLIDE_SHAPES)
    meshes = (newton.GeoType.MESH, newton.GeoType.CONVEX_MESH)
    kept = sorted({f'/objects/{name}/' for g in garments for name in g.colliders})
    body_contact = any(g.body_contact for g in garments)
    cloth_cfg = builder.default_shape_cfg.copy()
    cloth_cfg.density = 0.                       # a second contact representation: no mass on the body
    cloth_cfg.has_shape_collision, cloth_cfg.has_particle_collision = False, True
    cloth_cfg.is_visible = False
    skipped = sorted({fragment for g in garments for fragment in g.collider_skip})
    counts = dict(hand=0, body=0, prop=0)
    cloth_only = []
    links = {}  # robot body -> (label, friction, the vertices of its collision meshes in the body frame)
    for i, label in enumerate(list(builder.shape_label)):
        flags = int(builder.shape_flags[i])
        robot = is_robot(label)
        hand = robot and '_hand_' in label
        prop = any(fragment in label + '/' for fragment in kept) and not any(fragment in label for fragment in skipped)
        meets = bool(flags & collide) and bool(flags & rigid) and (hand or (robot and body_contact) or prop)
        mesh = builder.shape_type[i] in meshes
        if meets and robot and mesh:
            # the robot's links: one hull per link over its collision meshes (the INSPIRE hands carry about five per
            # link; every shape costs a pair with every particle, edge and triangle)
            xf = np.asarray(builder.shape_transform[i], float)
            v = Rotation.from_quat(xf[3:7]).apply(np.asarray(builder.shape_source[i].vertices, float)
                                                  *np.asarray(builder.shape_scale[i], float)) + xf[:3]
            entry = links.setdefault(int(builder.shape_body[i]), [label, float(builder.shape_material_mu[i]), []])
            entry[2].append(v)
            counts['hand' if hand else 'body'] += 1
        elif meets and prop and mesh:
            # a cloth-only copy of the hull MuJoCo collides (module docstring); the original leaves the cloth contact
            cfg = cloth_cfg.copy()
            cfg.mu = float(builder.shape_material_mu[i])
            cloth_only.append(builder.add_shape_mesh(
                builder.shape_body[i], xform=builder.shape_transform[i], mesh=builder.shape_source[i].compute_convex_hull(),
                scale=builder.shape_scale[i], cfg=cfg, label=label + '/cloth_contact'))
            builder.shape_force_sdf[cloth_only[-1]] = True
            counts['prop'] += 1
        elif meets and prop:
            counts['prop'] += 1  # a primitive: it meets the cloth as it is (no SDF involved)
            continue
        builder.shape_flags[i] = flags & ~collide
    from scipy.spatial import ConvexHull
    for body, (label, mu, vertices) in sorted(links.items()):
        points = np.concatenate(vertices)
        hull = ConvexHull(points)
        used, inverse = np.unique(hull.simplices, return_inverse=True)
        v, f = points[used], inverse.reshape(-1, 3)
        # outward winding (ConvexHull does not orient its simplices)
        normals = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
        flip = np.einsum('ij,ij->i', normals, v[f].mean(1) - v.mean(0)) < 0
        f[flip] = f[flip][:, ::-1]
        cfg = cloth_cfg.copy()
        cfg.mu = mu
        cloth_only.append(builder.add_shape_mesh(body, xform=wp.transform_identity(),
                                                 mesh=newton.Mesh(v.astype(np.float32), f.ravel().astype(np.int32)),
                                                 cfg=cfg, label=builder.body_label[body] + '/cloth_contact'))
        builder.shape_force_sdf[cloth_only[-1]] = True
    cfg = cloth_cfg.copy()
    cfg.mu = HOOK_CLOTH_MU
    for g in garments:
        body, rot, pos = _body_frame(builder, g.stand)

        def local(point, quat=None):
            p = rot.inv().apply(np.asarray(point, float) - pos)
            q = (rot.inv()*Rotation.from_quat(quat)).as_quat() if quat is not None else [0., 0., 0., 1.]
            return wp.transform(wp.vec3(*map(float, p)), wp.quat(*map(float, q)))
        for k, (a, b, radius) in enumerate(g.capsules):  # the stand's tubes: vertices, edges and faces
            q = Rotation.align_vectors([(b - a)/np.linalg.norm(b - a)], [[0., 0., 1.]])[0].as_quat()  # capsule axis z
            cloth_only.append(builder.add_shape_capsule(body, xform=local((a + b)/2, q), radius=radius,
                                                        half_height=float(np.linalg.norm(b - a)/2), cfg=cfg,
                                                        label=f'{g.name}/stand_capsule_{k:02d}'))
        vertices, faces = g.hook_mesh  # the exact mesh round the hook, where the rail moves the top: vertices only
        shape = builder.add_shape_mesh(body, xform=wp.transform_identity(),
                                       mesh=newton.Mesh(rot.inv().apply(vertices - pos).astype(np.float32),
                                                        faces.ravel().astype(np.int32)),
                                       cfg=cfg, label=f'{g.name}/hook_mesh')
        builder.shape_sdf_target_voxel_size[shape] = .001   # as the package builds it: 1 mm voxels, +-1.5 cm band
        builder.shape_sdf_max_resolution[shape] = None
        builder.shape_sdf_narrow_band_range[shape] = (-.015, .015)
        cloth_only.append(shape)
        if g.floor_z_m is not None:  # the floor as a cloth-only slab (the room's floor collision is a mesh)
            centre = np.r_[g.points[:, :2].mean(0), g.floor_z_m - .05]
            cloth_only.append(builder.add_shape_box(-1, xform=wp.transform(wp.vec3(*map(float, centre)), wp.quat_identity()),
                                                    hx=30., hy=30., hz=.05, cfg=cloth_cfg, label=f'{g.name}/floor'))
    for shape in cloth_only:
        builder.shape_flags[shape] = (int(builder.shape_flags[shape]) | collide) & ~rigid
    active = int(newton.ParticleFlags.ACTIVE)
    for g in garments:
        g.start, g.tri_start, g.edge_start = builder.particle_count, len(builder.tri_indices), len(builder.edge_indices)
        tri = g.rest[g.faces]
        area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1).sum()/2
        c = g.cfg
        builder.add_cloth_mesh(pos=wp.vec3(), rot=wp.quat_identity(), scale=1., vel=wp.vec3(),
                               vertices=g.rest.tolist(), indices=g.faces.ravel().tolist(), density=g.mass_kg/area,
                               tri_ke=c['tri_ke'], tri_ka=c['tri_ka'], tri_kd=c['tri_kd'], edge_ke=c['edge_ke'],
                               edge_kd=c['edge_kd'], particle_radius=c['particle_radius_m'], label=g.name)
        edges = np.asarray(builder.edge_indices[g.edge_start:], np.int64)
        edges = np.where(edges >= 0, edges - g.start, -1)
        if (len(builder.tri_indices) - g.tri_start != len(g.faces) or edges.shape != g.edges.shape
                or not np.array_equal(edges, g.edges)):
            raise RuntimeError(f'Garment {g.name}: the builder made other elements than its physics file holds')
        for i, material in enumerate(g.tri_materials):   # the file's per-element materials (the stiffened top)
            builder.tri_materials[g.tri_start + i] = tuple(map(float, material))
        for i, (bending, angle) in enumerate(zip(g.edge_bending, g.edge_rest_angle)):
            builder.edge_bending_properties[g.edge_start + i] = tuple(map(float, bending))
            builder.edge_rest_angle[g.edge_start + i] = float(angle)
        for i, p in enumerate(g.points):  # the settled hang instead of the rest shape, frozen until a hand comes near
            builder.particle_q[g.start + i] = wp.vec3(*map(float, p))
            builder.particle_flags[g.start + i] = int(builder.particle_flags[g.start + i]) & ~active
    builder.color()
    print(f'Garments: {", ".join(g.name for g in garments)}; cloth meets {len(links)} robot links (hulls over '
          f'{counts["hand"]} hand and {counts["body"]} other collision meshes) and {counts["prop"]} prop shapes; '
          f'{len(cloth_only)} cloth-only shapes added', flush=True)


# hook rail (rigid top) ----------------------------------------------------------------------------------------------

@wp.func
def _stand_motion(body_q: wp.array[wp.transform], body: int, build_inv: wp.transform):
    """The stand's motion since the build (current pose x build pose^-1); identity without a stand body."""
    if body < 0:
        return wp.transform_identity()
    return wp.transform_multiply(body_q[body], build_inv)


@wp.kernel
def _hook_top_motion(particles: wp.array[wp.int32], garment: wp.array[wp.int32], hanging: wp.array[wp.int32],
                     rest: wp.array[wp.vec3], axis: wp.array[wp.vec3], up: wp.array[wp.vec3], slid: wp.array[float],
                     q: wp.array[wp.vec3], body_q: wp.array[wp.transform], body: wp.array[wp.int32],
                     build_inv: wp.array[wp.transform], lift: wp.array[float], slide: wp.array[float],
                     press: wp.array[float]):
    """Per top vertex its lift off the branch (signed), its slide demand along the branch and its press onto it,
    summed per garment: the gathered top moves as one piece by the means."""
    i = wp.tid()
    g = garment[i]
    if hanging[g] == 0:
        return
    frame = _stand_motion(body_q, body[g], build_inv[g])
    a, u = wp.transform_vector(frame, axis[i]), wp.transform_vector(frame, up[i])
    d = q[particles[i]] - wp.transform_point(frame, rest[i])
    w_raw = wp.dot(d, u)
    side = d - wp.dot(d, a)*a - w_raw*u
    raw = wp.dot(d, a) - slid[i]
    pressed = wp.max(wp.sqrt(w_raw*w_raw + wp.dot(side, side)), HOOK_REST_PRESS_M)
    wp.atomic_add(lift, g, w_raw)
    wp.atomic_add(slide, g, raw)
    wp.atomic_add(press, g, pressed)


@wp.kernel
def _hook_top_resolve(count: wp.array[float], lift: wp.array[float], slide: wp.array[float], press: wp.array[float],
                      s_mean: wp.array[float], mu: float):
    """Per garment: the top's slide this step = its mean demand less ``mu`` times its mean press while it rests on the
    branch (position-level Coulomb friction on the piece as a whole), never back past the hung rest."""
    g = wp.tid()
    if count[g] == 0.:
        return
    net = slide[g]/count[g]
    if lift[g]/count[g] < HOOK_LIFT_FREE_M:
        net = wp.sign(net)*wp.max(wp.abs(net) - mu*press[g]/count[g], 0.)
    s = wp.max(s_mean[g] + net, 0.)
    s_mean[g] = s
    slide[g] = s*count[g]


@wp.kernel
def _hook_top_apply(particles: wp.array[wp.int32], garment: wp.array[wp.int32], hanging: wp.array[wp.int32],
                    rest: wp.array[wp.vec3], axis: wp.array[wp.vec3], up: wp.array[wp.vec3], lift: wp.array[float],
                    slide: wp.array[float], count: wp.array[float], slid: wp.array[float], q: wp.array[wp.vec3],
                    qd: wp.array[wp.vec3], body_q: wp.array[wp.transform], body: wp.array[wp.int32],
                    build_inv: wp.array[wp.transform]):
    """Every carried vertex of a hanging garment at its hung rest plus the top's mean slide and mean lift (never
    below the branch); no sideways motion; velocities keep only the allowed directions."""
    i = wp.tid()
    g = garment[i]
    if hanging[g] == 0:
        return
    p = particles[i]
    frame = _stand_motion(body_q, body[g], build_inv[g])
    a, u = wp.transform_vector(frame, axis[i]), wp.transform_vector(frame, up[i])
    s, w = wp.max(slide[g]/count[g], 0.), wp.max(lift[g]/count[g], 0.)
    slid[i] = s
    q[p] = wp.transform_point(frame, rest[i]) + s*a + w*u
    v = qd[p]
    vs, vw = wp.dot(v, a), wp.dot(v, u)
    if s == 0.:
        vs = wp.max(vs, 0.)
    if w == 0.:
        vw = wp.max(vw, 0.)
    qd[p] = vs*a + vw*u


@wp.kernel
def _grip_pin(body: wp.array[wp.int32], local: wp.array[wp.vec3], previous: wp.array[wp.vec3],
              body_q: wp.array[wp.transform], dt: float, q: wp.array[wp.vec3], qd: wp.array[wp.vec3]):
    """Pinned particles at their place in the palm's frame, with the finite-difference velocity of that place."""
    p = wp.tid()
    b = body[p]
    if b < 0:
        return
    x = wp.transform_point(body_q[b], local[p])
    qd[p] = (x - previous[p])/dt
    q[p] = x
    previous[p] = x


@wp.kernel
def _hand_depenetrate(planes: wp.array[wp.vec4], start: wp.array[wp.int32], body: wp.array[wp.int32],
                      bound: wp.array[wp.vec4], body_q: wp.array[wp.transform], radius: wp.array[float],
                      flags: wp.array[wp.int32], dt: float, q: wp.array[wp.vec3], qd: wp.array[wp.vec3]):
    """A simulated cloth particle found inside a hand collision hull leaves it by the shallowest face to its contact
    radius outside, its velocity taking the same correction. ``bound``: per hull a sphere round it (centre, radius;
    body frame): a particle outside the sphere is not in the hull, and its faces are not read (reading every face for
    every particle cost about 0.9 ms of each physics tick)."""
    p = wp.tid()
    if (flags[p] & 1) == 0:  # 1: newton.ParticleFlags.ACTIVE
        return
    x = q[p]
    x0 = x
    for s in range(body.shape[0]):
        X = body_q[body[s]]
        local = wp.transform_point(wp.transform_inverse(X), x)
        off = local - wp.vec3(bound[s][0], bound[s][1], bound[s][2])
        if wp.dot(off, off) > bound[s][3]*bound[s][3]:
            continue
        best = float(-1.0e9)
        n = wp.vec3(0.)
        for i in range(start[s], start[s + 1]):
            e = planes[i]
            h = e[0]*local[0] + e[1]*local[1] + e[2]*local[2] + e[3]
            if h > best:
                best = h
                n = wp.vec3(e[0], e[1], e[2])
        if best < 0.:  # inside every face: out through the shallowest
            x = wp.transform_point(X, local + n*(radius[p] - best))
    if x[0] != x0[0] or x[1] != x0[1] or x[2] != x0[2]:
        q[p] = x
        qd[p] = qd[p] + (x - x0)/dt


@wp.kernel
def _damp_air(qd: wp.array[wp.vec3], factor: float):
    i = wp.tid()
    qd[i] = qd[i]*factor


class GarmentSolver:
    """MuJoCo for the rigid model, VBD for the garments (module docstring). The solver interface Isaac Lab's Newton
    manager steps; unknown attributes go to the MuJoCo solver (status, contacts, data)."""

    def __init__(self, model, garments, rigid_kwargs, *, every=1):
        import newton
        from scipy.spatial.transform import Rotation
        if not garments or sum(len(g.points) for g in garments) != model.particle_count:
            raise RuntimeError('Garment particle coverage is incomplete')
        cfg = garments[0].cfg
        model.soft_contact_ke, model.soft_contact_kd = float(cfg['contact_stiffness']), float(cfg['contact_damping'])
        iters = garments[0].surface_contact_iters
        if iters is not None:
            # Newton passes these module constants to its edge / face contact kernels at each launch (no public
            # setting in this version); the garment scene's process runs one task
            import newton._src.geometry.soft_contacts_sdf as search
            names = ('SDF_EDGE_ITERS', 'SDF_FACE_ITERS', 'SDF_LS_ITERS')
            if len(iters) != 3 or not all(hasattr(search, name) for name in names):
                raise RuntimeError(f'surface_contact_iters {iters}: three counts for {names} of this Newton version')
            for name, value in zip(names, iters):
                setattr(search, name, int(value))
        model.soft_contact_mu, model.soft_contact_margin = float(garments[0].friction), SOFT_CONTACT_MARGIN_M
        self.model, self.garments = model, garments
        self.every, self._calls = max(1, int(every)), 0
        self.check_every = min(g.check_every for g in garments)
        self.forward_contacts = not rigid_kwargs.get('use_mujoco_contacts', True)
        self.rigid = newton.solvers.SolverMuJoCo(model, **rigid_kwargs)
        self.soft = newton.solvers.SolverVBD(
            model, iterations=max(g.iterations for g in garments), integrate_with_external_rigid_solver=True,
            particle_enable_self_contact=False,
            friction_epsilon=float(cfg.get('friction_velocity_regularization_m_s', .01)))
        self.drag = float(cfg.get('air_drag_rate_per_s', 0.))
        self.pipeline = self._pipeline(model, garments)
        self.cloth_contacts = self.pipeline.contacts()
        self.feedback = None
        self._tick = model.state()  # the bodies and particles at the tick's start: the cloth step's input
        device = model.device
        labels = list(model.body_label)
        # hands: palm body per side, shape -> side*len(HAND_PARTS) + part for hand links (-1 otherwise)
        self.palm = {side: [i for i, label in enumerate(labels) if is_robot(label) and label.endswith(f'/{side}_hand_base_link')]
                     for side in ('left', 'right')}
        self.hand_bodies = sorted(i for i, label in enumerate(labels) if is_robot(label) and '_hand_' in label)
        self.shape_part = np.full(model.shape_count, -1)
        for i, body in enumerate(model.shape_body.numpy()):
            label = labels[body] if body >= 0 else ''
            for side_index, side in enumerate(('left', 'right')):
                for part_index, part in enumerate(HAND_PARTS):
                    if is_robot(label) and f'/{side}_hand_{part}' in label:
                        self.shape_part[i] = side_index*len(HAND_PARTS) + part_index
        if any(g.clamp_stall for g in garments):
            from .hand_feedback import ClampFeedback
            piece = np.zeros(model.particle_count, np.int32)
            for k, g in enumerate(garments):
                piece[g.start:g.stop] = k
            self.feedback = ClampFeedback(model, self.soft, piece)
        # the hand's cloth contact friction (VBD mixes the cloth's and the shape's as their geometric mean)
        hand_mu = model.shape_material_mu.numpy()[self.shape_part >= 0]
        self.hand_mu = float(np.sqrt(model.soft_contact_mu*hand_mu.min())) if len(hand_mu) else 0.
        q_start, qd_start, upper = (model.joint_q_start.numpy(), model.joint_qd_start.numpy(),
                                    model.joint_limit_upper.numpy())
        self.fingers = {side: [(int(q_start[j]), float(upper[qd_start[j]])) for j, label in enumerate(model.joint_label)
                               if is_robot(label) and label.endswith((f'{side}_hand_index_joint', f'{side}_hand_middle_joint'))]
                        for side in ('left', 'right')}
        # hook rail rows: the pins (they decide), then the riders (the hook bunch)
        rows, riders, bodies, build_inv = [], [], [], []
        q0 = model.particle_q.numpy()
        body_q0 = model.body_q.numpy()
        self.stand_build = []
        for k, g in enumerate(garments):
            a = (g.hook_end - g.hook_start)/np.linalg.norm(g.hook_end - g.hook_start)
            u = np.array([0., 0., 1.]) - a[2]*a
            u /= np.linalg.norm(u)
            rows += [(g.start + int(p), k, q0[g.start + int(p)], a, u) for p in g.pins]
            riders += [(g.start + int(p), k, q0[g.start + int(p)], a, u) for p in g.bunch]
            ids = [i for i, label in enumerate(labels) if f'/objects/{g.stand}/' in label + '/']
            body = ids[0] if len(ids) == 1 else -1
            pose = body_q0[body] if body >= 0 else np.r_[0., 0., 0., 0., 0., 0., 1.]
            bodies.append(body)
            self.stand_build.append((Rotation.from_quat(pose[3:7]), np.asarray(pose[:3], float)))
            build_inv.append(wp.transform_inverse(wp.transform(wp.vec3(*map(float, pose[:3])), wp.quat(*map(float, pose[3:7])))))

        def table(items):
            return dict(particles=wp.array([r[0] for r in items], dtype=wp.int32, device=device),
                        garment=wp.array([r[1] for r in items], dtype=wp.int32, device=device),
                        rest=wp.array(np.array([r[2] for r in items], np.float32).reshape(-1, 3), dtype=wp.vec3, device=device),
                        axis=wp.array(np.array([r[3] for r in items], np.float32).reshape(-1, 3), dtype=wp.vec3, device=device),
                        up=wp.array(np.array([r[4] for r in items], np.float32).reshape(-1, 3), dtype=wp.vec3, device=device),
                        slid=wp.zeros(len(items), dtype=float, device=device))
        self.tops, self.riders = table(rows), table(riders) if riders else None
        n = len(garments)
        self.stand_body = wp.array(bodies, dtype=wp.int32, device=device)
        self.stand_bodies = bodies
        self.build_inv = wp.array(build_inv, dtype=wp.transform, device=device)
        self.hanging = wp.zeros(n, dtype=wp.int32, device=device)
        self.lift, self.slide, self.press, self.s_mean = (wp.zeros(n, dtype=float, device=device) for _ in range(4))
        self.count = wp.array([float(len(g.pins)) for g in garments], dtype=float, device=device)
        # grip pin: per particle the body it follows (-1: none), its place in that frame and its last position
        self.pin_body = wp.full(model.particle_count, -1, dtype=wp.int32, device=device)
        self.pin_local = wp.zeros(model.particle_count, dtype=wp.vec3, device=device)
        self.pin_previous = wp.zeros(model.particle_count, dtype=wp.vec3, device=device)
        self.hand_planes = self.hand_bounds = None
        if any(g.hand_depenetrate for g in garments):
            found = self._hand_planes(model)
            if found is not None:
                self.hand_planes, self.hand_bounds = found[:3], found[3]
        self.states = [FROZEN]*n
        self.held = [0]*n       # consecutive checks with thumb/palm-finger opposition
        self.grip = {}          # garment index -> (side, pinned particle indices)
        self.hold = {}          # clamp_stall: garment index -> the side whose clamp carries it
        self.clamp = {}         # clamp_stall: (garment index, side) -> the hand's squeeze at the latest check (dict)
        self._carry = {}        # clamp_stall: (garment index, side) -> consecutive checks carrying (+) or not (-)
        self.events = []        # state changes, pins and releases (dicts with time_s)
        self._start_bending = (model.edge_bending_properties.numpy().copy(), model.edge_rest_angle.numpy().copy())
        self._start_flags = model.particle_flags.numpy().copy()
        self._frozen_stand = [None]*n
        print(f'Garments: {n}, {model.particle_count} particles; {self.soft.iterations} VBD iterations per cloth step, one '
              f'cloth step per {self.every} solver steps; contact pairs {len(self.pipeline.soft_rigid_contact_pairs)} '
              f'particle, {len(self.pipeline.soft_edge_rigid_pairs)} edge, {len(self.pipeline.soft_face_rigid_pairs)} face',
              flush=True)

    def __getattr__(self, name):
        rigid = self.__dict__.get('rigid')
        if rigid is None:
            raise AttributeError(name)
        return getattr(rigid, name)

    @staticmethod
    def _pipeline(model, garments):
        """The cloth contact pipeline (no rigid pairs) over the shapes that collide with cloth; the stand's exact mesh
        round the hooks meets the vertices only."""
        import newton
        pipeline = newton.CollisionPipeline(
            model, broad_phase='explicit', shape_pairs_filtered=wp.empty(0, dtype=wp.vec2i, device=model.device),
            soft_contact_margin=SOFT_CONTACT_MARGIN_M, soft_contact_max=max(8192, min(262144, model.particle_count*32)),
            enable_rigid_soft_full_surface_contact=all(g.full_surface_contact for g in garments))
        keep = (model.shape_flags.numpy() & int(newton.ShapeFlags.COLLIDE_PARTICLES)) != 0
        surface = keep & np.array([not label.endswith('/hook_mesh') for label in model.shape_label])
        if any(g.surface_contact_shapes == 'hands' for g in garments):
            body_label = list(model.body_label)
            surface &= np.array([body >= 0 and is_robot(body_label[body]) and '_hand_' in body_label[body]
                                 for body in model.shape_body.numpy()])
        for name, shapes in (('soft_rigid_contact_pairs', keep), ('soft_edge_rigid_pairs', surface),
                             ('soft_face_rigid_pairs', surface)):
            pairs = getattr(pipeline, name).numpy().reshape(-1, 2)
            setattr(pipeline, name, wp.array(pairs[shapes[pairs[:, 1]]], dtype=wp.vec2i, device=model.device))
        pipeline._soft_rigid_contact_pair_count = len(pipeline.soft_rigid_contact_pairs)
        return pipeline

    @staticmethod
    def _hand_planes(model):
        """Face planes (n, d: n.x + d <= 0 inside, body frame) of every hand hull the cloth meets:
        (planes, first plane per hull + end, body per hull, a sphere round each hull: centre and radius), or None
        without hand shapes."""
        import newton
        from scipy.spatial import ConvexHull
        from scipy.spatial.transform import Rotation
        flags, shape_body = model.shape_flags.numpy(), model.shape_body.numpy()
        xf, scale = model.shape_transform.numpy(), model.shape_scale.numpy()
        labels = list(model.body_label)
        planes, start, bodies, bounds = [], [0], [], []
        for i in range(model.shape_count):
            source = model.shape_source[i]
            body = int(shape_body[i])
            if (body < 0 or not is_robot(labels[body]) or '_hand_' not in labels[body]
                    or not flags[i] & int(newton.ShapeFlags.COLLIDE_PARTICLES) or source is None
                    or not hasattr(source, 'vertices')):
                continue
            v = Rotation.from_quat(xf[i, 3:7]).apply(np.asarray(source.vertices, float)*scale[i]) + xf[i, :3]
            planes.extend(ConvexHull(v).equations)
            start.append(len(planes))
            bodies.append(body)
            centre = (v.min(0) + v.max(0))/2
            # a little wider than the vertices: the kernel's single precision must not leave a hull point outside
            bounds.append([*centre, float(np.linalg.norm(v - centre, axis=1).max())*1.001 + 1.e-5])
        if not bodies:
            return None
        device = model.device
        return (wp.array(np.asarray(planes, np.float32), dtype=wp.vec4, device=device),
                wp.array(np.asarray(start, np.int32), dtype=wp.int32, device=device),
                wp.array(np.asarray(bodies, np.int32), dtype=wp.int32, device=device),
                wp.array(np.asarray(bounds, np.float32), dtype=wp.vec4, device=device))

    # stepping (inside the manager's CUDA graph) ---------------------------------------------------------------------

    def step(self, state_in, state_out, control, contacts, dt):
        contacts = contacts if self.forward_contacts else None
        k = self._calls % self.every
        self._calls += 1
        self.rigid.step(state_in, state_out, control, contacts, dt)
        if k == 0:  # the tick's start: what the cloth step starts from
            wp.copy(self._tick.body_q, state_in.body_q)
            wp.copy(self._tick.body_qd, state_in.body_qd)
            wp.copy(self._tick.particle_q, state_in.particle_q)
            wp.copy(self._tick.particle_qd, state_in.particle_qd)
        if k < self.every - 1:  # the particles wait for the tick's last solver step
            wp.copy(state_out.particle_q, state_in.particle_q)
            wp.copy(state_out.particle_qd, state_in.particle_qd)
            return
        self._cloth_step(self._tick, state_out, control, dt*self.every)

    def _cloth_step(self, start, state, control, dt):
        """Cloth contacts at the tick's start, VBD against the bodies' poses at its end, then air drag, the hand
        depenetration, the hook rail and the grip pin."""
        model, device = self.model, self.model.device
        self.pipeline.collide(start, self.cloth_contacts)
        self.soft.step(start, state, control, self.cloth_contacts, dt)
        if self.feedback is not None:  # the cloth's contact wrench on each hand link, for finger_feedback
            self.feedback.harvest(start, state, self.cloth_contacts, dt)
        if self.drag:
            wp.launch(_damp_air, dim=model.particle_count, device=device,
                      inputs=[state.particle_qd, float(np.exp(-self.drag*dt))])
        if self.hand_planes is not None:
            wp.launch(_hand_depenetrate, dim=model.particle_count, device=device,
                      inputs=[*self.hand_planes, self.hand_bounds, state.body_q, model.particle_radius,
                              model.particle_flags, float(dt), state.particle_q, state.particle_qd])
        t = self.tops
        self.lift.zero_()
        self.slide.zero_()
        self.press.zero_()
        wp.launch(_hook_top_motion, dim=len(t['particles']), device=device,
                  inputs=[t['particles'], t['garment'], self.hanging, t['rest'], t['axis'], t['up'], t['slid'],
                          state.particle_q, state.body_q, self.stand_body, self.build_inv, self.lift, self.slide,
                          self.press])
        wp.launch(_hook_top_resolve, dim=len(self.garments), device=device,
                  inputs=[self.count, self.lift, self.slide, self.press, self.s_mean, HOOK_FRICTION])
        for rows in (t, self.riders):
            if rows is not None:
                wp.launch(_hook_top_apply, dim=len(rows['particles']), device=device,
                          inputs=[rows['particles'], rows['garment'], self.hanging, rows['rest'], rows['axis'], rows['up'],
                                  self.lift, self.slide, self.count, rows['slid'], state.particle_q, state.particle_qd,
                                  state.body_q, self.stand_body, self.build_inv])
        wp.launch(_grip_pin, dim=model.particle_count, device=device,
                  inputs=[self.pin_body, self.pin_local, self.pin_previous, state.body_q, float(dt), state.particle_q,
                          state.particle_qd])

    def finger_feedback(self, state, control, torques, dt):
        """With ``clamp_stall``: the clamped cloth's stall torques on the fingers into control.joint_f before the next
        step (env/robot.py apply_controls calls this every physics step, as for task b4's one-way soft volume).
        ``torques``: the INSPIRE motor torque per actuated hand joint name. Nothing while every garment is frozen (no
        cloth contact exists; the readbacks are saved)."""
        if self.feedback is None or (all(s == FROZEN for s in self.states) and not self.feedback._written):
            return
        self.feedback.apply(state, control, torques, dt)

    def warm_up(self, control, contacts, dt):
        """One tick on scratch states before the manager captures its graph and before the controller starts: the
        first step loads the cloth kernels (a capture cannot load modules; inside the first control period the
        compile outlasted SONIC's watchdog, as task b4's cushion did)."""
        a, b = self.model.state(), self.model.state()
        for _ in range(self.every):
            self.step(a, b, control, contacts, dt)
            a, b = b, a
        wp.synchronize()

    # host-side state machine (outside the graph: values only) -------------------------------------------------------

    def set_state(self, garment, state, time_s=None):
        """frozen: no particle simulated; hanging: all, the top on the hook rail; free: all, off the stand."""
        g = self.garments[garment]
        flags = self.model.particle_flags.numpy()
        if state == FROZEN:
            flags[g.start:g.stop] &= ~1
        else:
            flags[g.start:g.stop] |= 1
            pinned = self.pin_body.numpy()[g.start:g.stop] >= 0
            flags[g.start:g.stop][pinned] &= ~1
        self.model.particle_flags.assign(flags)
        hanging = self.hanging.numpy()
        hanging[garment] = int(state == HANGING)
        self.hanging.assign(hanging)
        if state != HANGING:
            for rows in (self.tops, self.riders):
                if rows is not None:
                    slid = rows['slid'].numpy()
                    slid[rows['garment'].numpy() == garment] = 0.
                    rows['slid'].assign(slid)
            s_mean = self.s_mean.numpy()
            s_mean[garment] = 0.
            self.s_mean.assign(s_mean)
        if state == FREE and g.relax_top_free:
            # the package stiffens the top band 12x with a rest shape folded over the branch, which holds the gathered
            # fold on the hook; off the hook linen bends as its body
            bending, angles = self.model.edge_bending_properties.numpy(), self.model.edge_rest_angle.numpy()
            e0, e1 = g.edge_start, g.edge_start + len(g.edges)
            bending[e0:e1], angles[e0:e1] = g.body_edge_bending, g.body_edge_rest_angle
            self.model.edge_bending_properties.assign(bending)
            self.model.edge_rest_angle.assign(angles)
        self.states[garment] = state
        self.events.append(dict(time_s=None if time_s is None else round(float(time_s), 3), garment=g.name, state=state))

    def reset_garments(self):
        """Every garment frozen at its hang again (the caller restores the particle positions), nothing pinned."""
        self.model.particle_flags.assign(self._start_flags)
        self.model.edge_bending_properties.assign(self._start_bending[0])
        self.model.edge_rest_angle.assign(self._start_bending[1])
        self.pin_body.fill_(-1)
        self.hanging.zero_()
        self.s_mean.zero_()
        for rows in (self.tops, self.riders):
            if rows is not None:
                rows['slid'].zero_()
        self.states = [FROZEN]*len(self.garments)
        self.held = [0]*len(self.garments)
        self.grip, self.events = {}, []
        self.hold, self.clamp, self._carry = {}, {}, {}
        self.enclosing = {}  # {garment index: the sides whose hand encloses it at the latest check}
        self.enclosed_checks = {}  # {(garment index, side): consecutive checks that hand has enclosed it}
        self._frozen_stand = [None]*len(self.garments)

    def closure(self, side, joint_q):
        """Index and middle flexion of one hand as a fraction of their range (measured)."""
        return float(np.mean([joint_q[i]/top for i, top in self.fingers[side]])) if self.fingers[side] else 0.

    def _hand_contacts(self):
        """The latest cloth contact records on hand links: (hand part id, first particle, normal) rows."""
        contacts = self.cloth_contacts
        count = min(int(contacts.soft_contact_count.numpy()[0]), contacts.soft_contact_max)
        if not count:
            return np.zeros(0, int), np.zeros(0, int), np.zeros((0, 3))
        part = self.shape_part[contacts.soft_contact_shape.numpy()[:count]]
        hand = part >= 0
        return (part[hand], contacts.soft_contact_indices.numpy()[:count, 0][hand],
                contacts.soft_contact_normal.numpy()[:count][hand])

    def _enclosed(self, part, particle, normal, joint_q):
        """Garments in cloth contact with the thumb or the palm and a finger of one hand whose mean contact normals are
        at least pinch_opposition_deg apart, that hand closed past hold_closure: {garment index: side}."""
        out = {}
        self.enclosing = {}
        for k, g in enumerate(self.garments):
            mine = (particle >= g.start) & (particle < g.stop)
            for side_index, side in enumerate(('left', 'right')):
                means = {}
                for part_index, name in enumerate(HAND_PARTS):
                    n = normal[mine & (part == side_index*len(HAND_PARTS) + part_index)].sum(0)
                    if np.linalg.norm(n) > 0:
                        means[name] = n/np.linalg.norm(n)
                angle = max((np.degrees(np.arccos(np.clip(np.dot(means[a], means[b]), -1, 1)))
                             for a in means if a in ('thumb', 'base_link')
                             for b in means if b not in ('thumb', 'base_link')), default=0.)
                if angle >= g.pinch_opposition_deg and self.closure(side, joint_q) >= g.hold_closure:
                    out.setdefault(k, side)
                    self.enclosing.setdefault(k, set()).add(side)
        return out

    def _pinched(self, garment, side, part, particle):
        """Particles of a garment in cloth contact with both the thumb side (thumb or palm) and the finger side of
        one hand (pin_rule 'both'), or with any part of it ('either')."""
        g = self.garments[garment]
        base = ('left', 'right').index(side)*len(HAND_PARTS)
        mine = (particle >= g.start) & (particle < g.stop) & (part >= base) & (part < base + len(HAND_PARTS))
        names = np.array(HAND_PARTS)[part[mine] - base]
        thumb_side = np.isin(names, ('thumb', 'base_link'))
        if g.pin_rule == 'either':  # every particle the closed hand touches (see Garment.pin_rule)
            return np.unique(particle[mine])
        return np.intersect1d(particle[mine][thumb_side], particle[mine][~thumb_side])

    def update(self, time_s, host):
        """The host-side checks, every ``check_every`` physics steps (SceneManager.step): wake a frozen garment a hand
        comes near, count the hold, pin and release, free a garment that left its hook. ``host(name)``: the current
        state's array on the host (SceneManager.host)."""
        body_q = host('body_q')
        awake = any(s != FROZEN for s in self.states)
        q = host('particle_q')
        if awake and (self.feedback is None or any(g.grip_pin for g in self.garments)):
            # the enclosure test on the contact records (the grip pin's condition; with clamp_stall and no pin the hold
            # is the clamp instead, and the records, 200 000 slots with edge and face contact, are not read back)
            joint_q = host('joint_q')
            part, particle, normal = self._hand_contacts()
            enclosed = self._enclosed(part, particle, normal, joint_q) if len(part) else {}
            if not len(part):
                self.enclosing = {}
            self.held = [held + 1 if k in enclosed else 0 for k, held in enumerate(self.held)]
            for k in range(len(self.garments)):
                for side in ('left', 'right'):
                    self.enclosed_checks[k, side] = (self.enclosed_checks.get((k, side), 0) + 1
                                                     if side in self.enclosing.get(k, ()) else 0)
            if any(g.grip_pin for g in self.garments):
                self._grip_update(time_s, enclosed, part, particle, joint_q, q, body_q)
        if awake and self.feedback is not None:
            self._hold_update(time_s)
        hands = body_q[self.hand_bodies, :3]
        for k, g in enumerate(self.garments):
            if self.states[k] == FROZEN:
                stand = self.stand_bodies[k]
                pose = body_q[stand].astype(float) if stand >= 0 else None
                if pose is not None and self._frozen_stand[k] is None:
                    self._frozen_stand[k] = pose
                moved = pose is not None and (np.linalg.norm(pose[:3] - self._frozen_stand[k][:3]) > .001
                                              or abs(np.dot(pose[3:7], self._frozen_stand[k][3:7])) < np.cos(np.radians(.05)))
                near = len(hands) and np.min(np.linalg.norm(q[g.start:g.stop, None] - hands[None], axis=2)) <= g.wake_distance_m
                if moved or near:
                    self.set_state(k, HANGING, time_s)
            elif self.states[k] == HANGING and self._off_hook(k, q, body_q):
                self.set_state(k, FREE, time_s)

    def _grip_update(self, time_s, enclosed, part, particle, joint_q, q, body_q):
        from scipy.spatial.transform import Rotation
        changed = False
        flags = self.model.particle_flags.numpy()
        body, local = self.pin_body.numpy(), self.pin_local.numpy()
        for k, (side, particles) in list(self.grip.items()):
            closure = self.closure(side, joint_q)
            if closure < self.garments[k].hold_closure:  # the hand opened: the fabric is let go
                body[particles] = -1
                flags[particles] |= 1
                del self.grip[k]
                changed = True
                self.events.append(dict(time_s=round(float(time_s), 3), garment=self.garments[k].name, hand=side,
                                        event='release', closure=round(closure, 2)))
        for k, side in [(k, side) for k, sides in self.enclosing.items() for side in sorted(sides)]:
            g = self.garments[k]
            if (not g.grip_pin or self.enclosed_checks.get((k, side), 0) < g.hold_checks or self.states[k] == FROZEN
                    or (k in self.grip and self.grip[k][0] == side)):
                continue
            particles = self._pinched(k, side, part, particle)
            self.events.append(dict(time_s=round(float(time_s), 3), garment=g.name, hand=side,
                                    event='handover' if k in self.grip else 'pin', particles=int(len(particles))))
            if not len(particles) or not self.palm[side]:
                continue
            if k in self.grip:
                # a handover: the other hand has had the cloth enclosed through hold_checks while the first holds it.
                # Its pin replaces the first hand's (one pin per garment): the garment passes from hand to hand with
                # no moment unheld (pinning only after the first hand opened let the garment fall when the taking
                # hand's enclosure lapsed meanwhile)
                released = self.grip.pop(k)[1]
                body[released] = -1
                flags[released] |= 1
            palm = self.palm[side][0]
            pose = body_q[palm]
            body[particles] = palm
            local[particles] = Rotation.from_quat(pose[3:7]).inv().apply(q[particles] - pose[:3])
            flags[particles] &= ~1
            self.grip[k] = (side, particles)
            changed = True
        if changed:
            previous = self.pin_previous.numpy()
            previous[body >= 0] = q[body >= 0]
            self.pin_body.assign(body)
            self.pin_local.assign(local)
            self.pin_previous.assign(previous)
            self.model.particle_flags.assign(flags)

    def _hold_update(self, time_s):
        """With ``clamp_stall``: per garment and hand the squeeze at this check (the normal force the hand's links
        press each other with through the cloth, both faces; the friction it can carry) and the hold: a hand holds
        the garment once its squeeze's friction has carried the garment's weight through ``hold_checks`` checks,
        until it has not through as many."""
        squeezed = self.feedback.squeezed()
        for k, g in enumerate(self.garments):
            if not g.clamp_stall or self.states[k] == FROZEN:
                continue
            weight = 9.81*g.mass_kg
            for side, normal in zip(('left', 'right'), map(float, squeezed[k])):
                carries = self.hand_mu*normal >= weight
                self.clamp[k, side] = dict(normal_n=normal, friction_n=self.hand_mu*normal, weight_n=weight,
                                           carries=bool(carries))
                run = self._carry.get((k, side), 0)
                run = (max(run, 0) + 1) if carries else (min(run, 0) - 1)
                self._carry[k, side] = run
                if run >= g.hold_checks and k not in self.hold:
                    self.hold[k] = side
                    self.events.append(dict(time_s=round(float(time_s), 3), garment=g.name, hand=side, event='hold',
                                            normal_n=round(normal, 1)))
                elif run <= -g.hold_checks and self.hold.get(k) == side:
                    del self.hold[k]
                    self.events.append(dict(time_s=round(float(time_s), 3), garment=g.name, hand=side, event='lost',
                                            normal_n=round(normal, 1)))

    def hook(self, garment, body_q=None):
        """The hook's branch now (start, end; world): it moves with the stand."""
        g = self.garments[garment]
        stand = self.stand_bodies[garment]
        if stand < 0 or body_q is None:
            return g.hook_start, g.hook_end
        from scipy.spatial.transform import Rotation
        rotation, translation = self.stand_build[garment]
        now = body_q[stand]
        move = Rotation.from_quat(now[3:7])*rotation.inv()
        return tuple(move.apply(p - translation) + now[:3] for p in (g.hook_start, g.hook_end))

    def _off_hook(self, garment, q, body_q):
        """Every top vertex above the branch's upper surface (at its own place along the branch) or past the tip."""
        g = self.garments[garment]
        start, end = self.hook(garment, body_q)
        length = np.linalg.norm(end - start)
        a = (end - start)/length
        x = q[g.start + g.pins].astype(float)
        t = (x - start)@a
        top = start[2] + np.clip(t, 0, length)*a[2] + g.hook_radius_m/np.sqrt(1 - a[2]**2)
        return bool(np.all((x[:, 2] > top) | (t > length)))

    # solver interface -----------------------------------------------------------------------------------------------

    def reset(self, state, **kwargs):
        # Isaac Lab calls reset with an empty device mask twice per step; skip it outside graph capture.
        mask = kwargs.get('world_mask')
        if mask is not None and not wp.get_device(self.model.device).is_capturing and not mask.numpy().any():
            return
        self.rigid.reset(state, **kwargs)
        if hasattr(self.soft, 'reset'):
            self.soft.reset(state, **kwargs)

    def notify_model_changed(self, flags):
        self.rigid.notify_model_changed(flags)
        self.soft.notify_model_changed(flags)

    def check_soft_state(self, state):
        if not np.isfinite(state.particle_q.numpy()).all() or not np.isfinite(state.particle_qd.numpy()).all():
            raise ValueError('Nonfinite garment state; reset is required')
