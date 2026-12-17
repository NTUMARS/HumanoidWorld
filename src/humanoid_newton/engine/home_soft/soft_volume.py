"""Registered tetrahedral props and glued furniture coupled to the robot's MuJoCo solver.

A scene's `soft_volumes` entries are VBD tetrahedral bodies in the scene frame with fixed (glued) vertices.
They replace the rigid stand-in pieces of the same furniture. Being glued, they only meet moving bodies:
no static shape (their own frame, the floor, the room) collides with their particles. MuJoCo keeps every rigid body, joint and rigid contact; VBD owns the particles; Newton 1.5.1
SolverCoupledProxy exchanges the contact impulses (lagged proxy), as SoftPropSolver does for shell props.

Registered `soft_volume` instances instead carry free tetrahedral props: they keep static support contacts and
are integrated every step, replaying one CUDA graph per state order. Both use the same native MuJoCo/VBD proxy
solver; no source package code is executed.

The volumes sleep while no moving shape is near them: the step then runs only the coupled solver's own MuJoCo
solver and keeps the particles where they are (cost as without the volumes). Any particle-colliding moving shape
(bounding sphere) within `wake_margin_m` of a volume's box wakes them; they stay awake `wake_hold_s` after the
last one leaves so a dent springs back. The proximity test runs on the GPU; the host reads one flag per step and
replays the solver's own CUDA graph for that branch (one per branch and state order). warp.capture_if cannot hold
these solvers: conditional graph bodies may not allocate, and MuJoCo-warp allocates every step. Inside an outer
graph capture the branch cannot be chosen, so the volumes are then always simulated.
"""
from dataclasses import dataclass
import json

import numpy as np
import warp as wp


@wp.kernel
def _near_volume(body_q: wp.array(dtype=wp.transform), shape_body: wp.array(dtype=int), shape_transform: wp.array(dtype=wp.transform),
                 shape_radius: wp.array(dtype=float), shape_flags: wp.array(dtype=int), collide_particles: int,
                 low: wp.vec3, high: wp.vec3, near: wp.array(dtype=int)):
    s = wp.tid()
    b = shape_body[s]
    if b < 0 or (shape_flags[s] & collide_particles) == 0:
        return
    p = wp.transform_get_translation(wp.transform_multiply(body_q[b], shape_transform[s]))
    q = wp.vec3(wp.clamp(p[0], low[0], high[0]), wp.clamp(p[1], low[1], high[1]), wp.clamp(p[2], low[2], high[2]))
    if wp.length(p-q) <= shape_radius[s]:
        wp.atomic_add(near, 0, 1)


@wp.kernel
def _wake_timer(near: wp.array(dtype=int), hold_steps: int, timer: wp.array(dtype=int), awake: wp.array(dtype=int)):
    if near[0] > 0:
        timer[0] = hold_steps
    elif timer[0] > 0:
        timer[0] = timer[0]-1
    awake[0] = wp.where(timer[0] > 0, 1, 0)


@dataclass
class SoftVolume:
    name: str
    points: np.ndarray        # scene frame, metres
    tets: np.ndarray
    fixed: np.ndarray
    young_pa: float
    poisson: float
    density: float
    damping_pa_s: float
    particle_radius_m: float
    replaces_shapes: str | None  # shape-label fragment of glued furniture's rigid stand-ins: disabled
    contact: dict
    wake_margin_m: float = .05
    wake_hold_s: float = 1.
    start: int = 0
    free: bool = False
    asset_id: str | None = None
    visual_binding: dict | None = None
    cover: dict | None = None  # surface membrane (N/m): stretch_n_per_m, area_n_per_m, damping_n_s_per_m
    cover_faces: np.ndarray | None = None
    edge_radius_m: float | None = None  # contact radius of the particles by the outline (asset physics, optional)
    edge_ids: np.ndarray | None = None
    tied_radius_m: float | None = None  # contact radius of the particles by the tied (+Y) edge (asset physics, optional)
    tied_ids: np.ndarray | None = None
    compression_barrier: dict | None = None  # fill densification (asset physics, optional; compression_barrier.py)
    inversion_guard: float | None = None  # volume ratio no VBD vertex step goes below (asset physics, optional)

    @property
    def stop(self):
        return self.start+len(self.points)


def load_soft_volumes(definition, repo_root=None):
    from humanoid_newton.runtime.project_catalog import REPO_ROOT
    root = REPO_ROOT if repo_root is None else repo_root
    volumes = []
    for spec in definition.get('soft_volumes', []):
        with np.load(root/spec['mesh']) as data:
            points, tets, fixed = (np.asarray(data[k]) for k in ('points', 'tets', 'fixed'))
        if tets.ndim != 2 or tets.shape[1] != 4 or tets.min() < 0 or tets.max() >= len(points):
            raise ValueError(f"Invalid tetrahedra: {spec['name']}")
        if len(fixed) == 0 or fixed.max() >= len(points):
            raise ValueError(f"A soft volume needs valid fixed vertices: {spec['name']}")
        volumes.append(SoftVolume(spec['name'], points.astype(float), tets.astype(np.int32), fixed.astype(np.int32),
                                  float(spec['young_pa']), float(spec['poisson']), float(spec['density_kg_m3']),
                                  float(spec['damping_pa_s']), float(spec['particle_radius_m']),
                                  spec['replaces_shapes'], dict(spec['contact']),
                                  float(spec.get('wake_margin_m', .05)), float(spec.get('wake_hold_s', 1.))))
    return volumes


def load_registered_soft_volume(instance, body_root, repo_root=None):
    """Read an immutable native tetrahedral package through its registered asset metadata.

    Package Python is never imported. Local vertices and saved visual bindings are transformed by the
    task-owned instance pose; the package's material and topology remain unchanged.
    """
    from scipy.spatial.transform import Rotation
    from humanoid_newton.runtime.project_catalog import REPO_ROOT, asset_file, asset_metadata

    root = REPO_ROOT if repo_root is None else repo_root
    asset_id = instance['asset_id']
    metadata = asset_metadata(asset_id, root)
    params = json.loads(asset_file(asset_id, 'physics_parameters', root).read_text(encoding='utf-8-sig'))
    with np.load(asset_file(asset_id, 'deformable_volume', root), allow_pickle=False) as data:
        local = np.asarray(data['vertices'], dtype=float)
        tets = np.asarray(data['tets'])
        surface = np.asarray(data['surface_faces']) if 'surface_faces' in data.files else None
    if (local.ndim != 2 or local.shape[1] != 3 or not len(local) or not np.isfinite(local).all()
            or tets.ndim != 2 or tets.shape[1] != 4 or not len(tets)
            or not np.issubdtype(tets.dtype, np.integer) or tets.min() < 0 or tets.max() >= len(local)):
        raise ValueError(f'Invalid registered tetrahedral mesh: {asset_id}')
    young, poisson, density, damping, radius, friction, contact_damping, epsilon = (
        float(params[key]) for key in ('young_modulus_pa', 'poisson_ratio', 'density', 'damping_pa_s',
                                       'particle_radius_m', 'friction', 'contact_damping',
                                       'friction_velocity_epsilon_m_s'))
    stiffness = float(metadata['physics']['contact_stiffness_n_per_m'])
    margin = float(metadata['physics'].get('contact_margin_m', .002))
    body_contact_buffer = metadata['physics'].get('rigid_body_particle_contact_buffer_size', 4096)
    # Coupling overrides validated per asset (see SoftVolumeSolver); the defaults keep the original coupling.
    proxy_mass_scale = float(metadata['physics'].get('proxy_mass_scale', 1.))
    full_surface = metadata['physics'].get('full_surface_contact', True)
    if not np.isfinite(proxy_mass_scale) or proxy_mass_scale <= 0 or type(full_surface) is not bool:
        raise ValueError(f'Invalid registered tetrahedral coupling: {asset_id}')
    if (not np.isfinite([young, poisson, density, damping, radius, friction, contact_damping,
                         epsilon, stiffness, margin]).all()
            or min(young, density, radius, epsilon, stiffness) <= 0 or not -1 < poisson < .5
            or min(damping, friction, contact_damping, margin) < 0
            or type(body_contact_buffer) is not int or body_contact_buffer <= 0):
        raise ValueError(f'Invalid registered tetrahedral material: {asset_id}')
    origin = np.asarray(instance['position_m'], dtype=float)
    rotation = Rotation.from_euler('xyz', instance['rotation_deg'], degrees=True)
    world = rotation.apply(local) + origin
    with np.load(asset_file(asset_id, 'deformable_visual', root), allow_pickle=False) as data:
        visual = {name: np.asarray(data[name]).copy() for name in
                  ('vertices', 'faces', 'bind_indices', 'bind_weights', 'normals', 'bind_tet_ids', 'tet_inverse')
                  if name in data.files}
    indices, weights = visual['bind_indices'], visual['bind_weights']
    visual_points, faces = visual['vertices'], visual['faces']
    if (indices.ndim != 2 or indices.shape[1] != 4 or indices.shape != weights.shape or not len(indices)
            or len(indices) != len(visual['vertices']) or not np.issubdtype(indices.dtype, np.integer)
            or indices.min() < 0 or indices.max() >= len(local) or not np.isfinite(weights).all()
            or not np.allclose(weights.sum(1), 1., rtol=0., atol=1e-5)
            or visual_points.ndim != 2 or visual_points.shape[1] != 3 or not np.isfinite(visual_points).all()
            or faces.ndim != 2 or faces.shape[1] != 3 or not len(faces)
            or not np.issubdtype(faces.dtype, np.integer) or faces.min() < 0 or faces.max() >= len(visual_points)):
        raise ValueError(f'Invalid registered tetrahedral visual binding: {asset_id}')
    contact = dict(stiffness_n_per_m=stiffness, damping=contact_damping, friction=friction,
                   friction_velocity_epsilon_m_s=epsilon, margin_m=margin,
                   rigid_body_particle_contact_buffer_size=body_contact_buffer,
                   proxy_mass_scale=proxy_mass_scale, full_surface_contact=full_surface)
    mesh_prim = metadata.get('runtime', {}).get('visual_mesh_prim', 'mesh')
    binding = dict(prim_path=body_root + '/' + mesh_prim, indices=indices.astype(np.int32), weights=weights,
                   faces=visual['faces'], rest_vertices=visual['vertices'], origin=origin,
                   rotation=rotation.as_quat(), rest_normals=visual.get('normals'),
                   bind_tet_ids=visual.get('bind_tet_ids'), tet_inverse=visual.get('tet_inverse'))
    # Optional fabric cover (asset physics `cover`): the surface triangles as a membrane over the fill, e.g. a
    # cushion's cotton cover, which bears a pinch and the hanging weight the soft fill alone would stretch.
    # Optional pretension_strain: the cover's rest shape that much smaller than the fill's surface, a stuffed cover
    # drawn taut (default 0, unstressed).
    cover = params.get('cover')
    if cover is not None:
        cover = dict({key: float(cover[key]) for key in ('stretch_n_per_m', 'area_n_per_m', 'damping_n_s_per_m')},
                     pretension_strain=float(cover.get('pretension_strain', 0.)),
                     bending_n_m=float(cover.get('bending_n_m', 0.)),
                     bending_damping=float(cover.get('bending_damping', 0.)))
        if (surface is None or surface.ndim != 2 or surface.shape[1] != 3 or not len(surface)
                or surface.min() < 0 or surface.max() >= len(local) or not np.isfinite(list(cover.values())).all()
                or min(cover.values()) < 0):
            raise ValueError(f'Invalid registered tetrahedral cover: {asset_id}')
    # Optional edge_particle_radius_m: a smaller contact radius for the particles within edge_band_m of the outline
    # (asset frame), e.g. a cushion's seams: the general radius rounded the seam's underside down towards the support.
    # edge_bottom_only: only those below the asset's mid-plane (the seam's underside, where a thumb goes under it; the
    # top keeps the general radius, so fingers pressing it find no wider gaps).
    edge_radius, edge_ids = params.get('edge_particle_radius_m'), None
    if edge_radius is not None:
        edge_radius, band = float(edge_radius), float(params.get('edge_band_m', 0.))
        if not (np.isfinite(edge_radius) and edge_radius > 0. and np.isfinite(band) and band >= 0.):
            raise ValueError(f'Invalid registered edge particle radius: {asset_id}')
        lo, hi = local[:, :2].min(0), local[:, :2].max(0)
        edge = np.minimum(local[:, :2] - lo, hi - local[:, :2]).min(1) <= band + 1e-9
        if params.get('edge_bottom_only', False):
            edge &= local[:, 2] < (local[:, 2].min() + local[:, 2].max())/2
        edge_ids = np.flatnonzero(edge).astype(np.int32)
    # Optional tied_edge {radius_m, band_m}: both halves of the particles within band_m of the asset's +Y edge (a
    # cushion's tied edge, where the hand pinches) contact at radius_m (overrides the general and edge radii there).
    tied_cfg = params.get('tied_edge')
    tied_radius, tied_ids = None, None
    if tied_cfg is not None:
        tied_radius, tied_band = float(tied_cfg['radius_m']), float(tied_cfg['band_m'])
        if not (np.isfinite(tied_radius) and tied_radius > 0. and np.isfinite(tied_band) and tied_band >= 0.):
            raise ValueError(f'Invalid registered tied edge: {asset_id}')
        tied = local[:, 1] >= local[:, 1].max() - tied_band - 1e-9
        if tied_cfg.get('top_only', False):  # the upper half only (the fingers' side; the thumb's side keeps its radius)
            tied &= local[:, 2] >= (local[:, 2].min() + local[:, 2].max())/2
        tied_ids = np.flatnonzero(tied).astype(np.int32)
    # Optional compression_barrier {volume_ratio, stiffness_pa}: the fill densifies below that share of its rest volume
    # (compression_barrier.py; a palm crushed the b4 cushion's fill to zero volume and turned tetrahedra over)
    barrier = params.get('compression_barrier')
    if barrier is not None:
        barrier = dict(volume_ratio=float(barrier['volume_ratio']), stiffness_pa=float(barrier['stiffness_pa']))
        if not (0. < barrier['volume_ratio'] < 1. and barrier['stiffness_pa'] > 0.):
            raise ValueError(f'Invalid registered compression barrier: {asset_id}')
    # Optional inversion_guard {volume_ratio}: no VBD vertex step takes a tetrahedron below that volume ratio
    # (inversion_guard.py; the barrier is a finite penalty and an INSPIRE pinch still turned single seam cells over)
    guard = params.get('inversion_guard')
    if guard is not None:
        guard = float(guard['volume_ratio'])
        if not 0. < guard < 1.:
            raise ValueError(f'Invalid registered inversion guard: {asset_id}')
    return SoftVolume(instance['name'], world, tets.astype(np.int32), np.empty(0, dtype=np.int32),
                      young, poisson, density, damping, radius, None, contact,
                      free=True, asset_id=asset_id, visual_binding=binding, cover=cover,
                      cover_faces=None if cover is None else surface.astype(np.int32), edge_radius_m=edge_radius,
                      edge_ids=edge_ids, tied_radius_m=tied_radius, tied_ids=tied_ids, compression_barrier=barrier,
                      inversion_guard=guard)


def add_soft_volumes(builder, volumes):
    """Add the tetrahedra, glue the fixed vertices, and set which existing shapes touch the particles."""
    import newton
    labels = list(builder.shape_label)
    free = any(v.free for v in volumes)
    for i, label in enumerate(labels):
        flags = int(builder.shape_flags[i])
        if any(v.replaces_shapes and v.replaces_shapes in label for v in volumes):
            flags &= ~int(newton.ShapeFlags.COLLIDE_SHAPES)
            flags &= ~int(newton.ShapeFlags.COLLIDE_PARTICLES)
        elif builder.shape_body[i] < 0 and not free:
            # Glued volumes only meet moving bodies; static geometry (their own frame, floor, room) never.
            flags &= ~int(newton.ShapeFlags.COLLIDE_PARTICLES)
        builder.shape_flags[i] = flags
    for v in volumes:
        if not v.free and not any(v.replaces_shapes in label for label in labels):
            raise ValueError(f'{v.name}: no rigid stand-in shapes match {v.replaces_shapes!r}')
        v.start = builder.particle_count
        mu = v.young_pa/(2*(1+v.poisson))
        lam = v.young_pa*v.poisson/((1+v.poisson)*(1-2*v.poisson))
        builder.add_soft_mesh(pos=(0., 0., 0.), rot=wp.quat_identity(), scale=1., vel=(0., 0., 0.),
                              vertices=[tuple(map(float, p)) for p in v.points], indices=v.tets.ravel().tolist(),
                              density=v.density, k_mu=mu, k_lambda=lam, k_damp=v.damping_pa_s,
                              particle_radius=v.particle_radius_m)
        if v.cover is not None:
            faces = v.cover_faces + v.start
            count = len(faces)
            # a taut cover: the triangles' rest shapes (taken from the particle positions) scaled down by the strain
            strain = float(v.cover.get('pretension_strain', 0.))
            if strain:
                ids = np.unique(faces)
                kept = [builder.particle_q[i] for i in ids]
                for i, q in zip(ids, kept):
                    builder.particle_q[i] = wp.vec3(*((1. - strain)*np.asarray(q, float)))
            builder.add_triangles(faces[:, 0], faces[:, 1], faces[:, 2], tri_ke=[v.cover['stretch_n_per_m']]*count,
                                  tri_ka=[v.cover['area_n_per_m']]*count,
                                  tri_kd=[v.cover['damping_n_s_per_m']]*count)
            if strain:
                for i, q in zip(ids, kept):
                    builder.particle_q[i] = q
            # Optional bending_n_m: dihedral bending across the cover's edges (rest angles from the rest shape), an
            # effective term for a stuffed, tufted cover that bends far stiffer than its soft fill compresses.
            bending = float(v.cover.get('bending_n_m', 0.))
            if bending:
                from newton.utils import MeshAdjacency
                edges = np.asarray(MeshAdjacency(faces).edge_indices)
                edges = edges[(edges[:, :2] >= 0).all(1)]
                builder.add_edges(*(edges[:, c].tolist() for c in range(4)), edge_ke=[bending]*len(edges),
                                  edge_kd=[float(v.cover.get('bending_damping', 0.))]*len(edges))
        if v.edge_ids is not None:
            for i in v.edge_ids:
                builder.particle_radius[v.start + int(i)] = v.edge_radius_m
        if v.tied_ids is not None:
            for i in v.tied_ids:
                builder.particle_radius[v.start + int(i)] = v.tied_radius_m
        for i in v.fixed:
            builder.particle_flags[v.start+int(i)] = int(builder.particle_flags[v.start+int(i)]) & ~int(newton.ParticleFlags.ACTIVE)
    builder.color()


class SoftVolumeSolver:
    """MuJoCo for the rigid partition (native indices, as SONIC requires) and VBD for the soft volumes.

    A registered asset may override two coupling settings (asset physics `proxy_mass_scale`,
    `full_surface_contact`). In Newton 1.5.1 a rigid body resting on a free volume is held up far above its physical
    sinking at the default proxy mass (1 kg disc on the b4 cushion: 0.16 cm instead of pure VBD's 2.7 cm) and by the
    edge/face rigid-soft contact (it falls through with it). A heavy proxy (mass scale 100) and particle-only contact
    reproduce the pure-VBD sinking, at a small coupled step (the task's physics substeps): 1.25 ms at 1 kPa, 0.625 ms
    at the cushion's 470 Pa; larger steps throw the disc off. Evidence: assets/objects/project/tufted_cushion_scan_001/README.md.

    ``soft_substeps`` (task physics `soft_volume_substeps`, default 1): VBD substeps per coupled step. The fill's
    material needs a small VBD step (task b4's cushion: 0.625 ms; at 5 ms with 12 iterations it sagged to half its
    thickness), the rigid partition and the coupling exchange do not: each coupled step runs MuJoCo, the collision
    pipeline and the proxy exchange once and VBD soft_substeps times (Newton SolverCoupled.Entry.substeps).

    ``coupling`` (task physics `soft_volume_coupling`): 'proxy' (default) as above; 'one_way' as the hanging garments
    (garment.py) and Newton's robot-cloth example: MuJoCo steps every
    rigid body on the full model, then VBD moves the particles against the bodies' new poses (every shape that
    collides with particles is a moving or static boundary), soft_substeps times; the volume does not push back on
    the robot. With ``hand_feedback`` the fingers stall on it (hand_feedback.HandFeedback: the soft contact torque on
    each finger, inelastic and self-locking as the RH56DFX), applied by the robot's control through finger_feedback.
    Task b4 must run near real time (5 ms per 5 ms step, soft bodies included). The proxy coupling ran
    MuJoCo, the collision pipeline and a VBD solve of every rigid body's proxy in each of 8 coupled substeps
    (35 ms per 5 ms step, 1,690 kernel launches); one-way keeps the cushion's 0.625 ms VBD step for the material at a
    fraction of that. What it leaves out is the 239 g cushion's weight and drag on the hand and arm.

    ``hand_margin_m`` (task physics `soft_volume_hand_margin_m`, default 0): a contact thickness of the robot hands'
    shapes (bodies named ``*_hand_*``) in the particle contact only; MuJoCo's rigid contacts keep their shapes. The
    contact skin is a union of particle spheres with dimples between them, through which the thin INSPIRE links went
    into the volume (task b4, coarse cushion: half-diagonal 1.44 cm cells under 12 mm spheres).
    """

    def __init__(self, model, volumes, rigid_kwargs, *, iterations=10, coupling_iterations=2, hand_margin_m=0.,
                 soft_substeps=1, coupling='proxy', hand_feedback=False, proxy_bodies='all'):
        import newton
        from newton.solvers.experimental.coupled import SolverCoupledProxy
        if not volumes or sum(len(v.points) for v in volumes) != model.particle_count:
            raise RuntimeError('Soft volume particle coverage is incomplete')
        barriers = {tuple(sorted(v.compression_barrier.items())) if v.compression_barrier else None for v in volumes}
        if len(barriers) > 1:  # the adapter replaces the process's one VBD tetrahedron energy
            raise RuntimeError('Soft volumes in one scene need the same compression_barrier')
        if volumes[0].compression_barrier is not None:
            from .compression_barrier import install_compression_barrier
            install_compression_barrier(**volumes[0].compression_barrier)
        # the VBD inversion guard (inversion_guard.py): the assets' opt-in (the same for every volume of the scene);
        # G1_INVERSION_GUARD overrides it for A/B tests (0: off)
        guards = {v.inversion_guard for v in volumes}
        if len(guards) > 1:
            raise RuntimeError('Soft volumes in one scene need the same inversion_guard')
        from .inversion_guard import install_inversion_guard
        self.inversion_guard = install_inversion_guard(volumes[0].inversion_guard or 0.)
        contact = volumes[0].contact
        overrides = ('proxy_mass_scale', 'full_surface_contact')
        if any(v.contact.get(key) != contact.get(key) for v in volumes for key in overrides):
            raise RuntimeError('Soft volumes in one scene need the same coupling overrides')
        self.has_free_volumes = any(v.free for v in volumes)
        model.soft_contact_ke, model.soft_contact_kd = float(contact['stiffness_n_per_m']), float(contact['damping'])
        model.soft_contact_mu = float(contact['friction'])
        self.model, self.volumes = model, volumes
        # With Newton contacts the rigid MuJoCo partition needs the collision pipeline's contacts
        # (its native indices equal the global ones, checked below); with MuJoCo contacts it makes its own.
        self.forward_contacts = not rigid_kwargs.get('use_mujoco_contacts', True)
        self.coupling = coupling
        self.feedback = None
        if coupling == 'one_way':
            self._init_one_way(model, contact, rigid_kwargs, iterations, hand_margin_m, soft_substeps, hand_feedback)
            return
        if coupling != 'proxy':
            raise ValueError(f'soft_volume_coupling {coupling!r}: proxy or one_way')
        bodies = list(range(model.body_count))
        # proxy_bodies 'robot' (task physics soft_volume_proxy_bodies): only the robot's bodies get a proxy in VBD; the
        # scene's other articulated bodies (task b4: refrigerator, cabinets and doors, 31 of 87) cannot reach the
        # volume and their proxies cost a VBD rigid solve in every iteration. MuJoCo still steps every body.
        proxied = bodies
        if proxy_bodies == 'robot':
            proxied = [b for b, label in enumerate(model.body_label) if label.startswith('g1/') or '/g1/' in label]
        elif proxy_bodies != 'all':
            raise ValueError(f'soft_volume_proxy_bodies {proxy_bodies!r}: all or robot')
        soft_view = self._hand_margin(model, hand_margin_m)
        self.coupled = SolverCoupledProxy(model=model, entries=[
            SolverCoupledProxy.Entry(name='rigid', solver=lambda view: newton.solvers.SolverMuJoCo(view, **rigid_kwargs),
                                     bodies=bodies, joints=list(range(model.joint_count)), shapes=list(range(model.shape_count))),
            SolverCoupledProxy.Entry(name='soft', solver=lambda view: newton.solvers.SolverVBD(soft_view(view), iterations=iterations,
                                     friction_epsilon=float(contact.get('friction_velocity_epsilon_m_s', .01)),
                                     rigid_body_particle_contact_buffer_size=int(contact.get(
                                         'rigid_body_particle_contact_buffer_size', 256))),
                                     bodies=[], particles=list(range(model.particle_count)), substeps=int(soft_substeps))],
            coupling=SolverCoupledProxy.Config(proxies=[SolverCoupledProxy.Proxy(
                source='rigid', destination='soft', bodies=proxied, mass_scale=float(contact.get('proxy_mass_scale', 1.)),
                mode='lagged', proxy_relaxation=.5,
                collision_pipeline=lambda view: newton.CollisionPipeline(soft_view(view), broad_phase='explicit',
                    shape_pairs_filtered=wp.empty(0, dtype=wp.vec2i, device=view.device),
                    soft_contact_margin=float(contact.get('margin_m', .005)),
                    soft_contact_max=max(8192, min(262144, model.particle_count*32)),
                    enable_rigid_soft_full_surface_contact=bool(contact.get('full_surface_contact', True))),
                collide_interval=1)], iterations=coupling_iterations))
        self.rigid = self.coupled.solver('rigid')
        self.soft = self.coupled.solver('soft')
        entry = self.coupled._entries['rigid']
        for mapping, count in ((entry.body_local_to_global, model.body_count),
                               (entry.joint_coord_local_to_global, model.joint_coord_count),
                               (entry.joint_dof_local_to_global, model.joint_dof_count)):
            if not np.array_equal(mapping.numpy(), np.arange(count)):
                raise RuntimeError('Rigid partition changed native SONIC/editor coordinate order')
        # Sleep/wake: one shared flag; a near shape at any volume wakes all of them.
        self.collide_particles = int(newton.ShapeFlags.COLLIDE_PARTICLES)
        self.boxes = [(wp.vec3(*map(float, v.points.min(0)-v.wake_margin_m)), wp.vec3(*map(float, v.points.max(0)+v.wake_margin_m)))
                      for v in volumes]
        self.hold_s = max(v.wake_hold_s for v in volumes)
        self.near, self.timer, self.awake_flag = (wp.zeros(1, dtype=int, device=model.device) for _ in range(3))
        self.graphs = {}

    def _init_one_way(self, model, contact, rigid_kwargs, iterations, hand_margin_m, soft_substeps, hand_feedback):
        import newton
        self.has_free_volumes = any(v.free for v in self.volumes)
        import copy
        self.rigid = newton.solvers.SolverMuJoCo(model, **rigid_kwargs)
        # the soft side's model: a shallow copy whose hand shapes carry the contact thickness (particle contact only;
        # the rigid contacts keep the model's own margins)
        view = copy.copy(model)
        if hand_margin_m:
            self._hand_margin(model, hand_margin_m)(view)
        self.soft = newton.solvers.SolverVBD(
            view, iterations=iterations, integrate_with_external_rigid_solver=True,
            friction_epsilon=float(contact.get('friction_velocity_epsilon_m_s', .01)),
            rigid_body_particle_contact_buffer_size=int(contact.get('rigid_body_particle_contact_buffer_size', 256)))
        self.pipeline = newton.CollisionPipeline(
            view, broad_phase='explicit', shape_pairs_filtered=wp.empty(0, dtype=wp.vec2i, device=model.device),
            soft_contact_margin=float(contact.get('margin_m', .005)),
            soft_contact_max=max(8192, min(262144, model.particle_count*32)),
            enable_rigid_soft_full_surface_contact=bool(contact.get('full_surface_contact', True)))
        self.soft_contacts = self.pipeline.contacts()
        self.soft_substeps = max(1, int(soft_substeps))
        self._sub = model.state() if self.soft_substeps > 1 else None
        if hand_feedback:
            from .hand_feedback import HandFeedback
            self.feedback = HandFeedback(view, self.soft)
        self.collide_particles = int(newton.ShapeFlags.COLLIDE_PARTICLES)
        self.boxes = [(wp.vec3(*map(float, v.points.min(0)-v.wake_margin_m)), wp.vec3(*map(float, v.points.max(0)+v.wake_margin_m)))
                      for v in self.volumes]
        self.hold_s = max(v.wake_hold_s for v in self.volumes)
        self.near, self.timer, self.awake_flag = (wp.zeros(1, dtype=int, device=model.device) for _ in range(3))
        self.graphs = {}

    def _coupled_step(self, state_in, state_out, control, contacts, dt):
        """One coupled step: the proxy coupling, or (one_way) MuJoCo, the particle contacts at the step start and
        soft_substeps VBD steps against the bodies' new poses (the last lands in state_out)."""
        if self.__dict__.get('coupling', 'proxy') != 'one_way':
            self.coupled.step(state_in, state_out, control, contacts, dt)
            return
        self.rigid.step(state_in, state_out, control, contacts, dt)
        self.pipeline.collide(state_in, self.soft_contacts)
        n = self.soft_substeps
        if n == 1:
            self.soft.step(state_in, state_out, control, self.soft_contacts, dt)
            if self.feedback is not None:
                self.feedback.harvest(state_in, state_out, self.soft_contacts, dt)
            return
        wp.copy(self._sub.body_q, state_out.body_q)
        wp.copy(self._sub.body_qd, state_out.body_qd)
        src, h = state_in, dt/n
        for k in range(n):
            dst = state_out if (n-1-k) % 2 == 0 else self._sub
            self.soft.step(src, dst, control, self.soft_contacts, h)
            if self.feedback is not None and k == n-1:
                self.feedback.harvest(src, dst, self.soft_contacts, h)
            src = dst

    def finger_feedback(self, state, control, torques, dt):
        """With hand feedback (one_way): the soft body's stall torques on the fingers into control.joint_f, before the
        next step. `torques`: the INSPIRE motor torque per actuated hand joint name."""
        if self.feedback is not None:
            self.feedback.apply(state, control, torques, dt)

    @staticmethod
    def _hand_margin(model, margin_m):
        """A function giving a soft-side model view the hands' contact thickness (the view unchanged at 0)."""
        if not margin_m:
            return lambda view: view
        if not 0. < margin_m < .02:
            raise ValueError(f'soft_volume_hand_margin_m {margin_m} outside (0, 0.02) m')
        labels, shape_body = list(model.body_label), model.shape_body.numpy()
        margins = model.shape_margin.numpy().copy()
        hands = [i for i, b in enumerate(shape_body) if b >= 0 and '_hand_' in labels[b]]
        if not hands:
            raise RuntimeError('soft_volume_hand_margin_m is set but the model has no hand shapes')
        margins[hands] += margin_m
        array = wp.array(margins, dtype=model.shape_margin.dtype, device=model.device)

        def view_of(view):
            view.shape_margin = array
            return view
        return view_of

    def __getattr__(self, name):
        rigid = self.__dict__.get('rigid')
        if rigid is None:
            raise AttributeError(name)
        return getattr(rigid, name)

    def step(self, state_in, state_out, control, contacts, dt):
        self.last_dt = dt
        model = self.model
        if self.has_free_volumes:
            # A free prop must settle on the static scene and remain dynamic away from the robot. Its initial
            # bounding box is not a valid sleep region after transport. Its coupled step replays one CUDA graph per
            # state order, as the sleep branches do: launched from Python it cost 182 ms per 5 ms step of task b4
            # (8 substeps), replayed 35 ms, the particles bit-identical.
            contacts = contacts if self.forward_contacts else None
            device = wp.get_device(model.device)
            if device.is_capturing:
                self._coupled_step(state_in, state_out, control, contacts, dt)
                return
            key = ('free', state_in.body_q.ptr, state_out.body_q.ptr, state_in.particle_q.ptr, state_out.particle_q.ptr,
                   control.joint_f.ptr if control.joint_f is not None else 0, dt, id(contacts))
            graph = self.graphs.get(key)
            if graph is None:
                with wp.ScopedCapture(device=device) as capture:
                    self._coupled_step(state_in, state_out, control, contacts, dt)
                graph = self.graphs[key] = capture.graph
            wp.capture_launch(graph)
            return
        self.near.zero_()
        for low, high in self.boxes:
            wp.launch(_near_volume, model.shape_count, device=model.device,
                      inputs=[state_in.body_q, model.shape_body, model.shape_transform, model.shape_collision_radius,
                              model.shape_flags, self.collide_particles, low, high, self.near])
        wp.launch(_wake_timer, 1, device=model.device,
                  inputs=[self.near, max(1, int(round(self.hold_s/dt))), self.timer, self.awake_flag])
        device = wp.get_device(model.device)
        contacts = contacts if self.forward_contacts else None
        if device.is_capturing:
            self._coupled_step(state_in, state_out, control, contacts, dt)
            return
        awake = int(self.awake_flag.numpy()[0])
        key = (awake, state_in.body_q.ptr, state_out.body_q.ptr, control.joint_f.ptr if control.joint_f is not None else 0, dt,
               id(contacts))
        graph = self.graphs.get(key)
        if graph is None:
            with wp.ScopedCapture(device=device) as capture:
                if awake:
                    self._coupled_step(state_in, state_out, control, contacts, dt)
                else:
                    self._rigid_step(state_in, state_out, control, contacts, dt)
            graph = self.graphs[key] = capture.graph
        wp.capture_launch(graph)

    def _rigid_step(self, state_in, state_out, control, contacts, dt):
        # The coupled solver's MuJoCo instance (native indices, same contacts and status); particles stay put.
        self.rigid.step(state_in, state_out, control, contacts, dt)
        wp.copy(state_out.particle_q, state_in.particle_q)
        wp.copy(state_out.particle_qd, state_in.particle_qd)

    def awake(self):
        """1 while the volumes are simulated (reads back; outside graph capture only)."""
        return 1 if self.has_free_volumes else int(self.awake_flag.numpy()[0])

    def reset(self, state, **kwargs):
        # Isaac Lab calls reset with an empty device mask twice per step; skip it outside graph capture.
        mask = kwargs.get('world_mask')
        if mask is not None and not wp.get_device(self.model.device).is_capturing and not mask.numpy().any():
            return
        if self.__dict__.get('coupling', 'proxy') == 'one_way':
            self.rigid.reset(state, **kwargs)
            self.soft.reset(state, **kwargs) if hasattr(self.soft, 'reset') else None
            return
        self.coupled.reset(state, **kwargs)

    def notify_model_changed(self, flags):
        if self.__dict__.get('coupling', 'proxy') == 'one_way':
            self.rigid.notify_model_changed(flags)
            self.soft.notify_model_changed(flags)
            return
        self.coupled.notify_model_changed(flags)

    def particle_contacts(self):
        """The coupling's latest rigid-shape/particle contact records, host copies (read only): first particle id of
        each record (n,), shape id (n,) and contact normal (n, 3). A record is a particle within the contact margin
        of a moving rigid shape."""
        if self.__dict__.get('coupling', 'proxy') == 'one_way':
            contacts = self.soft_contacts
        else:
            contacts = self.coupled.get_proxy_contacts('rigid', 'soft')
        if contacts is None:
            return np.empty(0, np.int32), np.empty(0, np.int32), np.empty((0, 3))
        count = min(int(contacts.soft_contact_count.numpy()[0]), contacts.soft_contact_max)
        particles, shapes = contacts.soft_contact_indices.numpy()[:count, 0], contacts.soft_contact_shape.numpy()[:count]
        normals = contacts.soft_contact_normal.numpy()[:count]
        if self.__dict__.get('coupling', 'proxy') == 'one_way':  # the one-way records include the static supports: moving shapes only
            moving = self.model.shape_body.numpy()[shapes] >= 0
            particles, shapes, normals = particles[moving], shapes[moving], normals[moving]
        return particles, shapes, normals

    def check_soft_state(self, state):
        if not np.isfinite(state.particle_q.numpy()).all() or not np.isfinite(state.particle_qd.numpy()).all():
            raise ValueError('Nonfinite soft volume state; reset is required')
