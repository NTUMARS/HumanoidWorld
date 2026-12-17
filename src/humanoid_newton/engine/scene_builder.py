"""Route fixed SIMPLE assets through Newton's native MJCF/USD importers."""
from dataclasses import dataclass
import math


def quaternion_xyzw(quaternion):
    values = tuple(float(x) for x in quaternion)
    if len(values) != 4 or not all(math.isfinite(x) for x in values) or sum(x*x for x in values) <= 1e-16:
        raise ValueError("Authored quaternion must be finite, nonzero wxyz")
    # MuJoCo normalizes authored quaternions (recorded Sofa uses .7071).
    norm = math.sqrt(sum(x*x for x in values))
    w, x, y, z = (x / norm for x in values)
    return x, y, z, w



@dataclass(frozen=True)
class AssetBinding:
    logical_name: str
    physics_source: str
    physics_uri: str | None
    visual_uri: str | None
    root_prim_path: str
    name_prefix: str
    expected_joints: tuple[str, ...] = ()
    task_tags: frozenset[str] = frozenset()

    def __post_init__(self):
        if self.physics_source not in ('mjcf', 'usd', 'none'):
            raise ValueError(f'Unknown physics source: {self.physics_source}')
        if (self.physics_source == 'none') != (self.physics_uri is None):
            raise ValueError('Physical assets require a URI; visual-only assets forbid it')
        if not self.logical_name or not self.name_prefix or not self.root_prim_path.startswith('/'):
            raise ValueError('Asset names and an absolute prim path are required')


def apply_mjcf_inertias(component, source_parameters, source_body_names):
    """Preserve CPU-compiled authored inertials before native model finalization."""
    import mujoco
    import numpy as np
    import warp as wp

    for bi, name in enumerate(source_body_names):
        si = source_parameters.body(name).id
        mass = float(source_parameters.body_mass[si])
        if mass == 0.:
            continue
        inertia_rotation = np.empty(9)
        mujoco.mju_quat2Mat(inertia_rotation, source_parameters.body_iquat[si])
        inertia_rotation = inertia_rotation.reshape(3, 3)
        inertia = inertia_rotation @ np.diag(source_parameters.body_inertia[si]) @ inertia_rotation.T
        component.body_mass[bi] = mass
        component.body_inv_mass[bi] = 1. / mass
        component.body_com[bi] = wp.vec3(*source_parameters.body_ipos[si])
        component.body_inertia[bi] = wp.mat33(*inertia.ravel())
        component.body_inv_inertia[bi] = wp.mat33(*np.linalg.inv(inertia).ravel())


class AssetSceneBuilder:
    def __init__(self, manager, stage, *, load_visual_shapes=False, newton_contacts=False, usd_convex_hull_shapes=()):
        self.manager = manager
        self.stage = stage
        self.load_visual_shapes = load_visual_shapes
        self.newton_contacts = newton_contacts
        # Shape-label regexes of USD collision meshes collided as the convex hulls their USD authors (see
        # hull_usd_collision_meshes); default none, every other USD mesh keeps its triangles as before.
        self.usd_convex_hull_shapes = tuple(usd_convex_hull_shapes)
        if newton_contacts:
            # Allocate contact forces with the first Contacts buffer. A reader added after
            # solver start otherwise keeps Isaac Lab's force-less collision-pipeline buffer,
            # and reallocating it then would bypass a captured CUDA graph.
            manager.request_extended_contact_attribute('force')
        self.builder = manager.create_builder()
        self.import_counts = {}
        self.manager._robot_joint_friction = []
        self.manager._robot_native_friction = []

    def add(self, asset, position=(0., 0., 0.), quaternion=(1., 0., 0., 0.), *, body_visual_names=None, marker_bodies=(), source_inertias=False, joint_friction=None, native_joint_friction=None, collision_profile=None):
        from pathlib import Path
        from pxr import Usd, UsdGeom, UsdPhysics
        import warp as wp
        from newton.usd import SchemaResolverMjc, SchemaResolverNewton

        if asset.logical_name in self.import_counts:
            raise ValueError(f'Duplicate asset: {asset.logical_name}')
        for uri in (asset.physics_uri, asset.visual_uri):
            if uri is not None and not Path(uri).is_file():
                raise FileNotFoundError(uri)
        rotation = quaternion_xyzw(quaternion)
        root = UsdGeom.Xform.Define(self.stage, asset.root_prim_path)
        if asset.visual_uri:
            if not root.GetPrim().GetReferences().AddReference(asset.visual_uri):
                raise ValueError(f'Cannot reference visual asset {asset.visual_uri}')
        before = self.counts()
        if asset.physics_source == 'none':
            after = self.counts()
            self.import_counts[asset.logical_name] = {key: after[key] - before[key] for key in before}
            return

        component = self.manager.create_builder()
        if asset.physics_source == 'mjcf':
            import xml.etree.ElementTree as ET
            import mujoco

            source_parameters = mujoco.MjModel.from_xml_path(asset.physics_uri)
            if asset.visual_uri is None:
                from humanoid_newton.rendering.mjcf_visuals import attach_mjcf_visuals
                attach_mjcf_visuals(self.stage, asset.root_prim_path, source_parameters)

            component.add_mjcf(asset.physics_uri, parse_mujoco_options=False,
                               ctrl_direct=True, parse_meshes=True,
                               parse_visuals=self.load_visual_shapes or asset.visual_uri is None)
            # The source MJCF hierarchy differs from the existing G1 USD hierarchy.
            # Bind by unique authored rigid-body names, then publish those actual prim paths.
            rigid_prims = {}
            for prim in Usd.PrimRange(root.GetPrim()):
                if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                    rigid_prims.setdefault(prim.GetName(), []).append(str(prim.GetPath()))
            if body_visual_names is not None:
                expected_visuals = {name for name in body_visual_names.values() if name is not None}
                if set(rigid_prims) != expected_visuals:
                    raise ValueError(f'Unexpected explicit USD rigid-body set: {set(rigid_prims)}')
                usd_joints = set()
                for prim in Usd.PrimRange(root.GetPrim()):
                    if not prim.IsA(UsdPhysics.Joint):
                        continue
                    if prim.GetName() == 'root_joint' and prim.IsA(UsdPhysics.FixedJoint):
                        joint = UsdPhysics.Joint(prim)
                        if joint.GetBody0Rel().GetTargets() or [p.name for p in joint.GetBody1Rel().GetTargets()] != ['base']:
                            raise ValueError('Unexpected oven USD world anchor')
                        continue
                    usd_joints.add(prim.GetName())
                if usd_joints != set(asset.expected_joints):
                    raise ValueError(f'Unexpected explicit USD joint set: {usd_joints}')
            labels = []
            # Six empty fingertip marker bodies exist only in the MJCF. They
            # have no visual geometry; give them explicit empty USD transforms.
            marker_names = {b.get('name') for b in ET.parse(asset.physics_uri).iter('body')
                            if len(b) == 0}
            source_body_names = [s.rsplit("/", 1)[-1] for s in component.body_label]
            if body_visual_names is not None and set(source_body_names) != set(body_visual_names):
                raise ValueError("Explicit visual mapping does not cover exact imported body set")
            for label in component.body_label:
                body_name = label.rsplit('/', 1)[-1]
                visual_name = body_visual_names[body_name] if body_visual_names is not None else body_name
                candidates = rigid_prims.get(visual_name, [])
                if not candidates and (body_name in marker_names or body_name in marker_bodies):
                    marker_group = 'newton_markers' if body_name in marker_bodies else 'markers'
                    marker_path = f'{asset.root_prim_path}/{marker_group}/{body_name}'
                    UsdGeom.Xform.Define(self.stage, marker_path)
                    candidates = [marker_path]
                if len(candidates) != 1:
                    raise ValueError(f'Ambiguous/missing visual body {label}: {candidates}')
                labels.append(candidates[0])
            component.body_label = labels
            component.joint_label = [f'{asset.name_prefix}/{s.rsplit("/", 1)[-1]}'
                                     for s in component.joint_label]
            component.shape_label = [f'{asset.name_prefix}/{s}' for s in component.shape_label]
            from newton import ShapeFlags
            # Resolve MJCF default classes through the source compiler for this
            # parameter oracle. No CPU integration; native importer owns physics.
            import mujoco
            for bi, label in enumerate(component.body_label):
                source_body = source_parameters.body(source_body_names[bi]).id
                geoms = [i for i in range(source_parameters.ngeom)
                         if source_parameters.geom_bodyid[i] == source_body and
                         (source_parameters.geom_contype[i] or source_parameters.geom_conaffinity[i])]
                shapes = [i for i, owner in enumerate(component.shape_body) if owner == bi
                          and component.shape_flags[i] & ShapeFlags.COLLIDE_SHAPES]
                if len(geoms) != len(shapes):
                    raise ValueError(f'Cannot resolve authored collision shapes for {label}')
                for geom, i in zip(geoms, shapes, strict=True):
                    authored_name = source_parameters.geom(geom).name
                    if not authored_name and source_parameters.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH:
                        authored_name = source_parameters.mesh(int(source_parameters.geom_dataid[geom])).name
                    if 'hand' in authored_name or 'gripper' in authored_name:
                        component.custom_attributes['mujoco:solref'].values[i] = wp.vec2(.005, 1.)
                        component.custom_attributes['mujoco:solref_mode'].values[i] = 1
                        solimp = component.custom_attributes['mujoco:geom_solimp']
                        solimp.values[i] = solimp.dtype(.9, .99, .0001, .5, 2.)
            if collision_profile is not None:
                import re
                from newton import GeoType, ShapeFlags
                pattern = re.compile(collision_profile['body_pattern'])
                hits = 0
                for i,body in enumerate(component.shape_body):
                    if (body >= 0 and component.shape_type[i] == GeoType.MESH
                            and component.shape_flags[i]&ShapeFlags.COLLIDE_SHAPES
                            and pattern.search(component.body_label[body])):
                        mesh = component.shape_source[i].copy()
                        mesh.maxhullvert = collision_profile['max_vertices']
                        component.shape_source[i] = mesh
                        hits += 1
                if not hits:
                    raise ValueError('Registered collision precision profile matched no MJCF collision meshes')
            self.hull_mjcf_collision_meshes(component)
            if source_inertias:
                # MJCFs without explicit inertials can rely on MuJoCo's convex
                # mesh inference (including visual groups). Newton's signed
                # volume integration differs for these open PartNet meshes.
                # Transfer the CPU-compiled parameter oracle into native builder
                # inertials before finalize; no CPU state/step is used.
                apply_mjcf_inertias(component, source_parameters, source_body_names)
            missing = set(asset.expected_joints) - {s.rsplit('/', 1)[-1] for s in component.joint_label}
            if missing:
                raise ValueError(f'Missing expected joints: {sorted(missing)}')
        else:
            # Import a stage containing only this asset: HSSD and G1 visual USD
            # can never be picked up by the USD physics importer.
            physical_stage = Usd.Stage.CreateInMemory()
            # Stage metadata is not composed through a prim reference. Preserve
            # the source frame/units instead of inheriting USD's Y-up defaults.
            source_stage = Usd.Stage.Open(asset.physics_uri)
            UsdGeom.SetStageUpAxis(physical_stage, UsdGeom.GetStageUpAxis(source_stage))
            UsdGeom.SetStageMetersPerUnit(physical_stage, UsdGeom.GetStageMetersPerUnit(source_stage))
            physical_root = UsdGeom.Xform.Define(physical_stage, asset.root_prim_path)
            physical_root.GetPrim().GetReferences().AddReference(asset.physics_uri)
            component.add_usd(physical_stage, root_path=asset.root_prim_path,
                              schema_resolvers=[SchemaResolverMjc(), SchemaResolverNewton()],
                              parse_mujoco_options=False, load_visual_shapes=False)
            self.hull_usd_collision_meshes(component, physical_stage)
        if joint_friction:
            expected = {f'{asset.name_prefix}/{name}' for name in joint_friction}
            if not expected <= set(component.joint_label):
                raise ValueError(f'Missing robot friction joints: {sorted(expected - set(component.joint_label))}')
            self.manager._robot_joint_friction.extend(
                dict(joint_path=f'{asset.name_prefix}/{name}', parameters=values)
                for name, values in joint_friction.items())
        if native_joint_friction:  # {joint: (Fs, Fd, Va)}, applied to the finalized model by the manager (_build_solver)
            expected = {f'{asset.name_prefix}/{name}' for name in native_joint_friction}
            if not expected <= set(component.joint_label):
                raise ValueError(f'Missing robot friction joints: {sorted(expected - set(component.joint_label))}')
            self.manager._robot_native_friction.extend(
                (f'{asset.name_prefix}/{name}', float(fs), float(fd)) for name, (fs, fd, _) in native_joint_friction.items())
        self.builder.add_builder(component, xform=wp.transform(position, wp.quat(*rotation)))
        after = self.counts()
        self.import_counts[asset.logical_name] = {key: after[key] - before[key] for key in before}

    def hull_mjcf_collision_meshes(self, component):
        """Under Newton contacts, collide a component's MJCF mesh geoms as convex hulls, as MuJoCo does.

        Newton's pipeline would otherwise use the raw triangles, and open meshes (35 of 124 on
        G1 + INSPIRE) then report false deep contacts. The importer's hull cap (``maxhullvert``)
        is also what MuJoCo receives, so both contact backends collide the same shapes.
        """
        if not self.newton_contacts:
            return
        from newton import GeoType, ShapeFlags
        shapes = [i for i in range(component.shape_count)
                  if component.shape_type[i] == GeoType.MESH and component.shape_flags[i] & ShapeFlags.COLLIDE_SHAPES]
        if shapes:
            component.approximate_meshes('convex_hull', shape_indices=shapes, raise_on_failure=True)

    def hull_usd_collision_meshes(self, component, stage):
        """Under Newton contacts, collide the USD collision meshes matching ``usd_convex_hull_shapes`` whose prims
        author ``physics:approximation`` convexHull as convex meshes. This import (with the MJC/Newton schema
        resolvers) keeps every USD collision mesh a triangle mesh whatever its authored approximation, while a plain
        ``add_usd`` makes the convex hull a convex mesh: a 202 g chip barrel landing upright at 3.4 m/s went
        through the pedal bin's 2 cm floor box as a triangle mesh and was shot out of the bin, or tipped the bin, in
        about one drop in five, never as the convex hull. Opt-in per shape: 51 project USD props author convex hulls,
        and their tasks were tuned with triangle meshes."""
        if not (self.newton_contacts and self.usd_convex_hull_shapes):
            return
        import re
        from newton import GeoType, ShapeFlags
        from pxr import UsdPhysics
        patterns = [re.compile(p) for p in self.usd_convex_hull_shapes]
        shapes = []
        for i in range(component.shape_count):
            label = str(component.shape_label[i])
            if (component.shape_type[i] != GeoType.MESH or not component.shape_flags[i] & ShapeFlags.COLLIDE_SHAPES
                    or not any(p.search(label) for p in patterns)):
                continue
            prim = stage.GetPrimAtPath(label)
            approximation = (UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get()
                             if prim and prim.HasAPI(UsdPhysics.MeshCollisionAPI) else None)
            if approximation != UsdPhysics.Tokens.convexHull:
                raise ValueError(f'{label}: usd_convex_hull_shapes matches a mesh not authored as a convex hull '
                                 f'({approximation})')
            shapes.append(i)
        if shapes:
            component.approximate_meshes('convex_hull', shape_indices=shapes, raise_on_failure=True)

    def counts(self):
        return {'bodies': self.builder.body_count, 'joints': self.builder.joint_count,
                'shapes': self.builder.shape_count}
