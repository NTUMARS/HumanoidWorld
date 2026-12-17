"""Shared independent prop import and initial contact support for scene builders."""
from humanoid_newton.runtime.project_catalog import REPO_ROOT, _inside, asset_file


def add_mjcf_instance(scene, path, visual, root, position, angles, *, paper=False,
                      preserve_native_names=False, floating=None):
    """`floating` (default: `paper`) gives the MJCF's root body a free joint instead of fixing it to the world."""
    from pxr import UsdGeom
    from scipy.spatial.transform import Rotation
    import warp as wp

    target = UsdGeom.Xform.Define(scene.stage, root)
    if paper:
        target.GetPrim().GetReferences().AddReference(str(visual), '/World')
    else:
        target.GetPrim().GetReferences().AddReference(str(visual), '/World/garbage_bin')
        target.ClearXformOpOrder()  # Composed layer contains its original placement.
    component = scene.manager.create_builder()
    component.add_mjcf(str(path), floating=paper if floating is None else floating, parse_mujoco_options=False,
        parse_visuals=False, parse_visuals_as_colliders=False,
        no_class_as_colliders=True, enable_self_collisions=False,
        collapse_fixed_joints=False, skip_equality_constraints=False)
    scene.hull_mjcf_collision_meshes(component)
    for i, label in enumerate(component.body_label):
        name = label.rsplit('/', 1)[-1]
        if paper:
            suffix = 'entity' if name == 'entity' else 'entity/' + name
        else:
            suffix = {'garbage_main': '', 'pedal_box': 'pedal/pedal_box',
                      'cover_box': 'cover/cover_box'}.get(name, name)
        body_path = root + ('/' + suffix if suffix else '')
        if not scene.stage.GetPrimAtPath(body_path):
            raise ValueError(f'Missing instance visual body: {body_path}')
        component.body_label[i] = body_path
    if preserve_native_names:
        joints = [name.rsplit('/', 1)[-1] for name in component.joint_label]
        shapes = [name.rsplit('/', 1)[-1] for name in component.shape_label]
        if len(set(joints)) != len(joints) or len(set(shapes)) != len(shapes):
            raise ValueError(f'Ambiguous MJCF native labels for {root}')
        component.joint_label = [root + '/physics/' + name for name in joints]
        component.shape_label = [root + '/physics/' + name for name in shapes]
    else:
        component.joint_label = [root + '/joint_' + str(i) for i in range(component.joint_count)]
        component.shape_label = [root + '/shape_' + str(i) for i in range(component.shape_count)]
    rotation = Rotation.from_euler('xyz', angles, degrees=True).as_quat()
    scene.builder.add_builder(component, xform=wp.transform(position, wp.quat(*rotation)))


def add_scene_objects(scene, definition: dict, root='/World/envs/env_0') -> None:
    """Consume resolved instances exactly once; never sample during construction."""
    scene.manager._home_soft_props = []
    scene.manager._home_soft_volumes = []
    scene.manager._home_garments = []
    add_prop_instances(scene, definition.get('instances', []), root)
    add_prop_instances(scene, definition.get('fixed_objects', []), root, fixed=True)
    articulation = definition.get('articulated')
    if articulation:
        # Legacy kitchen pedal/lid articulation; optional and never randomized. Fixed to the world unless the
        # task layout makes it floating (`articulated_floating`).
        add_mjcf_instance(scene, asset_file(articulation['asset_id'], 'physics_mjcf'),
            asset_file(articulation['visual_asset'], articulation['visual_field']),
            root + '/' + articulation['name'], articulation['position_m'], articulation['rotation_deg'],
            preserve_native_names=True, floating=bool(articulation.get('floating', False)))
        behaviors = articulated_joint_behaviors(articulation['asset_id'], root + '/' + articulation['name'])
        if behaviors:  # applied before every solver substep, as the fixtures' below
            scene.manager._joint_behaviors = (getattr(scene.manager, '_joint_behaviors', None) or []) + behaviors
    if scene.manager._home_soft_props:
        from .home_soft.soft_props import add_soft_props
        add_soft_props(scene.builder, scene.manager._home_soft_props)


def add_soft_surface_instance(scene, instance: dict, body_root: str) -> None:
    """Load a low-poly shell as particles; the USD is visual only, never a rigid body."""
    from pxr import Gf, UsdGeom
    from scipy.spatial.transform import Rotation
    import numpy as np

    from humanoid_newton.runtime.project_catalog import asset_metadata
    from .home_soft.soft_props import SoftProp

    metadata = asset_metadata(instance['asset_id'])
    physics = metadata['physics']
    mesh_path = asset_file(instance['asset_id'], 'deformable_surface')
    with np.load(mesh_path) as data:
        local = np.asarray(data['vertices_m'], dtype=np.float64)
        faces = np.asarray(data['triangles'], dtype=np.int32)
    if len(faces) >= 2000 or len(faces) != physics['triangle_count']:
        raise ValueError(f"Invalid deformable mesh budget: {instance['name']}")
    position = np.asarray(instance['position_m'], dtype=np.float64)
    quaternion = Rotation.from_euler('xyz', instance['rotation_deg'], degrees=True).as_quat()
    world = Rotation.from_quat(quaternion).apply(local) + position
    target = UsdGeom.Xform.Define(scene.stage, body_root)
    target.GetPrim().GetReferences().AddReference(str(asset_file(instance['asset_id'], 'newton_usd')), '/World')
    target.AddTranslateOp().Set(Gf.Vec3d(*position))
    target.AddRotateXYZOp().Set(Gf.Vec3f(*instance['rotation_deg']))
    physics_key = physics.get('source_config', metadata['id'].split(':')[-1].removeprefix('soft_'))
    scene.manager._home_soft_props.append(SoftProp(
        key=physics_key, body_name=instance['name'], path=body_root, start=0,
        vertices=world, faces=faces, mass_kg=float(physics['mass_kg']),
        young_pa=float(physics['young_pa']), thickness_m=float(physics['thickness_m']),
        poisson=float(physics['poisson']), sealed=bool(physics['sealed']),
        color=(.8, .8, .8, 1.), origin=position, quaternion=quaternion,
        physics_visual_lod=True))


def add_soft_volume_instance(scene, instance: dict, body_root: str) -> None:
    """Collect a registered free tetrahedral prop; its USD contains display geometry only."""
    from pxr import Gf, UsdGeom
    from .home_soft.soft_volume import load_registered_soft_volume

    volume = load_registered_soft_volume(instance, body_root)
    target = UsdGeom.Xform.Define(scene.stage, body_root)
    target.GetPrim().GetReferences().AddReference(str(asset_file(instance['asset_id'], 'newton_usd')))
    target.AddTranslateOp().Set(Gf.Vec3d(*instance['position_m']))
    target.AddRotateXYZOp().Set(Gf.Vec3f(*instance['rotation_deg']))
    scene.manager._home_soft_volumes.append(volume)


def articulated_joint_behaviors(asset_id, body_root: str) -> list:
    """Joint behaviours declared in an MJCF articulation's asset.json (``joint_behaviors``), keyed by its native joint
    labels (`<body_root>/physics/<joint name>`, add_mjcf_instance with preserve_native_names)."""
    from humanoid_newton.runtime.project_catalog import asset_metadata
    from .joint_behaviors import validate_joint_behavior
    specs = asset_metadata(asset_id).get('joint_behaviors', [])
    for spec in specs:
        validate_joint_behavior(spec)
    return [dict(spec, joint_path=body_root + '/physics/' + spec['joint']) for spec in specs]


def fixture_joint_behaviors(source_usd, body_root: str) -> list:
    """Joint behaviours declared beside an articulated USD prop, keyed by the prop's native joint labels.

    Prop joints are relabelled `<body_root>/physics/<joint name>` when the prop is added (below).
    """
    from .joint_behaviors import asset_joint_behaviors

    def label(joint):
        return body_root + '/physics/' + joint.rsplit('/', 1)[-1]
    return [dict(spec, joint_path=label(spec['joint']),
                 **({'handle_joint_path': label(spec['handle_joint'])} if 'handle_joint' in spec else {}))
            for spec in asset_joint_behaviors(source_usd)]


def type_group_prims(prim) -> None:
    """Type the typeless group prims under a prop (e.g. a package's `def "PBR"`) as Xform in the scene layer.

    OVRTX places them correctly at load, but does not pass an animated body transform through a typeless
    prim, so a moved prop leaves its meshes behind as a frozen copy in videos.
    """
    from pxr import Usd, UsdGeom
    for item in list(Usd.PrimRange(prim)):
        if not item.GetTypeName() and any(c.IsA(UsdGeom.Imageable) for c in Usd.PrimRange(item)):
            item.SetTypeName('Xform')


def add_prop_instances(scene, instances: list, root: str, *, fixed=False) -> None:
    """Load independent rigid, articulated USD/paper, or deformable props.

    For fixed articulated USD instances, only the articulation base is fixed;
    authored joints retain their degrees of freedom and their visual body paths.
    """
    from pxr import Usd, UsdGeom
    from scipy.spatial.transform import Rotation
    import numpy as np
    import warp as wp
    import newton

    for instance in instances:
        asset_name, asset_id = instance['name'], instance['asset_id']
        position, angles = instance['position_m'], instance['rotation_deg']
        body_root = root + '/objects/' + asset_name
        # Opt-in: collide as the asset's authored physics:approximation (e.g. a convex hull), not its triangle mesh.
        authored_approximation = 'collision_approximation' in instance
        if authored_approximation and (instance['collision_approximation'] != 'authored'
                                       or instance['loader'] not in ('rigid_usd', 'articulated_usd')):
            raise ValueError(f"collision_approximation must be 'authored' on a rigid_usd or articulated_usd prop: {asset_name}")
        if instance['loader'] == 'soft_volume':
            if fixed:
                raise ValueError('Deformable volumes must be dynamic props')
            add_soft_volume_instance(scene, instance, body_root)
            continue
        visual = (_inside(REPO_ROOT, instance['adapter_usd']) if 'adapter_usd' in instance
                  else asset_file(asset_id, 'newton_usd'))
        if instance['loader'] == 'soft_surface':
            if fixed:
                raise ValueError('Deformable surfaces must be dynamic props')
            add_soft_surface_instance(scene, instance, body_root)
            continue
        if instance['loader'] == 'compliant_paper_mjcf':
            if fixed:
                raise ValueError('Compliant paper is only supported as a dynamic prop')
            add_mjcf_instance(scene, asset_file(asset_id, 'physics_mjcf'), visual,
                      body_root, position, angles, paper=True)
            continue
        source_visual = visual
        # Optional uniform `scale`: a baked, cached scaled copy of the USD serves
        # physics and display alike (assets/scaled_usd.py). Absent or 1.0: the registered file.
        if float(instance.get('scale', 1.)) != 1.:
            if instance['loader'] not in ('rigid_usd', 'articulated_usd'):
                raise ValueError(f'scale is supported on rigid_usd / articulated_usd props only: {asset_name}')
            from humanoid_newton.assets.scaled_usd import scaled_usd
            visual = scaled_usd(visual, float(instance['scale']))
        target = UsdGeom.Xform.Define(scene.stage, body_root)
        target.GetPrim().GetReferences().AddReference(str(visual))
        type_group_prims(target.GetPrim())
        physical_stage = Usd.Stage.CreateInMemory()
        # An in-memory stage defaults to Y-up; Newton would then rotate the Z-up
        # prop by another 90 degrees about x and spawn it on its side.
        UsdGeom.SetStageUpAxis(physical_stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(physical_stage, 1.)
        physical_root = UsdGeom.Xform.Define(physical_stage, body_root)
        physical_root.GetPrim().GetReferences().AddReference(str(visual))
        component = scene.manager.create_builder()
        component.add_usd(physical_stage, root_path=body_root, floating=not fixed,
            parse_mujoco_options=False, load_visual_shapes=False,
            skip_mesh_approximation=not authored_approximation)
        if instance['loader'] == 'articulated_usd':
            if component.body_count < 2 or component.joint_dof_count < 1:
                raise ValueError(f'Expected a multi-body USD articulation: {asset_name}')
            if len(set(component.body_label)) != component.body_count:
                raise ValueError(f'Duplicate articulated body labels: {asset_name}')
            for label in component.body_label:
                if (not label.startswith(body_root + '/')
                        or not scene.stage.GetPrimAtPath(label)):
                    raise ValueError(f'Missing composed articulation body: {label}')
            behaviors = fixture_joint_behaviors(source_visual, body_root)
            if behaviors:
                # Same hook as home_001 fixtures: the manager applies them before every solver substep.
                scene.manager._joint_behaviors = (getattr(scene.manager, '_joint_behaviors', None) or []) + behaviors
        elif component.body_count != 1:
            raise ValueError(f'Expected one rigid prop body: {asset_name}')
        # USD free joints often arrive as the same bare "joint_1" label for
        # every independent prop. Native snapshots require unique identities.
        component.joint_label = [body_root + '/physics/' + label.rsplit('/', 1)[-1]
                                 for label in component.joint_label]
        for joint, degrees in instance.get('initial_joint_deg', {}).items():
            # Initial coordinate of a one-DOF joint (e.g. a door that starts open); body poses follow at eval_fk.
            index = component.joint_label.index(body_root + '/physics/' + joint)
            component.joint_q[component.joint_q_start[index]] = np.radians(degrees)
        geometry = instance.get('placement', {}).get('geometry', {})
        radius = geometry.get('support_sphere_radius_m', 0.)
        if radius:
            if instance['loader'] == 'articulated_usd':
                raise ValueError('Articulated USD support geometry must be authored in the asset')
            # Vendor proxies can be inset 3-5 mm from the visible base. Add a
            # zero-mass contact sphere whose bottom touches that base. Store the
            # geometry in the resolved instance so replay uses the same shape.
            base = Rotation.from_euler('xyz', geometry['base_rotation_deg'], degrees=True)
            point = np.asarray(geometry['support_point_m']) + [0., 0., radius]
            assembly_point = base.inv().apply(point)
            local_point = wp.transform_point(wp.transform_inverse(component.body_q[0]),
                                             wp.vec3(*assembly_point))
            component.add_shape_sphere(0, xform=wp.transform(local_point, wp.quat_identity()),
                radius=radius, cfg=newton.ModelBuilder.ShapeConfig(density=0., mu=.65, is_visible=False),
                label=body_root + '/initial_support')
        physics_angles = instance.get('physics_rotation_deg', angles)
        rotation = Rotation.from_euler('xyz', physics_angles, degrees=True).as_quat()
        scene.builder.add_builder(component, xform=wp.transform(position, wp.quat(*rotation)))
