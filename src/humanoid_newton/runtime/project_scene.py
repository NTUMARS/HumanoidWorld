"""Configured project scene lifecycle shared by physics and snapshot rendering."""
from contextlib import contextmanager

from .project_catalog import asset_file, build_project_scene


@contextmanager
def project_simulation(task: dict, scene_definition: dict, output, *, render=False, extra_assets=()):
    import torch
    from isaaclab.sim import SimulationCfg, build_simulation_context
    from isaaclab_newton.physics import NewtonCfg, NewtonShapeCfg
    from isaaclab.cloner.clone_plan import ClonePlan
    from isaaclab.sensors import Camera, CameraCfg
    from humanoid_newton.engine.manager import SimpleMJWarpSolverCfg
    from humanoid_newton.engine.scene_builder import AssetSceneBuilder, AssetBinding
    from humanoid_newton.engine.rendering import attach_fixed_visuals
    from humanoid_newton.rendering.head_camera import load_head_profile

    physics = task['physics']
    cfg = SimulationCfg(dt=physics['dt_s'], device='cuda:0', physics=NewtonCfg(
        solver_cfg=SimpleMJWarpSolverCfg(use_mujoco_contacts=physics.get('use_mujoco_contacts', False),
            nconmax=physics.get('nconmax'), njmax=physics.get('njmax', 300),
            iterations=physics.get('iterations', 100), ls_iterations=physics.get('ls_iterations', 50),
            ccd_iterations=physics.get('ccd_iterations', 50),
            soft_iterations=physics.get('soft_iterations', 8),
            enable_multiccd=physics.get('enable_multiccd', False),
            coupling_iterations=physics.get('coupling_iterations', 2),
            soft_volume_iterations=physics.get('soft_volume_iterations', 10),
            soft_volume_substeps=physics.get('soft_volume_substeps', 1),
            soft_volume_coupling=physics.get('soft_volume_coupling', 'proxy'),
            soft_volume_hand_feedback=physics.get('soft_volume_hand_feedback', False),
            soft_volume_proxy_bodies=physics.get('soft_volume_proxy_bodies', 'all'),
            soft_volume_hand_margin_m=physics.get('soft_volume_hand_margin_m', 0.),
            soft_contact_ke_n_per_m=physics.get('soft_contact_ke_n_per_m'), impratio=physics.get('impratio', 50.)),
        # Soft volumes replay their own per-branch CUDA graphs (sleep/wake chosen on the host each step);
        # an outer graph would freeze one branch.
        use_cuda_graph=physics['cuda_graph'] and not scene_definition.get('soft_volumes'),
        num_substeps=physics['num_substeps'], collision_decimation=physics.get('collision_decimation', 0),
        default_shape_cfg=NewtonShapeCfg(gap=0., margin=0.)))
    with build_simulation_context(sim_cfg=cfg) as sim:
        sim.physics_manager._home_soft_props = None
        sim.physics_manager._home_soft_volumes = None
        sim.physics_manager._home_garments = None
        sim.physics_manager._joint_behaviors = None  # filled by fixture props (e.g. magnetic fridge doors)
        sim.physics_manager._contact_impulse_config = physics.get('contact_impulse_sensor')
        sim.physics_manager._contact_impulse_runtime = None
        root = '/World/envs/env_0'
        builder = AssetSceneBuilder(sim.physics_manager, sim.stage, load_visual_shapes=True,
                                    newton_contacts=not physics.get('use_mujoco_contacts', False),
                                    usd_convex_hull_shapes=physics.get('usd_convex_hull_shapes', ()))
        builder.builder.begin_world()
        from humanoid_newton.engine.joint_friction import applied_joint_friction, joint_friction_application
        profile_path = asset_file(task['robot_asset'], 'motor_friction')
        friction = applied_joint_friction(profile_path)
        native = friction if joint_friction_application(profile_path) == 'mujoco_native' else None
        friction = None if native else friction
        visual = task['robot_visual_field']
        builder.add(AssetBinding('g1', 'mjcf', str(asset_file(task['robot_asset'], task['robot_mjcf_field'])),
                                str(asset_file(task['robot_asset'], visual)) if visual else None,
                                root + '/g1', 'g1'), tuple(task.get('robot_spawn_translation_m', [0., 0., 0.])),
                    joint_friction=friction, native_joint_friction=native, collision_profile=physics.get('robot_collision_profile_resolved'))
        build_project_scene(builder, scene_definition, root)
        # Experimental articulated props may be layered into a project scene
        # without changing the registered scene definition or its source asset.
        for asset, position, quaternion in extra_assets:
            builder.add(asset, position, quaternion)
        if sim.physics_manager._home_soft_props or sim.physics_manager._home_soft_volumes:
            import newton
            # Full-surface particle contact samples each participating mesh's SDF.
            for i, kind in enumerate(builder.builder.shape_type):
                if (kind in (newton.GeoType.MESH, newton.GeoType.CONVEX_MESH)
                        and int(builder.builder.shape_flags[i]) & int(newton.ShapeFlags.COLLIDE_PARTICLES)):
                    builder.builder.shape_force_sdf[i] = True
        builder.builder.end_world()
        apply_contact_overrides(builder.builder, physics.get('contact_overrides', []))
        attach_fixed_visuals(sim.stage, builder.builder.body_label, root + '/g1')
        author_scene_lighting(sim.stage, scene_definition, root)
        if (render and scene_definition.get('lighting_initialization', {}).get('enabled')
                and task['cameras']['renderer'] != 'ovrtx'):
            raise ValueError('Randomized USD lighting requires ovrtx; disable lighting randomization for other backends')
        sim.set_clone_plan(ClonePlan(sources=(), destinations=(),
            clone_mask=torch.empty((0, 1), dtype=torch.bool, device='cuda:0'),
            env_ids=torch.arange(1, device='cuda:0'), positions=torch.zeros((1, 3), device='cuda:0'),
            global_paths=(root,)))
        cameras = {}
        if render and task['cameras']['renderer'] not in ('opengl', 'newton_warp'):
            profile = load_head_profile(width=task['cameras']['width'], height=task['cameras']['height'])
            enable_head = task['cameras'].get('enable_head_camera', True)
            duplicate_head = task['cameras'].get('duplicate_head_camera', False)
            if duplicate_head and not enable_head:
                raise ValueError('Duplicate head view requires the head camera')
            if task['cameras']['renderer'] == 'ovrtx':
                from humanoid_newton.rendering.shared_ovrtx import SharedCameraOVRTXCfg
                from humanoid_newton.rendering.stage_dump import render_stage_dump_dir
                renderer = SharedCameraOVRTXCfg(camera_fps=task['cameras']['fps'],
                    camera_paths=(('camera', 'head_camera', 'head_camera_b') if duplicate_head else
                                  ('camera', 'head_camera') if enable_head else ('camera',)),
                    samples_per_pixel=task['cameras'].get('samples_per_pixel', 1), log_level='warning',
                    log_file_path=str(output / 'ovrtx.log'), temp_usd_dir=render_stage_dump_dir(output))
            else:
                raise ValueError(f"Unsupported renderer: {task['cameras']['renderer']}")
            from humanoid_newton.rendering.camera_spawns import camera_spawns
            spawns = camera_spawns(task)
            for name, spawn in spawns.items():
                if name == 'head_camera' and not enable_head:
                    continue
                prim_name = 'camera' if name == 'third_person' else name
                cameras[name] = Camera(CameraCfg(prim_path=root + '/' + prim_name, width=profile['width'],
                    height=profile['height'], data_types=['rgb'], update_latest_camera_pose=True,
                    spawn=spawn, renderer_cfg=renderer))
        sim.physics_manager.set_builder(builder.builder)
        sim.reset()
        gl_capture = None
        try:
            if render and task['cameras']['renderer'] in ('opengl', 'newton_warp'):
                from humanoid_newton.rendering.opengl_capture import OpenGLCapture, OpenGLCamera
                if task['cameras']['renderer'] == 'newton_warp':
                    from humanoid_newton.rendering.warp_visual_capture import WarpVisualCapture
                    gl_capture = WarpVisualCapture(sim, task)
                else:
                    gl_capture = OpenGLCapture(sim, task)
                cameras['third_person'] = OpenGLCamera(gl_capture,
                    calibrated=task['cameras'].get('left_view') == 'chest')
                if task['cameras'].get('enable_head_camera', True):
                    cameras['head_camera'] = OpenGLCamera(gl_capture)
            yield sim, cameras
        finally:
            if gl_capture is not None:
                gl_capture.close()
            sim.physics_manager._home_soft_props = None
            sim.physics_manager._home_soft_volumes = None
            sim.physics_manager._home_garments = None
            sim.physics_manager._joint_behaviors = None
            sim.physics_manager._robot_joint_friction = None
            sim.physics_manager._robot_native_friction = None
            sim.physics_manager._joint_friction_runtime = None
            sim.physics_manager._contact_impulse_config = None
            sim.physics_manager._contact_impulse_runtime = None


def apply_contact_overrides(builder, overrides) -> list:
    """MuJoCo contact parameters for selected collision shapes, before the model is finalized.

    Each override: ``shape`` (regex on the shape label) or ``body`` (regex on the owning body's label), and at least
    one of ``solref`` [timeconst, dampratio] (with optional ``solimp`` [dmin, dmax, width, midpoint, power]) and
    ``gap`` (m). MuJoCo mixes a contact pair's parameters, so a hard contact needs both sides set (e.g. the feet and
    the floor). ``gap`` widens the shape's contact detection envelope without generating force before the surfaces
    touch (pairs add their gaps): with the project's zero gap a fast foot is found only once it is already inside the
    floor, after up to one physics step of travel. ``condim`` (MuJoCo contact dimension: 3 sliding friction only,
    6 also torsional and rolling) with ``mu_torsional`` and ``mu_rolling`` (m, MuJoCo's friction[1:]; a pair uses
    the larger condim and each larger coefficient): with the default 3 a bottle rolled across the floor at constant
    speed. ``solmix`` (MuJoCo, default 1) weights this shape's solref/solimp in a pair against the other shape's:
    a large value makes every contact of the shape use its own values. ``optional`` (default false): an override
    that matches no shape is skipped instead of failing (an object only some tasks of a profile add). ``mu``
    sets the sliding friction coefficient. Returns the match counts.
    """
    import re
    import warp as wp

    counts = []
    for item in overrides:
        if (set(item) - {'shape', 'body', 'solref', 'solimp', 'solmix', 'gap', 'condim', 'mu_torsional', 'mu_rolling',
                         'mu', 'reason', 'optional'}
                or ('shape' in item) == ('body' in item) or not {'solref', 'gap', 'condim', 'mu'} & set(item)
                or ('solimp' in item and 'solref' not in item)):
            raise ValueError(f'Invalid contact override: {item}')
        pattern = re.compile(item.get('shape') or item['body'])
        hits = []
        for i, label in enumerate(builder.shape_label):
            owner = builder.shape_body[i]
            target = label if 'shape' in item else (builder.body_label[owner] if owner >= 0 else '')
            if pattern.search(target):
                hits.append(i)
        if not hits:
            if item.get('optional'):
                counts.append(0)
                continue
            raise ValueError(f'Contact override matches no shape: {item}')
        for i in hits:
            if 'gap' in item:
                builder.shape_gap[i] = float(item['gap'])
            if 'condim' in item:
                builder.custom_attributes['mujoco:condim'].values[i] = int(item['condim'])
            if 'solmix' in item:
                builder.custom_attributes['mujoco:geom_solmix'].values[i] = float(item['solmix'])
            if 'mu' in item:
                builder.shape_material_mu[i] = float(item['mu'])
            if 'mu_torsional' in item:
                builder.shape_material_mu_torsional[i] = float(item['mu_torsional'])
            if 'mu_rolling' in item:
                builder.shape_material_mu_rolling[i] = float(item['mu_rolling'])
            if 'solref' not in item:
                continue
            builder.custom_attributes['mujoco:solref'].values[i] = wp.vec2(*item['solref'])
            builder.custom_attributes['mujoco:solref_mode'].values[i] = 1
            if 'solimp' in item:
                solimp = builder.custom_attributes['mujoco:geom_solimp']
                solimp.values[i] = solimp.dtype(*item['solimp'])
        counts.append(len(hits))
    return counts


def author_scene_lighting(stage, scene_definition: dict, root='/World/envs/env_0') -> None:
    """Author resolved lights before renderer ingestion; never edit source assets.

    Rect lights emit along local -Z, with XYZ Euler rotations in world degrees.
    Normalize power so changing emitter size does not also change total power.
    Authored emissive materials remain intact; only UsdLux lights are replaced.
    """
    from pxr import Gf, UsdGeom, UsdLux
    if scene_definition.get('fixture_lights'):
        # home_v1 already authored light emitters at visible fixtures.
        return
    report = scene_definition.get('lighting_initialization')
    if report is None and scene_definition.get('lighting_randomization', {}).get('enabled'):
        raise ValueError('Resolve scene lighting before building the scene')
    if not report or not report['enabled']:
        dome = UsdLux.DomeLight.Define(stage, root + '/light')
        dome.CreateIntensityAttr(scene_definition['light_intensity'])
        probe = scene_definition.get('light_probe')
        if probe:
            path = asset_file(probe['asset_id'], probe['field'])
            if not path.is_file():
                raise FileNotFoundError(path)
            dome.CreateTextureFileAttr(str(path))
            dome.CreateTextureFormatAttr(UsdLux.Tokens.latlong)
            from pxr import Sdf
            dome.GetPrim().CreateAttribute('poleAxis', Sdf.ValueTypeNames.Token).Set('Z')
        elif scene_definition.get('dome_lower') is not None:
            # a task's fill light (layout.lighting dome_lower): the upper hemisphere at the dome's intensity, the
            # lower one (the floor's bounce) at that share of it
            from pxr import Sdf
            from humanoid_newton.rendering.scene_lighting import dome_gradient_texture
            dome.CreateTextureFileAttr(str(dome_gradient_texture(scene_definition['dome_lower'])))
            dome.CreateTextureFormatAttr(UsdLux.Tokens.latlong)
            dome.GetPrim().CreateAttribute('poleAxis', Sdf.ValueTypeNames.Token).Set('Z')
        from humanoid_newton.rendering.scene_lighting import add_area_lights, add_distant_lights, add_shadow_catcher
        add_area_lights(stage, root, scene_definition.get('area_lights', []))
        add_distant_lights(stage, root, scene_definition.get('distant_lights', []))
        add_shadow_catcher(stage, root, scene_definition.get('shadow_catcher'))
        return
    for prim in list(stage.Traverse()):
        if prim.HasAPI(UsdLux.LightAPI):
            UsdLux.LightAPI(prim).CreateIntensityAttr(0.)
    for values in report['lights']:
        path = root + '/randomized_lights/' + values['name']
        if values['type'] == 'dome':
            light = UsdLux.DomeLight.Define(stage, path)
        elif values['type'] == 'rect':
            light = UsdLux.RectLight.Define(stage, path)
            light.CreateWidthAttr(values['width_m'])
            light.CreateHeightAttr(values['height_m'])
            light.CreateNormalizeAttr(values['normalize'])
            transform = UsdGeom.Xformable(light.GetPrim())
            transform.ClearXformOpOrder()
            transform.AddTranslateOp().Set(Gf.Vec3d(*values['position_m']))
            transform.AddRotateXYZOp().Set(Gf.Vec3f(*values['rotation_deg']))
        else:
            raise ValueError(f"Unsupported resolved light type: {values['type']}")
        light.CreateIntensityAttr(values['intensity'])
        light.CreateEnableColorTemperatureAttr(True)
        light.CreateColorTemperatureAttr(values['temperature_k'])
