"""Bind a Gaussian background, separate collision floor and independent props.

``collision_corrections`` (optional scene field): static, invisible boxes added where the compiled scan collision
misses geometry that the splats show (e.g. a wall face the voxel collider places 0.2 m too far back). Each entry:
``name``, ``position_m`` (box centre), ``half_extents_m``, ``friction`` and ``reason`` (the measurement behind it).
"""
from humanoid_newton.runtime.project_catalog import asset_file, validate_scene_instances


def validate_collision_corrections(boxes):
    """Validate the shared correction schema for scenes and task layouts."""
    for box in boxes:
        if (not isinstance(box, dict) or set(box) != {'name', 'position_m', 'half_extents_m', 'friction', 'reason'}
                or len(box['position_m']) != 3 or len(box['half_extents_m']) != 3
                or min(box['half_extents_m']) <= 0 or not 0 < box['friction'] <= 2 or not box['reason']):
            raise ValueError(f'Invalid collision correction: {box}')


def validate_gaussian_scene(definition, repo_root=None):
    from humanoid_newton.runtime.project_catalog import REPO_ROOT
    root = REPO_ROOT if repo_root is None else repo_root
    validate_scene_instances(definition, root)
    from humanoid_newton.rendering.scene_lighting import (
        validate_area_lights, validate_distant_lights, validate_shadow_catcher)
    from humanoid_newton.rendering.material_inputs import validate_shader_float_overrides
    validate_area_lights(definition.get('area_lights', []))
    validate_distant_lights(definition.get('distant_lights', []))
    validate_shadow_catcher(definition.get('shadow_catcher'))
    validate_shader_float_overrides(definition.get('shader_float_overrides', []))
    if definition.get('light_probe'):
        probe = definition['light_probe']
        asset_file(probe['asset_id'], probe['field'], root)
    if type(definition.get('asset_lights_enabled', False)) is not bool:
        raise ValueError('asset_lights_enabled must be a boolean')
    validate_collision_corrections(definition.get('collision_corrections', []))
    transform=definition.get('background_transform')
    if transform is not None:
        import math
        if (set(transform)!={'position_m','quaternion_wxyz'} or len(transform['position_m'])!=3
                or len(transform['quaternion_wxyz'])!=4
                or not all(math.isfinite(float(v)) for v in [*transform['position_m'],*transform['quaternion_wxyz']])
                or sum(float(v)**2 for v in transform['quaternion_wxyz'])<1e-12):
            raise ValueError('Background transform requires a finite position and nonzero wxyz quaternion')
    if definition['background_field'] == definition['collision_field']:
        raise ValueError('Gaussian rendering and floor physics require separate source files')
    for field in ('background_field', 'collision_field'):
        path = asset_file(definition['background_asset'], definition[field], root)
        if not path.is_file():
            raise FileNotFoundError(path)


def add_gaussian_scene(scene, definition, root='/World/envs/env_0'):
    from .scene_builder import AssetBinding
    validate_gaussian_scene(definition)
    transform=definition.get('background_transform',dict(position_m=[0.,0.,0.],quaternion_wxyz=[1.,0.,0.,0.]))
    scene.add(AssetBinding(
        'gaussian_background', 'usd',
        str(asset_file(definition['background_asset'], definition['collision_field'])),
        str(asset_file(definition['background_asset'], definition['background_field'])),
        root + '/gaussian_background', 'gaussian_background',
    ),position=transform['position_m'],quaternion=transform['quaternion_wxyz'])
    if 'background_transform' in definition:
        # Apply the same rigid placement to the display reference and native
        # collision import. Source layers and their geometry remain read-only.
        from pxr import UsdGeom,Gf
        from .scene_builder import quaternion_xyzw
        x,y,z,w=quaternion_xyzw(transform['quaternion_wxyz'])
        xf=UsdGeom.Xformable(scene.stage.GetPrimAtPath(root+'/gaussian_background'))
        xf.ClearXformOpOrder();xf.AddTranslateOp().Set(Gf.Vec3d(*transform['position_m']))
        xf.AddOrientOp().Set(Gf.Quatf(w,Gf.Vec3f(x,y,z)))
    if definition.get('collision_corrections'):
        import newton
        import warp as wp
        for box in definition['collision_corrections']:
            half = box['half_extents_m']
            scene.builder.add_shape_box(-1, xform=wp.transform(box['position_m'], wp.quat_identity()),
                hx=half[0], hy=half[1], hz=half[2],
                cfg=newton.ModelBuilder.ShapeConfig(mu=box['friction'], is_visible=False),
                label=root + '/collision_corrections/' + box['name'])
    from .scene_objects import add_scene_objects
    add_scene_objects(scene, definition, root)
    if definition.get('soft_volumes') or scene.manager._home_soft_volumes:
        if scene.manager._home_soft_props:
            # Shell props and soft volumes share no solver yet: keep the furniture's rigid stand-ins instead.
            print('Soft volumes skipped: this scene also has shell soft props; the rigid stand-in pieces stay active', flush=True)
        else:
            from .home_soft.soft_volume import add_soft_volumes, load_soft_volumes
            scene.manager._home_soft_volumes += load_soft_volumes(definition)
            add_soft_volumes(scene.builder, scene.manager._home_soft_volumes)
    if definition.get('garments'):
        # hanging garments (one-way cloth, engine/home_soft/garment.py): after every prop, whose shapes they flag
        from .home_soft.garment import add_garments, load_garments
        scene.manager._home_garments = load_garments(definition)
        add_garments(scene.builder, scene.manager._home_garments)
    if not definition.get('asset_lights_enabled', False):
        from pxr import UsdLux
        prop_scope = root + '/objects/'
        lights = [prim for prim in scene.stage.Traverse()
                  if str(prim.GetPath()).startswith(prop_scope) and prim.HasAPI(UsdLux.LightAPI)]
        for prim in lights:
            prim.SetActive(False)
    from humanoid_newton.rendering.material_inputs import set_shader_float_overrides
    set_shader_float_overrides(scene.stage, root, definition.get('shader_float_overrides', []))
