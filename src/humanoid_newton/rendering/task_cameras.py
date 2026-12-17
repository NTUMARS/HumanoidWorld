"""Source Layout camera mounts, visual composition and native renderer boundary."""
import json
from pathlib import Path
import numpy as np
from humanoid_newton.engine.rendering import validate_resolution, renderer_config, RenderFrame
from humanoid_newton.engine.scene_builder import quaternion_xyzw


def surface_center(centroid, axes, half_extent):
    """Original Isaac OBB corners 2,3,6,7: the source local-Y face."""
    return np.asarray(centroid) + np.asarray(axes)[1] * np.asarray(half_extent)[1]


def camera_specs(task, bindings, width, height):
    validate_resolution(width, height)
    # Fail explicitly: native Warp/plain camera readback cannot honor off-axis calibration.
    for camera in task.layout.cameras.values():
        w, h = camera.resolution
        if not np.allclose([camera.fx, camera.cx, camera.cy], [camera.fy, w/2, h/2], atol=1e-6):
            raise ValueError('Task cameras currently require centered square-pixel source calibration')
    fixed = {b['source']: b['path'] for b in bindings.fixed_visuals}
    root = bindings.robot.root_prim_path
    result = {}
    for key, camera in task.layout.cameras.items():
        if camera.mount == 'eye_on_base':
            # Original Isaac Articulation redirects pose writes to its root link.
            # Its namespace ancestor (the original eye_on_base mount) stays static.
            parent = root + '/' + task.robot.robot_ns
        elif camera.mount in ('eye_in_head', 'eye_in_hand'):
            link = task.robot.head_cam_link if camera.mount == 'eye_in_head' else task.robot.wrist_cam_link
            if key == 'wrist_left':
                link = link.replace('right', 'left')
            original = root + '/' + link
            matches = [path for path in fixed if path.endswith('/'+link)]
            if len(matches) == 1:
                original = matches[0]
            parent = fixed.get(original, original)
        else:
            raise ValueError(f'Unsupported original camera mount: {camera.mount}')
        w, h = camera.resolution
        quat = list(quaternion_xyzw(camera.pose.quaternion))
        result[key] = dict(parent=parent, path=parent+'/'+key, mount=camera.mount,
            position=list(map(float,camera.pose.position)), quaternion_wxyz=[quat[3],*quat[:3]], quaternion_xyzw=quat,
            convention='world', source_resolution=[w,h], width=width, height=height,
            focal_length=float(camera.focal_length), horizontal_aperture=float(camera.focal_length*w/camera.fx),
            vertical_aperture=float(camera.focal_length*h/camera.fy), clipping_range=[.01,10.],
            output_intrinsics=[float(camera.fx*width/w),float(camera.fy*height/h),width/2,height/2])
    return result


def repair_hssd(source, output):
    """Small stronger layer; leave canonical geometry, materials and textures untouched."""
    import hashlib
    import os
    from pxr import Sdf, Usd
    source, output = Path(source), Path(output)
    derived = output / 'hssd-references.usda'
    layer = Sdf.Layer.CreateNew(str(derived))
    layer.subLayerPaths = [str(source)]
    original = Sdf.Layer.FindOrOpen(str(source))
    layer.defaultPrim = original.defaultPrim
    changes = []

    def replacement(asset, source_layer, prim):
        resolved = os.path.normpath(os.path.join(str(Path(source_layer).parent), asset))
        if Path(resolved).is_file():
            return None
        parts = Path(asset).parts
        category = next((name for name in ('props', 'textures') if name in parts), None)
        if category is None:
            return None
        target = (source.parent / category / Path(asset).name).resolve()
        if not target.is_file():
            matches = [p for p in (source.parent/category).iterdir() if p.name.casefold()==target.name.casefold()]
            if len(matches)==1:
                target=matches[0].resolve()
        if not target.is_relative_to((source.parent/category).resolve()) or not target.is_file():
            raise FileNotFoundError(f'HSSD dependency cannot be repaired: {asset}: {target}')
        changes.append(dict(source_layer=source_layer, source_prim=str(prim), original_asset_path=asset,
            resolved_bad_path=resolved,replacement_path=str(target),
            replacement_sha256=hashlib.sha256(target.read_bytes()).hexdigest()))
        return str(target)

    def visit(path):
        spec = original.GetPrimAtPath(path)
        if not spec:
            return
        refs = spec.referenceList.GetAppliedItems()
        new = []
        changed = False
        for ref in refs:
            fixed = replacement(ref.assetPath, str(source), path) if ref.assetPath else None
            changed |= fixed is not None
            new.append(Sdf.Reference(fixed or ref.assetPath, ref.primPath, ref.layerOffset, ref.customData))
        if changed:
            Sdf.CreatePrimInLayer(layer,path).referenceList.explicitItems = new
    original.Traverse(Sdf.Path.absoluteRootPath,visit)
    layer.Save()
    stage = Usd.Stage.Open(layer)
    # Material references now compose. Override transitive texture assets at their composed paths.
    for prim in stage.Traverse():
        for attr in prim.GetAttributes():
            value = attr.Get()
            if isinstance(value,Sdf.AssetPath) and value.path:
                stack = attr.GetPropertyStack()
                owner = stack[0].layer.realPath if stack else str(source)
                fixed = replacement(value.path,owner,attr.GetPath())
                if fixed:
                    attr.Set(Sdf.AssetPath(fixed))
    layer.Save()
    errors = stage.GetCompositionErrors()
    if errors:
        raise ValueError(f'HSSD derived composition errors: {errors}')
    (output/'hssd-reference-repairs.json').write_text(json.dumps(changes,indent=2)+'\n')
    return derived


def setup_visuals(stage, task, bindings, output):
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, UsdPhysics
    hssd = bindings.hssd
    scene_root = bindings.scene_root
    repaired = repair_hssd(hssd['uri'],output)
    root = hssd['root_prim_path']
    prim = stage.GetPrimAtPath(root)
    prim.GetReferences().ClearReferences()
    prim.GetReferences().AddReference(str(repaired))
    xform = UsdGeom.Xformable(prim)
    xform.ClearXformOpOrder()
    translate = xform.AddTranslateOp()
    translate.Set((0.,0.,0.))
    xform.AddRotateXYZOp().Set(tuple(hssd['center_orientation']))
    xform.AddScaleOp().Set((hssd['scale'],)*3)
    surface = stage.GetPrimAtPath(hssd['config']['surface']['prim_path'].replace('/World',root,1))
    if not surface:
        raise ValueError('Original HSSD surface prim missing')
    bound = UsdGeom.BBoxCache(Usd.TimeCode.Default(),[UsdGeom.Tokens.default_,UsdGeom.Tokens.render],
                             useExtentsHint=True,ignoreVisibility=True).ComputeWorldBound(surface)
    center = surface_center(bound.ComputeCentroid(),bound.GetMatrix().ExtractRotationMatrix(),bound.GetRange().GetSize()/2)
    offset = -center + np.asarray(hssd['center_offset'],dtype=np.float32)
    if task.robot.uid == 'g1_sonic':
        offset[2] = 0
    translate.Set(tuple(map(float,offset)))
    for key in ('surface','surface2'):
        if hssd['config'].get(key):
            target = stage.GetPrimAtPath(hssd['config'][key]['prim_path'].replace('/World',root,1))
            UsdGeom.Imageable(target).CreateVisibilityAttr().Set(UsdGeom.Tokens.invisible)
    ceiling=stage.GetPrimAtPath(root+'/ceilings')
    if ceiling:
        UsdGeom.Imageable(ceiling).CreateVisibilityAttr().Set(UsdGeom.Tokens.inherited)
    UsdGeom.Imageable(prim).CreateVisibilityAttr().Set(UsdGeom.Tokens.inherited)
    hssd.update(derived_uri=str(repaired),surface_center=center.tolist(),translation=offset.tolist())
    lights=task.layout.lights
    if lights:
        center_prim=UsdGeom.Xform.Define(stage,scene_root+'/LightCenter')
        center_prim.AddTranslateOp().Set(tuple(lights[0].center_light_postion))
        q=lights[0].center_light_orientation
        center_prim.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(float(q[0]),*map(float,q[1:])))
        for light in lights:
            lp=stage.DefinePrim(scene_root+'/LightCenter/'+light.uid,light.type)
            lx=UsdGeom.Xformable(lp)
            lx.AddTranslateOp().Set(tuple(light.pose.position))
            lx.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(1,0,0,0))
            for name,value in [('radius',light.light_radius),('length',light.light_length),
                               ('intensity',light.light_intensity),('colorTemperature',light.light_color_temperature)]:
                lp.CreateAttribute('inputs:'+name,Sdf.ValueTypeNames.Float).Set(float(value))
            lp.CreateAttribute('inputs:enableColorTemperature',Sdf.ValueTypeNames.Bool).Set(True)
    from fnmatch import fnmatchcase
    overrides=[]
    # Isaac4.5 SingleArticulation.prim_path exposes its redirected articulation
    # view root, not the requested namespace. Its Looks selector is a source no-op
    # for this G1 USD (Looks is a sibling of root_joint/pelvis).
    api_roots=[str(p.GetPath()) for p in Usd.PrimRange(stage.GetPrimAtPath(bindings.robot.root_prim_path))
               if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
    if len(api_roots)!=1:
        raise ValueError(f'Ambiguous source articulation material selector: {api_roots}')
    robot_selector=api_roots[0]+'/Looks/material_*/Shader'
    for prim in stage.Traverse():
        path=str(prim.GetPath())
        material=None
        if fnmatchcase(path,robot_selector):
            material=task.layout.robot.shaders
        for key in bindings.object_names:
            if fnmatchcase(path,f'{scene_root}/objects/{key}/Looks/material_*/material_*'):
                material=task.layout.actors[key].material
        if material is not None and prim.IsA(UsdShade.Shader):
            shader=UsdShade.Shader(prim)
            for name in ('reflection_roughness_constant','metallic_constant','specular_level'):
                shader.CreateInput(name,Sdf.ValueTypeNames.Float).Set(float(material[name]))
            overrides.append(path)
    data_root=Path(hssd['uri']).parents[3]
    tables=[]
    for key in ('table','table2'):
        actor=task.layout.actors.get(key)
        material=getattr(actor,'material',None)
        if material is None:
            continue
        raw=material['path']
        marker='vMaterials_2/'
        if marker not in raw:
            raise ValueError(f'Unrecognized source table MDL path: {raw}')
        mdl=(data_root/'vMaterials_2'/raw.split(marker,1)[1]).resolve()
        if not mdl.is_relative_to((data_root/'vMaterials_2').resolve()) or not mdl.is_file():
            raise FileNotFoundError(mdl)
        mat=UsdShade.Material.Define(stage,scene_root+'/Materials/'+key)
        shader=UsdShade.Shader.Define(stage,str(mat.GetPath())+'/Shader')
        shader.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
        shader.SetSourceAsset(Sdf.AssetPath(str(mdl)),'mdl')
        shader.SetSourceAssetSubIdentifier(material['name'],'mdl')
        shader.CreateOutput('out',Sdf.ValueTypeNames.Token)
        for terminal in ('surface','displacement','volume'):
            mat.CreateOutput('mdl:'+terminal,Sdf.ValueTypeNames.Token).ConnectToSource(shader.ConnectableAPI(),'out')
        UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath(scene_root+'/'+key)).Bind(mat)
        tables.append(dict(key=key,original=raw,resolved=str(mdl),name=material['name']))
    errors=stage.GetCompositionErrors()
    if errors:
        raise ValueError(f'Task visual composition errors after repair: {errors}')
    return dict(hssd=hssd,shader_overrides=overrides,tables=tables,lights=len(lights),
                robot_shader_selector=robot_selector,robot_shader_parameters=task.layout.robot.shaders,
                composition_errors=[])


def remove_native_partitions(stage, scene_root, authored_paths):
    """Clear only verified root-layer metadata from the preceding native prepare.

    Pinned OVRTX's partition helper cannot recreate an existing attribute spec.
    This startup-only cleanup permits distinct native renderers to prepare their
    detached snapshots. Validate the entire set before mutating any property.
    """
    from pxr import Sdf, Usd, UsdGeom
    root_layer=stage.GetRootLayer()
    for path in authored_paths:
        spec=root_layer.GetAttributeAtPath(path)
        prim_path=Sdf.Path(path).GetPrimPath()
        prim=stage.GetPrimAtPath(prim_path)
        allowed=(str(prim_path)==scene_root and Sdf.Path(path).name=='primvars:omni:scenePartition') or (
            str(prim_path).startswith(scene_root+'/') and prim.IsA(UsdGeom.Camera)
            and Sdf.Path(path).name=='omni:scenePartition')
        if (not allowed or spec is None or spec.typeName!=Sdf.ValueTypeNames.Token
                or spec.default!='env_0' or not spec.custom or spec.variability!=Sdf.VariabilityUniform):
            raise ValueError(f'Unexpected native partition metadata: {path}')
    with Usd.EditContext(stage,root_layer):
        for path in authored_paths:
            property_path=Sdf.Path(path)
            stage.GetPrimAtPath(property_path.GetPrimPath()).RemoveProperty(property_path.name)


def prepare_camera_stage(sim, scene_root, previous):
    """Prepare newly registered native OVRTX backend through its public context API."""
    from pxr import Usd, UsdGeom
    remove_native_partitions(sim.stage,scene_root,previous)
    paths=[scene_root+'.primvars:omni:scenePartition']+[
        str(p.GetPath())+'.omni:scenePartition'
        for p in Usd.PrimRange(sim.stage.GetPrimAtPath(scene_root)) if p.IsA(UsdGeom.Camera)]
    if any(sim.stage.GetRootLayer().GetAttributeAtPath(path) is not None for path in paths):
        raise ValueError('Pre-existing partition metadata is not owned by this preparation')
    sim.render_context.ensure_prepare_stage(sim.stage,1)
    # Ownership is established by absence immediately before this native call.
    for path in paths:
        if sim.stage.GetRootLayer().GetAttributeAtPath(path) is None:
            raise ValueError(f'Native OVRTX did not author expected partition: {path}')
    return paths


class TaskCameras:
    """Create before sim.reset; native provider owns every moving visual transform."""
    def __init__(self,sim,task,bindings,profile,output,width=1920,height=1080):
        from isaaclab.sensors import Camera,CameraCfg
        from isaaclab.sim import PinholeCameraCfg
        self.sim,self.bindings,self.width,self.height=sim,bindings,width,height
        self.output=Path(output)
        self.output.mkdir(parents=True,exist_ok=True)
        self.specs=camera_specs(task,bindings,width,height)
        visual=setup_visuals(sim.stage,task,bindings,self.output)
        import torch
        from isaaclab.cloner.clone_plan import ClonePlan
        # The explicit ModelBuilder already owns this one world. Nothing is
        # replicated: declare it global, so native static FrameViews do not ask
        # for cloned-world transforms that set_builder intentionally never creates.
        sim.set_clone_plan(ClonePlan(sources=(),destinations=(),
            clone_mask=torch.empty((0,1),dtype=torch.bool,device='cuda:0'),
            env_ids=torch.arange(1,device='cuda:0'),positions=torch.zeros((1,3),device='cuda:0'),
            global_paths=(bindings.scene_root,)))
        self.cameras={}
        partitions=[]
        preparation=[]
        shared_config=renderer_config(profile,self.output) if profile!='ovrtx' else None
        for key,spec in self.specs.items():
            # Pinned OVRTX initializes one projection per renderer and ignores
            # later update_camera intrinsics. Public per-camera output config
            # identity gives each camera its own native projection and history.
            if profile=='ovrtx':
                camera_output=self.output/key
                camera_output.mkdir()
                config=renderer_config(profile,camera_output)
            else:
                config=shared_config
            if not sim.stage.GetPrimAtPath(spec['parent']):
                raise ValueError(f'Missing native mount: {spec["parent"]}')
            self.cameras[key]=Camera(CameraCfg(prim_path=spec['path'],width=width,height=height,data_types=['rgb'],
                update_latest_camera_pose=True,
                offset=CameraCfg.OffsetCfg(pos=tuple(spec['position']),rot=tuple(spec['quaternion_xyzw']),convention='world'),
                spawn=PinholeCameraCfg(focal_length=spec['focal_length'],horizontal_aperture=spec['horizontal_aperture'],
                    vertical_aperture=spec['vertical_aperture'],clipping_range=(.01,10.)),renderer_cfg=config))
            if profile=='ovrtx':
                partitions=prepare_camera_stage(sim,bindings.scene_root,partitions)
                preparation.append(dict(camera=key,root_owned_partition_paths=partitions.copy()))
        from pxr import UsdGeom
        for spec in self.specs.values():
            camera_prim=UsdGeom.Camera(sim.stage.GetPrimAtPath(spec['path']))
            focal=camera_prim.GetFocalLengthAttr().Get()
            horizontal=camera_prim.GetHorizontalApertureAttr().Get()
            vertical=camera_prim.GetVerticalApertureAttr().Get()
            np.testing.assert_allclose([width*focal/horizontal,height*focal/vertical],
                                       spec['output_intrinsics'][:2],rtol=1e-6)
            np.testing.assert_allclose(camera_prim.GetClippingRangeAttr().Get(),[.01,10.],rtol=1e-6)
            spec['authored_projection_verified']=True
        final_partitions={path:sim.stage.GetAttributeAtPath(path).Get() for path in partitions}
        if any(value!='env_0' for value in final_partitions.values()):
            raise ValueError('Final native partition values changed between preparations')
        self.native_frames={key:0 for key in self.cameras}
        self._mapping=None
        self._mount_view=None
        self.manifest=dict(renderer=profile,cameras=self.specs,visuals=visual,
            startup_partition_preparations=preparation,final_partition_values=final_partitions,
            renderer_instances=len({id(camera._renderer) for camera in self.cameras.values()}),
            clone_plan=dict(num_envs=1,replication_rows=0,global_paths=[bindings.scene_root]),
            capabilities=dict(usd_only_hssd=profile!='newton_warp',source_materials_lights=profile!='newton_warp',
                              near_clipping=profile!='newton_warp'),
            physics_owner='Newton native manager',per_step_visual_transforms='native scene data provider')
        (self.output/'cameras.json').write_text(json.dumps(self.manifest,indent=2)+'\n')

    def reset(self):
        self.sim.render_context.reset_scene_state_cadence()
        for camera in self.cameras.values():
            camera.reset()
        self.native_frames={key:0 for key in self.cameras}

    def render(self):
        import warp as wp
        from isaaclab.scene_data import SceneDataFormat
        self.sim.render()
        result={}
        for key,camera in self.cameras.items():
            camera.update(self.sim.get_physics_dt(),force_recompute=True)
            raw=camera.data.output['rgb'].warp.numpy()
            count=int(camera.frame.warp.numpy()[0])
            if count != self.native_frames[key]+1:
                raise RuntimeError(f'Stale native camera frame: {key}: {count}')
            self.native_frames[key]=count
            result[key]=RenderFrame.from_native(key,raw,0,0.,width=self.width,height=self.height).rgb
        wp.synchronize()
        manager=self.sim.physics_manager
        provider=self.sim.get_scene_data_provider()
        if self._mapping is None:
            self._mapping=provider.create_mapping(list(manager.get_model().body_label))
        transforms=SceneDataFormat.Transform()
        if not provider.get_transforms(transforms,mapping=self._mapping,allow_passthrough=False):
            raise RuntimeError('Native task visual transform read failed')
        np.testing.assert_allclose(transforms.transforms.numpy(),manager.get_state_0().body_q.numpy(),atol=2e-6)
        fixed={b['path']:b for b in self.bindings.fixed_visuals}
        mount_paths=list(dict.fromkeys(spec['parent'] for spec in self.specs.values() if spec['parent'] in fixed))
        if self._mount_view is None and mount_paths:
            from isaaclab.sim.views import FrameView
            self._mount_view=FrameView(mount_paths,device='cuda:0',stage=self.sim.stage)
        if mount_paths:
            positions,rotations=self._mount_view.get_world_poses()
            positions,rotations=positions.warp.numpy(),rotations.warp.numpy()
        body_q=manager.get_state_0().body_q.numpy()
        for key,spec in self.specs.items():
            if spec['parent'] in fixed:
                i=mount_paths.index(spec['parent'])
                parent_pose=wp.transform(positions[i],rotations[i])
                binding=fixed[spec['parent']]
                physical=body_q[self.bindings.index.body_by_name[binding['parent']]]
                local=binding['local_pose']
                expected_parent=wp.transform_multiply(wp.transform(physical[:3],physical[3:]),wp.transform(local[:3],local[3:]))
                np.testing.assert_allclose(positions[i],np.asarray(expected_parent)[:3],atol=2e-5)
                if not np.isclose(abs(np.dot(rotations[i],np.asarray(expected_parent)[3:])),1.,atol=2e-5):
                    raise RuntimeError(f'Fixed camera mount rotation mismatch: {key}')
            elif spec['parent'] in self.bindings.index.body_by_name:
                physical=body_q[self.bindings.index.body_by_name[spec['parent']]]
                parent_pose=wp.transform(physical[:3],physical[3:])
            else:
                from pxr import Usd,UsdGeom
                matrix=UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(self.sim.stage.GetPrimAtPath(spec['parent']))
                quat=matrix.ExtractRotationQuat()
                parent_pose=wp.transform(tuple(matrix.ExtractTranslation()),(*quat.GetImaginary(),quat.GetReal()))
            expected=wp.transform_multiply(parent_pose,wp.transform(spec['position'],spec['quaternion_xyzw']))
            camera=self.cameras[key]
            np.testing.assert_allclose(camera.data.pos_w.warp.numpy()[0],np.asarray(expected)[:3],atol=2e-5)
            if not np.isclose(abs(np.dot(camera.data.quat_w_world.warp.numpy()[0],np.asarray(expected)[3:])),1.,atol=2e-5):
                raise RuntimeError(f'Native camera mount rotation mismatch: {key}')
        return result

    def close(self):
        if self._mount_view is not None:
            self._mount_view.close()
            self._mount_view=None
