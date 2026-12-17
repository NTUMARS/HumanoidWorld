"""Draw proposed B8 initialization regions in the canonical recorded scene.

Offline display only: no simulation, sampling, robot geometry or task changes.
The top view hides the robot display so the base-centre interval is legible.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt
from scipy.spatial.transform import Rotation

from humanoid_newton.cli.hb import EXIT_REAL_ROBOT, real_robot_block
from humanoid_newton.env.registry import load_task_config, task_config_path
from humanoid_newton.rendering.episode_render import ROBOT_ROOT, build_stage, to_uint8
from humanoid_newton.rendering.splat_render import frame_sequence, render_frames
from humanoid_newton.runtime.project_catalog import REPO_ROOT
from b8_wipe_effects import rounded_box


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def material(stage, name, color, opacity=1.):
    mat=UsdShade.Material.Define(stage,f'/World/RegionMaterials/{name}')
    shader=UsdShade.Shader.Define(stage,str(mat.GetPath())+'/Surface')
    shader.CreateIdAttr('UsdPreviewSurface')
    for attr, value in [('diffuseColor',color),('emissiveColor',np.asarray(color)*.45)]:
        shader.CreateInput(attr,Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*map(float,value)))
    shader.CreateInput('opacity',Sdf.ValueTypeNames.Float).Set(opacity)
    shader.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(.8)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),'surface')
    return mat


def bind(prim, mat):
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat)


def line(stage, name, points, mat, width=.004):
    curve=UsdGeom.BasisCurves.Define(stage,'/World/RandomizationRegions/'+name)
    curve.CreateTypeAttr('linear')
    curve.CreateCurveVertexCountsAttr([len(points)])
    curve.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(points,dtype=np.float32)))
    curve.CreateWidthsAttr([width])
    curve.SetWidthsInterpolation('constant')
    bind(curve.GetPrim(),mat)


def mesh(stage, name, points, faces, mat):
    prim=UsdGeom.Mesh.Define(stage,'/World/RandomizationRegions/'+name)
    prim.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(points,dtype=np.float32)))
    prim.CreateFaceVertexCountsAttr([len(f) for f in faces])
    prim.CreateFaceVertexIndicesAttr([i for f in faces for i in f])
    prim.CreateSubdivisionSchemeAttr('none')
    prim.CreateDoubleSidedAttr(True)
    bind(prim.GetPrim(),mat)


def rectangle(stage, name, bounds, z, fill, edge):
    (x0,x1),(y0,y1)=bounds
    points=np.array([[x0,y0,z],[x1,y0,z],[x1,y1,z],[x0,y1,z]])
    mesh(stage,name+'Fill',points,[[0,1,2,3]],fill)
    line(stage,name+'Border',np.vstack([points,points[0]]),edge,.005)


def heading(stage, name, center, yaw, offsets, radius, mat):
    angles=np.radians(np.linspace(yaw+offsets[0],yaw+offsets[1],41))
    arc=np.array(center)+np.c_[radius*np.cos(angles),radius*np.sin(angles),np.zeros(len(angles))]
    line(stage,name+'Arc',arc,mat,.004)
    for i,point in enumerate([arc[0],arc[-1]]):line(stage,name+f'Boundary{i}',[center,point],mat,.0025)
    a=np.radians(yaw);u=np.array([np.cos(a),np.sin(a),0.]);v=np.array([-u[1],u[0],0.])
    tip=np.array(center)+radius*u
    line(stage,name+'Nominal',[center,tip],mat,.003)
    line(stage,name+'Arrow',[tip-.025*u+.01*v,tip,tip-.025*u-.01*v],mat,.003)


def prepare(profile_path, output):
    from b8_initial_states import same_layout_except_tool_yaw

    cfg=json.loads(profile_path.read_text());task=load_task_config(cfg['task'])
    run=REPO_ROOT/cfg['source_run'];metadata_path=run/'episode/metadata.json'
    metadata=json.loads(metadata_path.read_text())
    tool_label=cfg['object']['label']
    if not same_layout_except_tool_yaw(metadata['task_layout'],task['layout'],tool_label):
        raise ValueError('Recorded and current task layouts differ')
    with (run/'episode/states.jsonl').open() as handle:state=json.loads(next(handle))
    effects_path=REPO_ROOT/cfg['display_effects'];effects=json.loads(effects_path.read_text())
    table=json.loads((run/'tracking_manifest.json').read_text())['visual_effects']
    top=np.array(table['table_center_world_m']);table_r=np.array(table['table_rotation_world'])
    table_half=np.array(table['table_half_extents_m'])
    robot=task['layout']['robot_start'];rp=np.array(robot['position_xy_m'])
    obj=next(o for o in task['layout']['add_instances'] if o['name']==tool_label)
    op=np.array(obj['position_m']);robot_bounds=rp[:,None]+np.array(cfg['robot']['position_offsets_world_xy_m'])
    object_bounds=op[:2,None]+np.array(cfg['object']['position_offsets_world_xy_m'])
    object_yaw=float(obj['rotation_deg'][2]);visual_half=np.array(effects['tool_size_m'])*effects['visual_scale']/2
    margins=[]
    corners=np.array([[x,y,0] for x in [-1,1] for y in [-1,1]])*visual_half
    for x in object_bounds[0]:
        for y in object_bounds[1]:
            for yaw in np.linspace(*cfg['object']['yaw_offset_deg'],181)+object_yaw:
                points=corners@Rotation.from_euler('z',yaw,degrees=True).as_matrix().T+[x,y,op[2]]
                local=(points-top)@table_r
                margins.append(float(np.min(table_half[:2]-np.max(abs(local[:,:2]),axis=0))))
    output.mkdir(parents=True,exist_ok=False)
    stage_path=output/'regions.usdc';size=cfg['display']['resolution']
    body_q=np.asarray(state['body_q']).copy()
    tool_index=next(i for i,name in enumerate(metadata['body_labels']) if tool_label in name.split('/'))
    old_tool=next(o for o in metadata['task_layout']['add_instances'] if o['name']==tool_label)
    turn=Rotation.from_euler('z',object_yaw-old_tool['rotation_deg'][2],degrees=True)
    body_q[tool_index,3:]=(turn*Rotation.from_quat(body_q[tool_index,3:])).as_quat()
    composition=build_stage(stage_path,metadata,body_q[None],frame_sequence(1),(),size,
                            cfg['display']['world_cameras'])
    stage=Usd.Stage.Open(str(stage_path))
    # Reuse the established enlarged rigid-tool display, preserving the registered material.
    label=metadata['body_labels'][tool_index]
    root=stage.GetPrimAtPath(label)
    shape=next(p for p in Usd.PrimRange(root) if p.IsA(UsdGeom.Gprim) and
               UsdGeom.Imageable(p).ComputeVisibility()!='invisible')
    tool_mat=UsdShade.MaterialBindingAPI(shape).ComputeBoundMaterial()[0]
    UsdGeom.Imageable(shape).MakeInvisible()
    points,faces=rounded_box(visual_half,effects['corner_radius_m'],effects['mesh_face_grid'])
    tool=UsdGeom.Mesh.Define(stage,label+'/RegionPreviewSkin')
    tool.CreatePointsAttr(Vt.Vec3fArray.FromNumpy((points+[0,0,effects['tool_size_m'][2]/2]).astype(np.float32)))
    tool.CreateFaceVertexCountsAttr([4]*len(faces));tool.CreateFaceVertexIndicesAttr(faces.ravel().tolist())
    tool.CreateSubdivisionSchemeAttr('none');bind(tool.GetPrim(),tool_mat)
    green=material(stage,'RobotEdge',[.08,.9,.32]);green_fill=material(stage,'RobotFill',[.03,.75,.25],.28)
    blue=material(stage,'ObjectEdge',[.0,.55,1.]);blue_fill=material(stage,'ObjectFill',[.0,.4,.95],.25)
    orange=material(stage,'Yaw',[1.,.44,.03]);white=material(stage,'Nominal',[1.,1.,1.])
    floor=cfg['display']['floor_marker_z_m'];tz=float(top[2])+cfg['display']['table_marker_offset_m']
    rectangle(stage,'RobotPosition',robot_bounds,floor,green_fill,green)
    rectangle(stage,'ObjectPosition',object_bounds,tz,blue_fill,blue)
    heading(stage,'RobotYaw',np.r_[rp,floor+.006],robot['yaw_deg'],cfg['robot']['yaw_offset_deg'],
            cfg['display']['robot_yaw_radius_m'],orange)
    heading(stage,'ObjectYaw',np.r_[op[:2],top[2]+.085],object_yaw,cfg['object']['yaw_offset_deg'],
            cfg['display']['object_yaw_radius_m'],orange)
    for i,yaw in enumerate(cfg['object']['yaw_offset_deg']):
        q=corners@Rotation.from_euler('z',object_yaw+yaw,degrees=True).as_matrix().T+np.r_[op[:2],tz+.002]
        line(stage,f'ObjectYawFootprint{i}',q[[0,1,3,2,0]],orange,.002)
    for name,xy,z in [('Robot',rp,floor+.008),('Object',op[:2],tz+.008)]:
        t=np.linspace(0,2*np.pi,33)
        line(stage,name+'Nominal',np.c_[xy[0]+.009*np.cos(t),xy[1]+.009*np.sin(t),np.full(len(t),z)],white,.002)
    camera=UsdGeom.Camera(stage.GetPrimAtPath('/Render/Cameras/top'))
    width=cfg['display']['top_orthographic_width_m']
    camera.CreateProjectionAttr('orthographic');camera.CreateHorizontalApertureAttr(width*10)
    camera.CreateVerticalApertureAttr(width*10*size[1]/size[0])
    stage.GetRootLayer().Save()
    top_path=output/'regions_top.usda';overhead=Usd.Stage.CreateNew(str(top_path))
    overhead.GetRootLayer().subLayerPaths=[str(stage_path.resolve())]
    UsdGeom.Imageable(overhead.OverridePrim(ROBOT_ROOT)).MakeInvisible()
    overhead.GetRootLayer().Save()
    inputs=[profile_path,task_config_path(cfg['task']),metadata_path,run/'episode/states.jsonl',
            effects_path,Path(__file__)]
    report=dict(purpose=cfg['purpose'],task=cfg['task'],nominal_robot=robot,nominal_object=obj,
                robot_position_world_xy_bounds_m=robot_bounds.tolist(),robot_yaw_world_bounds_deg=
                (np.array(cfg['robot']['yaw_offset_deg'])+robot['yaw_deg']).tolist(),
                object_position_world_xy_bounds_m=object_bounds.tolist(),object_yaw_world_bounds_deg=
                (np.array(cfg['object']['yaw_offset_deg'])+object_yaw).tolist(),
                enlarged_visual_table_edge_margin_lower_bound_m=min(margins),
                physics_steps=0,randomization_enabled=False,randomized_reach_validated=False,
                robot_hidden_in_top_view=True,source_frame=state['frame_index'],composition=composition,
                source_sha256={str(p.resolve()):digest(p) for p in inputs},
                stage_sha256={str(p.resolve()):digest(p) for p in [stage_path,top_path]})
    (output/'regions.json').write_text(json.dumps(report,indent=2)+'\n')
    (output/'profile.json').write_text(json.dumps(cfg,indent=2)+'\n')
    print(json.dumps({k:report[k] for k in ['robot_position_world_xy_bounds_m','robot_yaw_world_bounds_deg',
          'object_position_world_xy_bounds_m','object_yaw_world_bounds_deg','enlarged_visual_table_edge_margin_lower_bound_m']},indent=2))


def annotate(image, view, output):
    cfg=json.loads((output/'profile.json').read_text())
    def yaw_label(key):
        lo,hi=cfg[key]['yaw_offset_deg']
        return f'±{hi:g}°' if lo==-hi else f'{lo:g}° to {hi:g}°'
    font_path='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
    font=ImageFont.truetype(font_path,27);large=ImageFont.truetype(font_path,34)
    canvas=Image.new('RGB',(1600,1030),(244,247,250));canvas.paste(image.resize((1200,900)),(0,70))
    draw=ImageDraw.Draw(canvas)
    title='B8 initial-state randomization ranges (candidate)' if view=='global' else 'B8 randomization ranges, top view (robot hidden to show stance region)'
    draw.text((25,15),title,font=large,fill=(20,38,55))
    sections=[((20,175,80),'Robot stance centre',['Left/right ±10 cm','Fore/aft ±5 cm','Heading '+yaw_label('robot')]),
              ((0,110,220),'Blue block start',['Lateral range 20 cm','Centre to front edge','15–25 cm']),
              ((220,100,0),'Object yaw',['Kept flat','In-plane yaw '+yaw_label('object'),'Orange lines: yaw range'])]
    y=100
    for color,title,lines in sections:
        draw.rectangle((1220,y+5,1231,y+36),fill=color)
        draw.text((1240,y),title,font=font,fill=color);y+=55
        for text in lines:draw.text((1240,y),text,font=font,fill=(38,54,69));y+=43
        y+=42
    canvas.save(output/(view+'_annotated.png'))


def render(output):
    if real_robot_block('b8-randomization-region-preview'):return EXIT_REAL_ROBOT
    report=json.loads((output/'regions.json').read_text())
    for path,sha in {**report['source_sha256'],**report['stage_sha256']}.items():
        if digest(path)!=sha:raise ValueError(f'Prepared input changed: {path}')
    for name,stage in [('global','regions.usdc'),('top','regions_top.usda')]:
        for frames in render_frames(output/stage,[f'/Render/{name}'],1,output/(name+'_render.log')):
            rgb=to_uint8(frames[0]);assert rgb.shape==(1200,1600,3)
            picture=Image.fromarray(rgb);picture.save(output/(name+'.png'));annotate(picture,name,output)
        print('Rendered '+name,flush=True)
    (output/'render_checks.json').write_text(json.dumps(dict(render_profile='shared RTPT16',warmup_frames=16,
        renderer_steps_per_frame=1,physics_steps=0,outputs=['global_annotated.png','top_annotated.png']),indent=2)+'\n')
    return 0


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['prepare','render'])
    parser.add_argument('--profile',type=Path,default=Path('configs/examples/b8_randomization_regions.json'))
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.mode=='prepare':prepare(args.profile.resolve(),args.output.resolve());return 0
    return render(args.output.resolve())


if __name__=='__main__':raise SystemExit(main())
