"""Replay B8 SONIC states with a contact-deformed display skin and virtual stains.

Uses the shared scene/robot composer and prescribed splat rendering profile.
All cleaning and deformation inputs are measured native-contact records.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt

from humanoid_newton.cli.hb import EXIT_REAL_ROBOT, real_robot_block
from humanoid_newton.collect.recorder import write_json
from humanoid_newton.rendering.episode_render import (
    VideoWriter, build_stage, check_frame_clock, check_video, read_episode, to_uint8)
from humanoid_newton.rendering.splat_render import frame_sequence, render_frames
from humanoid_newton.rendering.robot_cameras import VIEW_MOUNTS, cameras_record, NOMINAL_PROFILE
from humanoid_newton.runtime.project_catalog import REPO_ROOT
from b8_wipe_effects import MeasuredWipe


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def vertex_normals(points, faces, groups):
    q = points[faces]
    normals = np.cross(q[:,1]-q[:,0],q[:,3]-q[:,0])
    accumulated = np.zeros((groups.max()+1,3))
    np.add.at(accumulated,groups[faces].ravel(),np.repeat(normals,4,axis=0))
    accumulated /= np.maximum(np.linalg.norm(accumulated,axis=1,keepdims=True),1e-12)
    return accumulated[groups].astype(np.float32)


def add_stain_display(stage, cfg, surface, top, table_rotation, y, x, stride, masks, sequence,
                      path="/World/B8VirtualStains"):
    """Author the shared contact-mask display from resolved surface-local opacity."""
    stain = UsdGeom.Mesh.Define(stage,path)
    width,height = cfg['mask_size_px']
    cell = np.array(cfg['table_size_m'])/[width,height]*stride
    xy = np.c_[surface.x[y,x],surface.y[y,x]]+cfg['patch_center_in_table_m']
    corners = np.array([[-.5,-.5],[.5,-.5],[.5,.5],[-.5,.5]])*cell
    local = np.zeros((len(xy),4,3))
    local[:,:,:2] = xy[:,None,:]+corners
    local[:,:,2] = cfg['table_skin_clearance_m']
    world = local@table_rotation.T+top
    stain.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(world.reshape(-1,3).astype(np.float32)))
    stain.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(xy),4,dtype=np.int32)))
    stain.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.arange(len(xy)*4,dtype=np.int32)))
    stain.CreateSubdivisionSchemeAttr('none')
    stain.CreateDoubleSidedAttr(True)
    opacity = stain.CreateDisplayOpacityPrimvar('uniform')
    for code,index in enumerate(sequence):opacity.Set(Vt.FloatArray.FromNumpy(masks[index]),code)
    look = UsdShade.Material.Define(stage,'/World/B8StainMaterial')
    shader = UsdShade.Shader.Define(stage,'/World/B8StainMaterial/Surface')
    shader.CreateIdAttr('UsdPreviewSurface')
    rgb = np.asarray(cfg['stain_color_rgb'])/255
    rgb = np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4)
    shader.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
    shader.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(.24)
    shader.CreateInput('opacityThreshold',Sdf.ValueTypeNames.Float).Set(.01)
    reader = UsdShade.Shader.Define(stage,'/World/B8StainMaterial/Opacity')
    reader.CreateIdAttr('UsdPrimvarReader_float')
    reader.CreateInput('varname',Sdf.ValueTypeNames.String).Set('displayOpacity')
    shader.CreateInput('opacity',Sdf.ValueTypeNames.Float).ConnectToSource(reader.CreateOutput('result',Sdf.ValueTypeNames.Float))
    look.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),'surface')
    UsdShade.MaterialBindingAPI.Apply(stain.GetPrim()).Bind(look)


def prepare(run, output, views_path, effects_path=None, start_time=None, end_time=None, camera=None):
    config_path = run/'visual_effects_config.json' if effects_path is None else effects_path.resolve()
    cfg = json.loads(config_path.read_text())
    manifest = json.loads((run/'tracking_manifest.json').read_text())
    frame = manifest['visual_effects']
    metadata, rows, body_q = read_episode(run/'episode')
    check_frame_clock(rows,30,metadata.get('physics_dt_s',.005))
    trace = [json.loads(line) for line in (run/'tracking.jsonl').read_text().splitlines() if line]
    if not trace or any('tool_native_contacts' not in row for row in trace):
        raise ValueError('Replay requires the new measured native tool-contact recording')
    output.mkdir(parents=True,exist_ok=False)
    for script in ['b8_wipe_replay.py','b8_wipe_effects.py','virtual_table_wipe.py']:
        shutil.copyfile(Path(__file__).with_name(script),output/script)
    write_json(output/'visual_effects_config.json',cfg)
    views = json.loads(views_path.read_text())
    robot_views = views.get('robot_views', [])
    if len(set(robot_views)) != len(robot_views) or set(robot_views)-set(VIEW_MOUNTS):
        raise ValueError('Robot views must be distinct registered ego_view/chest cameras')
    if set(robot_views) & set(views['world_cameras']):
        raise ValueError('Robot and world camera names must be distinct')
    if camera is not None:
        if camera in robot_views:
            robot_views = [camera]
            views['world_cameras'] = {}
        else:
            views['world_cameras']={camera:views['world_cameras'][camera]}
            robot_views = []
    views['robot_views'] = robot_views
    write_json(output/'views.json',views)
    model = MeasuredWipe(cfg,frame['table_center_world_m'],frame['table_rotation_world'])
    stride = cfg['mask_display_stride']
    y,x = np.mgrid[stride//2:model.stain.initial.shape[0]:stride,
                   stride//2:model.stain.initial.shape[1]:stride]
    active = model.stain.initial[y,x]>0
    y,x = y[active],x[active]
    masks, skins, normals, metrics = [], [], [], []
    _, groups = np.unique(np.round(model.rest,9),axis=0,return_inverse=True)
    skin = model.rest+[0,0,model.half[2]]
    skin[:,2] = np.maximum(skin[:,2],model.skin_floor_m)
    last_metrics = dict(remaining_opacity_fraction=1.0,cleaning=False,table_load_magnitude_n=0.,
                        hand_contact_count=0,loaded_opposing_grip=False)
    cursor, previous_time = 0, trace[0]['sim_time_s']-.02
    for row in rows:
        while cursor<len(trace) and trace[cursor]['sim_time_s']<=row['sim_time']+1e-9:
            measured = trace[cursor]
            dt = measured['sim_time_s']-previous_time
            if dt<=0 or dt>.020001:
                raise ValueError(f'Nonconsecutive measured contact clock: dt={dt}')
            skin,last_metrics = model.update(measured,dt)
            previous_time = measured['sim_time_s']
            cursor += 1
        masks.append(model.stain.opacity[y,x].astype(np.float32))
        skins.append(skin.astype(np.float32))
        normals.append(vertex_normals(skin,model.faces,groups))
        metrics.append(dict(frame_index=row['frame_index'],sim_time_s=row['sim_time'],stage=row['stage'],**last_metrics))
    # Process any final control period after the last 30 Hz frame for the endpoint summary.
    while cursor<len(trace):
        measured = trace[cursor]
        model.update(measured,measured['sim_time_s']-previous_time)
        previous_time = measured['sim_time_s']
        cursor += 1
    summary = model.summary()
    assert summary['maximum_opacity_increase']==0
    assert summary['maximum_unloaded_or_ineligible_change']==0
    assert summary['maximum_change_outside_loaded_sweep']==0
    masks,skins,normals = np.asarray(masks),np.asarray(skins),np.asarray(normals)
    assert np.isfinite(skins).all() and np.all(masks[1:]<=masks[:-1])
    selected=[i for i,row in enumerate(rows) if (start_time is None or row['sim_time']>=start_time)
              and (end_time is None or row['sim_time']<=end_time)]
    if not selected:
        raise ValueError('Requested preview time interval contains no source frames')
    source_frames=len(rows)
    source_interval=[selected[0],selected[-1]+1]
    rows=[rows[i] for i in selected]
    body_q=body_q[selected]
    masks,skins,normals=masks[selected],skins[selected],normals[selected]
    metrics=[metrics[i] for i in selected]
    np.savez_compressed(output/'effects.npz',opacity=masks,skin_points_body_m=skins,
                        skin_normals_body=normals,faces=model.faces,mask_y=y,mask_x=x)
    write_json(output/'effect_metrics.json',dict(summary=summary,frames=metrics))
    sequence = frame_sequence(len(rows))
    stage_path = output/'render.usdc'
    receipt = build_stage(stage_path,metadata,body_q,sequence,robot_views,views['resolution'],views['world_cameras'])
    write_json(output/'cameras.json',cameras_record(robot_views,views['resolution'],
        parent_label=receipt['torso_label'],world_cameras=views['world_cameras'],
        render=dict(profile='shared RTPT16',warmup_frames=16,renderer_steps_per_frame=1)))
    stage = Usd.Stage.Open(str(stage_path))
    label = next(label for label in metadata['body_labels'] if cfg['tool'] in label.split('/'))
    root = stage.GetPrimAtPath(label)
    original_shapes = [prim for prim in Usd.PrimRange(root) if prim.IsA(UsdGeom.Gprim)
                       and UsdGeom.Imageable(prim).ComputeVisibility()!='invisible']
    if len(original_shapes)!=1:
        raise ValueError('Visual skin requires the registered single-box tool display')
    material = UsdShade.MaterialBindingAPI(original_shapes[0]).ComputeBoundMaterial()[0]
    if not material:
        raise ValueError('Registered blue tool material is missing')
    UsdGeom.Imageable(original_shapes[0]).CreateVisibilityAttr().Set('invisible')
    mesh = UsdGeom.Mesh.Define(stage,label+'/VisualSkin')
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(model.faces),4,dtype=np.int32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(model.faces.ravel()))
    mesh.CreateSubdivisionSchemeAttr('none')
    mesh.SetNormalsInterpolation('vertex')
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    for code,index in enumerate(sequence):
        mesh.CreatePointsAttr().Set(Vt.Vec3fArray.FromNumpy(skins[index]),code)
        mesh.CreateNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(normals[index]),code)
    add_stain_display(stage,cfg,model.stain,model.top,model.table_rotation,y,x,stride,masks,sequence)
    stage.GetRootLayer().Save()
    inputs = [run/'tracking.jsonl',run/'tracking_manifest.json',run/'visual_effects_config.json',
              run/'episode/states.jsonl',run/'episode/metadata.json',Path(__file__),
              Path(__file__).with_name('b8_wipe_effects.py'),Path(__file__).with_name('virtual_table_wipe.py'),
              views_path.resolve()]
    if robot_views:
        inputs += [REPO_ROOT/'assets/robots/g1/asset.json',NOMINAL_PROFILE,
                   REPO_ROOT/'src/humanoid_newton/rendering/robot_cameras.py',
                   REPO_ROOT/'src/humanoid_newton/rendering/camera_mounts.py',output/'cameras.json']
    if config_path not in inputs:inputs.append(config_path)
    camera_names = list(views['world_cameras'])+robot_views
    write_json(output/'render_receipt.json',dict(source_run=str(run),frames=len(rows),fps=30,
        source_frames=source_frames,source_frame_interval=source_interval,
        source_time_interval_s=[rows[0]['sim_time'],rows[-1]['sim_time']],effects_config_override=effects_path is not None,
        shared_stage=receipt,source_sha256={str(p):digest(p) for p in inputs},effect_summary=summary,
        camera_names=camera_names,render_products=[f'/Render/{name}' for name in camera_names],
        robot_views=robot_views,visual_only_deformation=True))
    print(json.dumps(summary,indent=2),flush=True)


def render(output):
    if real_robot_block('b8-virtual-wipe-render'):return EXIT_REAL_ROBOT
    receipt = json.loads((output/'render_receipt.json').read_text())
    cfg = json.loads((output/'views.json').read_text())
    metrics = json.loads((output/'effect_metrics.json').read_text())['frames']
    for path,sha in receipt['source_sha256'].items():
        if digest(path)!=sha:raise ValueError(f'Recorded render input changed: {path}')
    names = receipt['camera_names']
    if len(names) not in (1,3):raise ValueError('Select one camera or the existing three-view layout')
    size = tuple(cfg['resolution'])
    writers = [VideoWriter(output/f'{name}.mp4',size,30) for name in names]
    composite_size = (1440,720)
    composite = VideoWriter(output/'sonic_virtual_wipe.mp4',composite_size,30) if len(names)==3 else None
    font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',17)
    tiles = []
    count = receipt['frames']
    chosen = {0,count//4,count//2,3*count//4,count-1}
    try:
        for index,images in enumerate(render_frames(output/'render.usdc',
                receipt.get('render_products',receipt['shared_stage']['products']),count,output/'ovrtx.log')):
            views = [Image.fromarray(to_uint8(im)) for im in images]
            for writer,im in zip(writers,views):writer.write(np.asarray(im))
            canvas = views[0].copy()
            if composite is not None:
                canvas = Image.new('RGB',composite_size,(240,244,247))
                canvas.paste(views[0].resize((960,720)),(0,0))
                canvas.paste(views[1].resize((480,360)),(960,0))
                canvas.paste(views[2].resize((480,360)),(960,360))
            draw = ImageDraw.Draw(canvas)
            if composite is not None:
                for label,y in zip(names[1:],(0,360)):
                    draw.rectangle((960,y,1440,y+28),fill=(237,243,247))
                    draw.text((972,y+4),label,font=font,fill=(26,43,57))
            draw.rectangle((0,0,960,32),fill=(237,243,247))
            row = metrics[index]
            draw.text((12,7),f'SONIC | {row["sim_time_s"]:.2f}s | {row["stage"]} | stain removed {100*(1-row["remaining_opacity_fraction"]):.1f}%',font=font,fill=(26,43,57))
            draw.rectangle((0,690,960,720),fill=(237,243,247))
            draw.text((12,696),'Rigid physics + contact-driven visual deformation and stain removal',font=font,fill=(26,43,57))
            if composite is not None:composite.write(np.asarray(canvas))
            if index in chosen:
                canvas.save(output/f'frame_{index:04d}.png')
                tiles.append(canvas.resize((1008,round(1008*canvas.height/canvas.width))))
            if index%60==0:print(f'Rendered {index+1}/{count}',flush=True)
    finally:
        for writer in writers+([composite] if composite is not None else []):writer.close()
    checks = {}
    for name,video_size in [(n,size) for n in names]+([('sonic_virtual_wipe',composite_size)] if composite is not None else []):
        path = output/f'{name}.mp4'
        check = check_video(path,count,video_size,30)
        with av.open(str(path)) as container:check['decoded_frames']=sum(1 for _ in container.decode(video=0))
        raw = path.read_bytes()
        check['faststart']=raw.index(b'moov')<raw.index(b'mdat')
        assert check['decoded_frames']==count and check['faststart']
        checks[name]=check
    write_json(output/'video_checks.json',checks)
    tile_height=tiles[0].height
    sheet=Image.new('RGB',(1008,tile_height*len(tiles)))
    for i,tile in enumerate(tiles):sheet.paste(tile,(0,i*tile_height))
    sheet.save(output/'contact_sheet.png')
    print(json.dumps(checks,indent=2),flush=True)
    return 0


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['prepare','render'])
    parser.add_argument('--run',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--views-config',type=Path,default=Path('configs/rendering/b8_virtual_wipe.json'))
    parser.add_argument('--effects-config',type=Path)
    parser.add_argument('--start-time-s',type=float)
    parser.add_argument('--end-time-s',type=float)
    parser.add_argument('--camera',help='Render one named camera from the existing views configuration')
    args=parser.parse_args()
    if args.mode=='prepare':
        if args.run is None:parser.error('--run is required for preparation')
        prepare(args.run.resolve(),args.output.resolve(),args.views_config,args.effects_config,
                args.start_time_s,args.end_time_s,args.camera)
        return 0
    return render(args.output.resolve())


if __name__=='__main__':raise SystemExit(main())
