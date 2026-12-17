"""Local browser viewer driven by the actual Newton VBD simulation."""
import argparse,json,threading,time
import numpy as np
import viser
import trimesh
from PIL import Image
from newton_clothes import ROOT,NAMES,ClothesSimulation

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--port',type=int,default=8094);parser.add_argument('--device',default='cuda:0');parser.add_argument('--ekrar',action='store_true');parser.add_argument('--unsettled',action='store_true',help='Inspect preparation pose before offline relaxation');parser.add_argument('--native-top',action='store_true',help='Review the original full-volume Gaussian folds without the inferred collar display');args=parser.parse_args()
    rack_scene=None
    if args.ekrar:
        from ekrar_scene import make_simulation
        rack_scene,sim=make_simulation(args.device,settled=not args.unsettled)
    else:sim=ClothesSimulation(device=args.device)
    if args.native_top:
        for garment in sim.garments:garment.collar_binding=None;garment.fold_binding=None
    server=viser.ViserServer(host='127.0.0.1',port=args.port,label='Newton | scanned linen clothes')
    server.scene.set_up_direction('+z')
    server.scene.set_background_image(np.full((2,2,3),255,dtype=np.uint8),format='png')
    server.scene.add_grid('/Ground',width=4,height=4,plane='xy',cell_size=.1,section_size=1)
    camera_pos=(1.4,-2.1,1.1);camera_target=(0,0,.65)
    if args.ekrar:camera_pos=(1.15,-2.9,1.5);camera_target=(0,0,.88)
    def aim(back=False):
        p=(-1.4,2.1,1.1) if back else camera_pos
        server.initial_camera.position=p;server.initial_camera.look_at=camera_target;server.initial_camera.up=(0,0,1);server.initial_camera.fov=.60
        for client in server.get_clients().values():client.camera.position=p;client.camera.look_at=camera_target;client.camera.up=(0,0,1);client.camera.fov=.60
    aim()
    handles=[];meshes=[];arches=[];support_visuals=[];collar_surfaces=[]
    initial_q=sim.a.particle_q.numpy()
    for index,(name,g) in enumerate(zip(NAMES,sim.garments)):
        v=g.binding_v if args.native_top else initial_q[g.start:g.end]
        p,cov=g.deform(v)
        shift=np.array([-.25 if index==0 else .25,0,0]) if args.native_top else np.zeros(3)
        p=p+shift
        h=server.scene.add_gaussian_splats('/'+name,centers=p,covariances=cov,rgbs=g.rgb,opacities=g.alpha);handles.append(h)
        meshes.append(server.scene.add_mesh_simple('/'+name+'_physics',vertices=v+shift,faces=g.f,color=(70,190,245),wireframe=True,visible=False))
        surfaces=[]
        if args.ekrar and g.collar_binding is not None:
            from collar_binding import collar_backing
            layers,color=collar_backing(g)
            for k,(faces,opacity) in enumerate(layers):
                surfaces.append(server.scene.add_mesh_simple('/'+name+'_InferredCollarSurface'+str(k),vertices=v,faces=faces,color=tuple(np.uint8(color*255)),side='double',opacity=opacity))
        collar_surfaces.append(surfaces)
        arch=None
        if len(g.arch_faces):
            arch=server.scene.add_mesh_simple('/'+name+'_FabricArch',vertices=v,faces=g.arch_faces,color=tuple(np.uint8(g.arch_color*255)),side='double')
        arches.append(arch)
        if not args.ekrar:
                # Match the actual capsule collider used for the suspension test.
                branch=trimesh.creation.capsule(height=.24,radius=sim.cfg['branch_radius_m'],count=[12,16])
                transform=trimesh.transformations.rotation_matrix(np.pi/2,[1,0,0])
                transform[:3,3]=g.branch_center+[0,.045,0];branch.apply_transform(transform)
                support_visuals.append(server.scene.add_mesh_simple('/ReferenceRack/'+name+'_Branch',vertices=branch.vertices,faces=branch.faces,color=(115,81,49)))
                a=g.branch_center+np.array([0,.165,0]);b=np.array([0,.32,g.branch_center[2]-.10])
                arm=trimesh.creation.cylinder(radius=.014,segment=[a,b],sections=20)
                support_visuals.append(server.scene.add_mesh_simple('/ReferenceRack/'+name+'_Arm',vertices=arm.vertices,faces=arm.faces,color=(115,81,49)))
    if not args.ekrar:
        trunk=trimesh.creation.cylinder(radius=.02,segment=[[0,.32,.025],[0,.32,1.30]],sections=24)
        support_visuals.append(server.scene.add_mesh_simple('/ReferenceRack/Trunk',vertices=trunk.vertices,faces=trunk.faces,color=(115,81,49)))
        for k in range(3):
            angle=k*2*np.pi/3
            foot=trimesh.creation.cylinder(radius=.012,segment=[[0,.32,.07],[.25*np.cos(angle),.32+.25*np.sin(angle),.015]],sections=16)
            support_visuals.append(server.scene.add_mesh_simple('/ReferenceRack/Foot'+str(k),vertices=foot.vertices,faces=foot.faces,color=(115,81,49)))
    else:
        tex=rack_scene.stage.GetRootLayer().realPath
        tex=Path(tex).parent/'textures'
        material=trimesh.visual.material.PBRMaterial(
            baseColorTexture=Image.open(tex/'EKRAR_official_basecolor.png'),
            metallicRoughnessTexture=Image.open(tex/'EKRAR_official_metallicroughness.png'),
            normalTexture=Image.open(tex/'EKRAR_official_normal.png'),
            occlusionTexture=Image.open(tex/'EKRAR_official_occlusion.png'),
            metallicFactor=0.,roughnessFactor=.34)
        visual=trimesh.visual.TextureVisuals(uv=rack_scene.uv,material=material)
        rack_mesh=trimesh.Trimesh(rack_scene.vertices,rack_scene.faces,visual=visual,process=False)
        rack_handle=server.scene.add_mesh_trimesh('/EKRAR',rack_mesh)
        if args.native_top:rack_handle.visible=False
        body=sim.a.body_q.numpy()[0];rack_handle.position=body[:3];rack_handle.wxyz=body[[6,3,4,5]]
        support_visuals.append(rack_handle)
    with server.gui.add_folder('Newton linen sim'):
        if args.native_top:
            server.gui.add_markdown('**Original scan top, for comparison**\n\nOriginal scan position and folds with stray-point display cleanup. No collar, patch or transparent backing added.\n\nRead-only check; it does not mean a hole that fits over a hook was found. Original records are kept separately.')
        elif args.ekrar:
            hidden=sum(int((g.alpha[:,0]==0).sum()) for g in sim.garments)
            server.gui.add_markdown('**Original scan, straight hang · v7**\n\nKeeps the scanned top outline and folds without forcing the top to bend back. The garment moves under gravity and hangs by contact only, with no pinned points.\n\nAll **40,098** original Gaussian records kept; display copy removes **'+str(hidden)+'** stray noise points and keeps the black front repair.\n\n'+('Inspecting the initial pose.' if args.unsettled else 'Opens in the gravity-settled pose.')+'\n\nThe visual follows the validated approximate contact mesh; their shapes do not match exactly. The real neckline and seams are not reconstructed. Each garment **250 g (estimate)**.')
        else:
            server.gui.add_markdown('**Scanned linen · reference rod preview**\n\n40,098 scanned Gaussians; whitish cast on the black front locally corrected.\n\nFor neckline hanging on the real EKRAR run run_ekrar.py.\n\nReference rod diameter **20 mm**; each garment **250 g (estimate)**.')
        play=server.gui.add_checkbox('Run',initial_value=False,disabled=args.native_top)
        release=server.gui.add_button('Remove the stand and let the clothes fall' if args.ekrar else 'Remove the rod and let the clothes fall',disabled=args.native_top)
        kick=server.gui.add_button('Nudge clothes',disabled=args.native_top)
        reset=server.gui.add_button('Restore natural hang' if args.ekrar else 'Restore scan pose',disabled=args.native_top)
        wire=server.gui.add_checkbox('Show contact mesh (approx.)',initial_value=False)
        backing=server.gui.add_checkbox('Continuous neckline fabric (inferred)',initial_value=False,visible=False)
        front=server.gui.add_button('Front');back=server.gui.add_button('Back')
        black_top=server.gui.add_button('Black: original scan top' if args.native_top else 'Black: fold-on-hook close-up');green_top=server.gui.add_button('Green: original scan top' if args.native_top else 'Green: fold-on-hook close-up')
        floor_view=server.gui.add_button('Floor close-up')
        original_colors=server.gui.add_checkbox('Compare original scan colours',initial_value=False)
        original_strays=server.gui.add_checkbox('Compare stray points before cleanup',initial_value=False)
        shot=server.gui.add_button('Save screenshot')
        status=server.gui.add_markdown('Ready: natural hang')
    pending={'reset':False,'release':False,'kick':False}
    @release.on_click
    def on_release(_):pending['release']=True;play.value=True
    @kick.on_click
    def on_kick(_):pending['kick']=True;play.value=True
    @reset.on_click
    def on_reset(_):pending['reset']=True
    @wire.on_update
    def on_wire(_):
        for m in meshes:m.visible=wire.value
    @backing.on_update
    def on_backing(_):
        for surfaces in collar_surfaces:
            for surface in surfaces:surface.visible=backing.value
    @front.on_click
    def on_front(_):aim(False)
    @back.on_click
    def on_back(_):aim(True)
    def close_top(index):
        center=sim.garments[index].branch_center
        view_offset=np.array([.20,-.48,.12])
        view_fov=.58;look_offset=np.array([0,0,-.025])
        if args.ekrar:
            from scipy.spatial.transform import Rotation
            pose=sim.a.body_q.numpy()[0];rot=Rotation.from_quat(pose[3:]);center=rot.apply(center)+pose[:3]
            if sim.cfg.get('neckline_local_surface_binding'):
                g=sim.garments[index];center=sim.a.particle_q.numpy()[g.start:g.end][g.neckline].mean(0)
                # Directions checked against the original rack triangles; each
                # faces the relaxed rim without hiding it behind a stand leg.
                offsets=[np.array([.05448,.09436,-.01508]),np.array([-.10625,-.02847,0.])]
                view_offset=rot.apply(offsets[index])
                view_fov=.65;look_offset=np.zeros(3)
            elif sim.cfg.get('native_fold_binding'):
                g=sim.garments[index]
                center=sim.a.particle_q.numpy()[g.start:g.end][-72:].mean(0)
                view_offset=g.rotation@np.array([.10,-.30,.13]);view_fov=.65
                look_offset=np.array([0,0,-.035])
        if args.native_top:
            g=sim.garments[index];p=g.positions0+np.array([-.25 if index==0 else .25,0,0])
            top=p[p[:,2]>p[:,2].max()-.10]
            center=np.median(top,axis=0);center[2]=p[:,2].max()-.035
            view_offset=g.rotation@np.array([.07,-.24,.14]);view_fov=.65;look_offset=np.zeros(3)
        for client in server.get_clients().values():
            client.camera.position=center+view_offset;client.camera.look_at=center+look_offset;client.camera.fov=view_fov
    @black_top.on_click
    def on_black_top(_):close_top(0)
    @green_top.on_click
    def on_green_top(_):close_top(1)
    def aim_floor():
        q=sim.a.particle_q.numpy();center=(q.min(0)+q.max(0))/2
        radius=max(float(np.linalg.norm(np.ptp(q,axis=0)))/2,.50)
        direction=np.array([.55,-1.,.9]);direction/=np.linalg.norm(direction)
        position=center+direction*(radius/np.sin(.70/2)*1.35)
        for client in server.get_clients().values():
            client.camera.position=position;client.camera.look_at=center;client.camera.fov=.70
    @floor_view.on_click
    def on_floor_view(_):aim_floor()
    @original_colors.on_update
    def on_original_colors(_):
        for g,h in zip(sim.garments,handles):h.rgbs=g.source_rgb if original_colors.value else g.rgb
    @original_strays.on_update
    def on_original_strays(_):
        for g,h in zip(sim.garments,handles):h.opacities=g.source_alpha if original_strays.value else g.alpha
    def capture(filename):
        try:
            for client in server.get_clients().values():
                pix=client.get_render(height=1100,width=1500,transport_format='png')
                Image.fromarray(pix).save(ROOT/'qa'/filename);print('CAPTURED',filename,flush=True);break
        except Exception as e:print('CAPTURE_ERROR',repr(e),flush=True)
    @shot.on_click
    def on_shot(_):threading.Thread(target=capture,args=('newton_live.png',),daemon=True).start()
    print(f'NEWTON_CLOTHES_READY http://localhost:{server.get_port()}',flush=True)
    print('FOLD_PROFILE',json.dumps(dict(appearance_revision='straight_scan_v7',relative_scan_binding=all(getattr(g.fold_binding,'relative_display',None) is not None for g in sim.garments),mode=sim.cfg['mode'],top_bending_multiplier=sim.cfg.get('top_bending_multiplier',1),solver_iterations=sim.cfg['solver_iterations'],friction_velocity_regularization_m_s=sim.cfg.get('friction_velocity_regularization_m_s',.01),hidden_display_points=sum(int((g.alpha[:,0]==0).sum()) for g in sim.garments),source_records=sum(len(g.raw) for g in sim.garments),startup_pose_loaded=getattr(sim,'startup_pose_loaded',False))),flush=True)
    command=ROOT/('ekrar_viewer_command.json' if args.ekrar else 'viewer_command.json');last_status=0
    while True:
        tick=time.monotonic();changed=False
        if command.exists():
            try:
                c=json.loads(command.read_text(encoding='utf-8-sig'));command.unlink()
            except (json.JSONDecodeError,OSError):
                # A writer can be between file creation and its final flush; retry next frame.
                c={}
            if c.get('qa_state'):
                saved=ROOT/'qa'/Path(c['qa_state']).name
                data=np.load(saved);q=data['positions']
                if q.shape==sim.initial.shape:
                    sim.a.particle_q.assign(q);sim.b.particle_q.assign(q)
                    if 'velocities' in data:sim.a.particle_qd.assign(data['velocities']);sim.b.particle_qd.assign(data['velocities'])
                    else:sim.a.particle_qd.zero_();sim.b.particle_qd.zero_()
                    if args.ekrar and 'body_q' in data:
                        sim.a.body_q.assign(data['body_q']);sim.b.body_q.assign(data['body_q'])
                        sim.a.body_qd.assign(data['body_qd']);sim.b.body_qd.assign(data['body_qd'])
                    sim.time=float(c.get('time_s',0))
                    sim.set_pinned(bool(c.get('supported',False)));play.value=False;changed=True
                    for s in support_visuals:s.visible=sim.pinned
            for k in pending:
                if c.get(k):pending[k]=True
            if 'play' in c:play.value=bool(c['play'])
            if 'back' in c:aim(bool(c['back']))
            if c.get('floor_view'):aim_floor()
            if 'top_view' in c:close_top(int(c['top_view']))
            if c.get('capture'):threading.Thread(target=capture,args=(Path(c['capture']).name,),daemon=True).start()
        if pending['reset']:
            sim.reset();play.value=False;pending['reset']=False;changed=True
            for s in support_visuals:s.visible=True
        if pending['release']:
            sim.set_pinned(False);pending['release']=False
            for s in support_visuals:s.visible=False
        if pending['kick']:sim.kick();pending['kick']=False
        if play.value:sim.step(2);changed=True
        if changed:
            q=sim.a.particle_q.numpy()
            if not np.isfinite(q).all():play.value=False;status.content='Simulation diverged; paused. Please reset.';continue
            with server.atomic():
                if args.ekrar:
                    body=sim.a.body_q.numpy()[0];rack_handle.position=body[:3];rack_handle.wxyz=body[[6,3,4,5]]
                for g,h,m,arch,surfaces in zip(sim.garments,handles,meshes,arches,collar_surfaces):
                    v=q[g.start:g.end];p,cov=g.deform(v)
                    h.centers=p;h.covariances=cov;m.vertices=v
                    if arch is not None:arch.vertices=v
                    for surface in surfaces:surface.vertices=v
        if time.monotonic()-last_status>1:
            status.content='Original scan, read-only comparison · no collar added' if args.native_top else f'Sim time **{sim.time:.2f} s** · '+(('folds carried by contact with the EKRAR hooks' if args.ekrar else 'folds carried by contact with the rod') if sim.pinned else 'free fall / ground contact')
            last_status=time.monotonic()
        time.sleep(max(.002,1/30-(time.monotonic()-tick)))

if __name__=='__main__':
    from pathlib import Path
    main()
