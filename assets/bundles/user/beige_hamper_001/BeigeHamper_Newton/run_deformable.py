"""Interactive Newton filling test, loading all scan and simulation data from the USD."""
from pathlib import Path
import argparse,json,threading,time
import numpy as np
import viser
from PIL import Image
from newton_deformable import DeformableHamper,ROOT
from gaussian_skin import GaussianSkin
from cloth_lining import ClothLining
from cloth_backing import backing_vertices,backing_color

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--port',type=int,default=8093);parser.add_argument('--device',default='cuda:0');args=parser.parse_args()
    asset=ROOT/'BeigeHamper_Deformable.usd'
    skin=GaussianSkin(asset);sim=DeformableHamper(filled=True,device=args.device,asset_path=asset);sim.enable_filling(False)
    server=viser.ViserServer(host='127.0.0.1',port=args.port,label='Beige hamper · rigid frame / elastic rim / stiff fabric bag')
    server.scene.set_up_direction('+z')
    ground=server.scene.add_grid('/Ground',width=3,height=3,plane='xy',cell_size=.1,section_size=1)
    def aim(pos,target=(0,0,.3)):
        server.initial_camera.position=tuple(pos);server.initial_camera.look_at=tuple(target);server.initial_camera.up=(0,0,1);server.initial_camera.fov=.75
        for client in server.get_clients().values():
            client.camera.position=tuple(pos);client.camera.look_at=tuple(target);client.camera.up=(0,0,1);client.camera.fov=.75
    aim((.95,-1.2,.85))
    h=server.scene.add_gaussian_splats('/HamperScan',centers=skin.p.astype(np.float32),covariances=skin.cov.astype(np.float32),rgbs=skin.rgb,opacities=skin.alpha)
    lining=ClothLining(skin);lp,lc=lining.deform(skin.v)
    inner=server.scene.add_gaussian_splats('/OpaqueFabricInterior',centers=lp,covariances=lc,rgbs=lining.rgb,opacities=lining.alpha)
    backing=server.scene.add_mesh_simple('/OpaqueFabricBacking',vertices=backing_vertices(skin.v,skin.f),faces=skin.f,
        color=backing_color(skin),side='double',opacity=None,cast_shadow=False,receive_shadow=False)
    mesh=server.scene.add_mesh_simple('/BagPhysics',vertices=skin.v,faces=skin.f,color=(30,180,220),wireframe=True,visible=False)
    all_faces=sim.model.tri_indices.numpy();load_meshes=[]
    for k,(a,b) in enumerate(sim.load_ranges):
        faces=all_faces[np.all((all_faces>=a)&(all_faces<b),axis=1)]-a
        load_meshes.append(server.scene.add_mesh_simple(f'/FoldedClothesProxy_{k}',vertices=sim.initial_q[a:b],faces=faces,
            color=[(126,159,173),(170,150,121),(139,159,130),(164,137,155)][k%4],flat_shading=False,visible=False))
    with server.gui.add_folder('Hamper structure and filling'):
        server.gui.add_markdown('**Four tube legs: rigid**\n\n**Top rim: stiff elastic** · **Bag: extra stiffness and damping**\n\nAll 40,200 original points are kept; the bottom and leg completions are stored separately. The frame is fixed to the ground for the filling test; material parameters are not yet calibrated.')
        play=server.gui.add_checkbox('Run',initial_value=False)
        fill=server.gui.add_button('Drop in 4 folded clothing proxies')
        clear=server.gui.add_button('Empty and restore scan pose')
        press=server.gui.add_button('Press the top rim')
        tap=server.gui.add_button('Tap the bag')
        wire=server.gui.add_checkbox('Show continuous physics mesh',initial_value=False)
        show_load=server.gui.add_checkbox('Show clothing proxies',initial_value=True)
        opaque=server.gui.add_checkbox('Opaque fabric',initial_value=True)
        grid=server.gui.add_checkbox('Ground grid',initial_value=True)
        orbit=server.gui.add_button('Orbit');low_orbit=server.gui.add_button('Orbit along bottom edge')
        front=server.gui.add_button('Front');back=server.gui.add_button('Back');bottom=server.gui.add_button('Bottom')
        photo=server.gui.add_button('Save screenshot')
        status=server.gui.add_markdown('Ready: empty bag in original scan pose.')
    pending={'fill':False,'clear':False,'press':False,'tap':False};orbit_state={'start':None,'low':False};filled=False
    @play.on_update
    def play_cb(_):pass
    @fill.on_click
    def fill_cb(_):pending['fill']=True
    @clear.on_click
    def clear_cb(_):pending['clear']=True
    @press.on_click
    def press_cb(_):pending['press']=True
    @tap.on_click
    def tap_cb(_):pending['tap']=True
    @wire.on_update
    def wire_cb(_):mesh.visible=wire.value
    @grid.on_update
    def grid_cb(_):ground.visible=grid.value
    @opaque.on_update
    def opaque_cb(_):inner.visible=opaque.value;backing.visible=opaque.value
    @orbit.on_click
    def orbit_cb(_):orbit_state.update(start=time.monotonic(),low=False);grid.value=False
    @low_orbit.on_click
    def low_orbit_cb(_):orbit_state.update(start=time.monotonic(),low=True);grid.value=False
    @front.on_click
    def front_cb(_):orbit_state['start']=None;grid.value=True;aim((.95,-1.2,.85))
    @back.on_click
    def back_cb(_):orbit_state['start']=None;grid.value=True;aim((-.95,1.2,.85))
    @bottom.on_click
    def bottom_cb(_):orbit_state['start']=None;grid.value=False;aim((.30,-.45,-.72),(0,0,.16))
    def capture(name):
        try:
            for client in server.get_clients().values():
                pixels=client.get_render(height=1200,width=1200,transport_format='png');Image.fromarray(pixels).save(ROOT/'qa'/Path(name).name);print('CAPTURED',name,flush=True);break
        except Exception as e:print('CAPTURE_ERROR',repr(e),flush=True)
    @photo.on_click
    def photo_cb(_):threading.Thread(target=capture,args=('newton_deformable.png',),daemon=True).start()
    command=ROOT/'deformable_viewer_command.json';last_status=0.;last_visual=-1.
    print(f'DEFORMABLE_HAMPER_READY http://localhost:{args.port}',flush=True)
    while True:
        tick=time.monotonic();changed=False
        if command.exists():
            c=json.loads(command.read_text(encoding='utf-8-sig'));command.unlink()
            for key in pending:
                if c.get(key):pending[key]=True
            if 'play' in c:play.value=bool(c['play'])
            if 'camera' in c:aim(c['camera']['position'],c['camera']['target'])
            if 'grid' in c:grid.value=bool(c['grid'])
            if c.get('capture'):threading.Thread(target=capture,args=(c['capture'],),daemon=True).start()
            if c.get('orbit'):orbit_state.update(start=tick,low=c.get('low',False))
        if pending['clear']:
            sim.reset();play.value=False;filled=False;pending['clear']=False;changed=True
            for load in load_meshes:load.visible=False
        if pending['fill']:
            sim.reset();sim.enable_filling(True);filled=True;play.value=True;pending['fill']=False
            for load in load_meshes:load.visible=True
        if pending['press']:sim.press_rim();play.value=True;pending['press']=False
        if pending['tap']:sim.tap_bag();play.value=True;pending['tap']=False
        if play.value:sim.step(2);changed=True
        if changed:
            q=sim.a.particle_q.numpy()
            if not np.isfinite(q).all():play.value=False;status.content='Simulation diverged; paused.';continue
            positions,cov=skin.deform(q[:sim.bag_count])
            with server.atomic():
                h.centers=positions;h.covariances=cov;mesh.vertices=q[:sim.bag_count]
                inner.centers,inner.covariances=lining.deform(q[:sim.bag_count])
                backing.vertices=backing_vertices(q[:sim.bag_count],skin.f)
                for (a,b),load in zip(sim.load_ranges,load_meshes):
                    load.vertices=q[a:b]
                    load.visible=filled and show_load.value
        if not play.value:
            q=sim.a.particle_q.numpy()
            for (a,b),load in zip(sim.load_ranges,load_meshes):load.visible=filled and show_load.value
        if orbit_state['start'] is not None:
            progress=min(1.,(time.monotonic()-orbit_state['start'])/8);angle=-.90+2*np.pi*progress
            low=orbit_state['low'];aim((1.15*np.cos(angle),1.15*np.sin(angle),-.08 if low else .65),(0,0,.22 if low else .3))
            if progress>=1:orbit_state['start']=None
        if time.monotonic()-last_status>1:
            m=sim.metrics();status.content=f"Sim {sim.t:.2f} s · {'filled with clothes' if filled else 'empty bag'}\n\nBag outward bulge (p95): {m['outward_bulge_p95_m']*1000:.1f} mm; max rim displacement: {m['rim_max_displacement_m']*1000:.2f} mm.\n\nColoured objects are deformable clothing proxies."
            last_status=time.monotonic()
        time.sleep(max(.002,1/30-(time.monotonic()-tick)))

if __name__=='__main__':main()
