"""Live Newton simulation with the actual Gaussian splats in the Viser renderer."""
from newton_hamper import *
import argparse, json, threading, time
from newton.viewer import ViewerViser
from newton._src.viewer.utils import to_numpy
from PIL import Image

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--port',type=int,default=8093);args=parser.parse_args()
    if not hasattr(ViewerViser,'_to_numpy'):ViewerViser._to_numpy=staticmethod(to_numpy)
    model,solver,a,b,control=create_simulation()
    import viser
    original_server=viser.ViserServer
    class LocalViserServer(original_server):
        def __init__(self,*args,**kwargs):
            kwargs['host']='127.0.0.1'
            super().__init__(*args,**kwargs)
    viser.ViserServer=LocalViserServer
    viewer=ViewerViser(port=args.port,label='Beige hamper · Newton rigid-body sim')
    viewer.set_model(model);viewer.show_gaussians=True;viewer.show_collision=False
    viewer.gaussians_max_points=1_000_000
    server=viewer._server
    camera_pos=np.array([1.05,-1.20,.95]);camera_target=np.array([0.,0.,.36])
    def aim(pos,target):
        viewer._camera_request=(np.array(pos),np.array(target),np.array([0.,0.,1.]))
        server.initial_camera.position=tuple(pos);server.initial_camera.look_at=tuple(target)
        server.initial_camera.up=(0.,0.,1.);server.initial_camera.fov=.85
        for client in server.get_clients().values():
            viewer._apply_camera_to_client(client);client.camera.fov=.85
    aim(camera_pos,camera_target)
    pending={'reset':False,'push':False,'capture':False};t=0.;push_until=-1
    with server.gui.add_folder('Scanned hamper',expand_by_default=True):
        server.gui.add_markdown('**Fully rigid reference** · all 40,200 original Gaussians kept\n\nBottom and four legs repaired separately; 5,935 stray display points hidden (reversible). For the soft version run run_deformable.py.\n\nCompleted surfaces are inferred. Mass 1.0 kg and friction 0.5 are uncalibrated estimates.')
        play=server.gui.add_checkbox('Run',initial_value=False)
        reset=server.gui.add_button('Reset')
        push=server.gui.add_button('Push hamper')
        collision=server.gui.add_checkbox('Show colliders',initial_value=False)
        grid=server.gui.add_checkbox('Ground grid',initial_value=True)
        front=server.gui.add_button('Front view');back=server.gui.add_button('Back view')
        bottom=server.gui.add_button('Bottom view');bottom_flat=server.gui.add_button('Bottom face-on')
        photo=server.gui.add_button('Save screenshot')
    @reset.on_click
    def reset_cb(event):pending['reset']=True
    @push.on_click
    def push_cb(event):pending['push']=True;play.value=True
    @collision.on_update
    def collision_cb(event):viewer.show_collision=collision.value
    @front.on_click
    def front_cb(event):grid.value=True;aim(camera_pos,camera_target)
    @back.on_click
    def back_cb(event):grid.value=True;aim([-1.05,1.2,.95],camera_target)
    @bottom.on_click
    def bottom_cb(event):grid.value=False;aim([.45,-.60,-.65],[0,0,.19])
    @bottom_flat.on_click
    def bottom_flat_cb(event):grid.value=False;aim([.02,-.03,-.80],[0,0,.08])
    original_plane_log=viewer._log_plane_instances
    def plane_log(name,plane_info,xforms,scales,hidden=False):
        return original_plane_log(name,plane_info,xforms,scales,hidden=hidden or not grid.value)
    viewer._log_plane_instances=plane_log
    def capture(path):
        try:
            for client in server.get_clients().values():
                pixels=client.get_render(height=1200,width=1200,transport_format='png')
                Image.fromarray(pixels).save(path)
                print('CAPTURED',str(path),flush=True);break
        except Exception as e:print('CAPTURE_ERROR',repr(e),flush=True)
    @photo.on_click
    def photo_cb(event):threading.Thread(target=capture,args=(ROOT/'qa/newton_view.png',),daemon=True).start()
    viewer.begin_frame(0);viewer.log_state(a);viewer.end_frame()
    print(f'NEWTON_HAMPER_READY http://localhost:{args.port}',flush=True)
    command_path=ROOT/'viewer_command.json'
    while viewer.is_running():
        tick=time.monotonic()
        if command_path.exists():
            command=json.loads(command_path.read_text(encoding='utf-8-sig'));command_path.unlink()
            if 'camera' in command:aim(command['camera']['position'],command['camera']['target'])
            if 'play' in command:play.value=bool(command['play'])
            if command.get('reset'):pending['reset']=True
            if command.get('capture'):
                threading.Thread(target=capture,args=(ROOT/'qa'/Path(command['capture']).name,),daemon=True).start()
        if pending['reset']:
            solver.reset(a);b=model.state();t=0;push_until=-1;pending['reset']=False;play.value=False
        if pending['push']:
            push_until=t+.25;pending['push']=False
        if play.value:
            for substep in range(40):
                a.clear_forces()
                if t<push_until:
                    forces=a.body_f.numpy();forces[0,0]=4.;a.body_f.assign(forces)
                solver.step(a,b,control,None,1/1200);a,b=b,a;t+=1/1200
        viewer.begin_frame(t);viewer.log_state(a);viewer.end_frame()
        time.sleep(max(.005,1/30-(time.monotonic()-tick)))

if __name__=='__main__':main()
