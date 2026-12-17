"""Interactive Newton viewer for the original bottle/cup and live PBF water."""
from runtime import ROOT, OUTPUT
import argparse
from collections import deque
import json
import time
import numpy as np
import warp as wp
from newton.viewer import ViewerGL
from simulation import PourScene,demo_target
from water_surface import WaterSurface

class Display:
    def __init__(self,scene,viewer,particles=False,renderer='gl'):
        self.scene=scene;self.viewer=viewer;self.particles=particles;self.mesh=None
        self.renderer=renderer;self.glass=None
        self.extra_draw=None
        viewer.set_model(scene.model)
        viewer.show_particles=False
        if renderer=='rtx':
            from glass_rendering import GlassObjects
            self.glass=GlassObjects(scene,viewer)
        viewer.set_camera(wp.vec3(.40,-.65,.43),-14,115)
        viewer.camera.look_at(wp.vec3(-.015,0,.175));viewer.camera.fov=38
        viewer.camera_speed=.3
        if getattr(scene,'native_mpm',False):
            from mpm_scene import MPMSurface
            self.surface=MPMSurface(scene)
        else:self.surface=WaterSurface(scene)
        self.floor=wp.array([(-2.,-2.,-.0002),(2.,-2.,-.0002),(2.,2.,-.0002),(-2.,2.,-.0002)],dtype=wp.vec3)
        self.floor_indices=wp.array([0,1,2,0,2,3],dtype=wp.int32)
        self.floor_normals=wp.array([(0.,0.,1.)]*4,dtype=wp.vec3)

    def render(self,frame):
        scene=self.scene;viewer=self.viewer
        tick=time.perf_counter()
        if not self.particles:
            self.mesh=self.surface.extract()
        wp.synchronize();surface_ms=(time.perf_counter()-tick)*1000
        tick=time.perf_counter()
        viewer.begin_frame(scene.t)
        viewer.log_state(scene.state)
        viewer.log_mesh('/scene/table',self.floor,self.floor_indices,self.floor_normals,color=(.48,.53,.59),roughness=.68)
        if self.glass:self.glass.draw(scene,viewer)
        has_water=False
        if self.particles:
            viewer.log_points('/scene/water_particles',scene.state.particle_q,
                              radii=scene.spacing*.47,colors=(1.,.56,.08))
        else:
            points,indices,normals=self.mesh.to_arrays()
            if points is not None and len(points):
                has_water=True
                viewer.log_mesh('/scene/water',points,indices,normals,color=(1.,.60,.10),
                                roughness=.025,metallic=0.,dynamic=True,backface_culling=False)
        if self.glass:self.glass.bind(viewer,has_water)
        if self.extra_draw:self.extra_draw()
        viewer.end_frame()
        return surface_ms,(time.perf_counter()-tick)*1000

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--headless',action='store_true')
    parser.add_argument('--demo',action='store_true')
    parser.add_argument('--particles',action='store_true')
    parser.add_argument('--eager',action='store_true',help='Disable the version-scoped CUDA graph optimization')
    parser.add_argument('--solver',choices=('pbf',),default='pbf')
    parser.add_argument('--spacing',type=float,default=None,help='Fluid particle spacing in metres')
    parser.add_argument('--mpm-voxel',type=float,default=.0045)
    parser.add_argument('--mpm-prewarm',type=int,default=60)
    parser.add_argument('--renderer',choices=('rtx','gl'),default='rtx',help='RTX provides refractive glass and amber water')
    parser.add_argument('--frames',type=int,default=0)
    parser.add_argument('--width',type=int,default=1280)
    parser.add_argument('--height',type=int,default=800)
    parser.add_argument('--render-fps',type=float,default=30.,help='Visible-window render pacing; physics remains 60 Hz')
    parser.add_argument('--snapshots',action='store_true')
    parser.add_argument('--record',action='store_true')
    parser.add_argument('--fixed-step',action='store_true',help='One simulation step/render for reproducible capture; not a real-time measurement')
    parser.add_argument('--wall-clock',action='store_true',help='Use elapsed wall time even with headless RTX (performance qualification)')
    args=parser.parse_args()
    if args.particles and args.renderer=='rtx':parser.error('--particles requires --renderer gl')
    if args.solver=='mpm':
        from mpm_scene import MPMScene
        scene=MPMScene(spacing=args.spacing or .0015,voxel_size=args.mpm_voxel,prewarm=args.mpm_prewarm)
    else:scene=PourScene(spacing=args.spacing or .0025,use_graph=not args.eager)
    output_prefix=args.renderer+('_mpm' if args.solver=='mpm' else '')
    if args.renderer=='rtx':
        from glass_rendering import configure_ovrtx,GlassViewerRTX
        configure_ovrtx()
        viewer=GlassViewerRTX(width=args.width,height=args.height,headless=args.headless,
                         vsync=False,environment='studio',async_rendering=False)
    else:
        viewer=ViewerGL(width=args.width,height=args.height,headless=args.headless,vsync=False)
    display=Display(scene,viewer,args.particles,args.renderer)
    status=scene.status();history=deque(maxlen=120);timings=[];samples=[]
    mode={'demo':args.demo};frame=0;accumulator=0.;last=time.perf_counter()
    dropped=0.;snapshot_done=set();writer=None;reset_key_was_down=False
    if args.record:
        import imageio.v2 as imageio
        writer=imageio.get_writer(OUTPUT/('mpm_pour_demo.mp4' if args.solver=='mpm' else 'pour_demo.mp4'),fps=60,codec='libx264',quality=8,macro_block_size=1)
    def reset():
        nonlocal accumulator,status,last
        mode['demo']=False
        scene.reset();accumulator=0.;status=scene.status();last=time.perf_counter()
    viewer.set_reset_callback(reset)
    def ui(imgui):
        imgui.text('BOTTLE / WATER / CUP')
        imgui.text('Clear glass / amber water' if args.renderer=='rtx' else 'Live pouring / fast preview')
        imgui.separator()
        changed,target=imgui.slider_float('Tilt (degrees)',scene.target_degrees,0.,130.)
        if changed:mode['demo']=False;scene.set_tilt(target)
        if imgui.button('Pour 110 deg'):mode['demo']=False;scene.set_tilt(110)
        imgui.same_line()
        if imgui.button('Upright'):mode['demo']=False;scene.set_tilt(0)
        if imgui.button('Reset water'):mode['demo']=False;reset()
        imgui.same_line()
        if imgui.button('Auto demo'):reset();mode['demo']=True
        imgui.separator()
        imgui.text(f'Actual tilt: {status["angle_deg"]:.1f} deg')
        imgui.text(f'In bottle: {status["bottle_ml"]:.1f} mL')
        imgui.text(f'In cup:    {status["cup_ml"]:.1f} mL')
        imgui.text(f'In flight: {status["airborne_ml"]:.1f} mL')
        imgui.text(f'Spilled:   {status["spilled_ml"]:.1f} mL')
        imgui.text(f'Total: {scene.volume_ml:.1f} mL')
        imgui.separator()
        imgui.text('J / L: adjust tilt')
        imgui.text('U: upright | P: pour | R: reset')
        imgui.text('SPACE: pause | Mouse: camera')
        if history:
            a=np.asarray(history)
            imgui.text(f'Frame: {a[:,3].mean():.1f} ms | {1000/max(a[:,3].mean(),.1):.0f} FPS')
            imgui.text(f'Physics: {a[:,0].mean():.1f} ms')
        if accumulator>.05:imgui.text(f'Backlog: {accumulator:.2f} s')
        if dropped>.01:imgui.text(f'Overload time discarded: {dropped:.2f} s')
    viewer.register_ui_callback(ui,position='panel')
    try:
        while viewer.is_running():
            started=time.perf_counter();elapsed=started-last;last=started
            # Arrow keys belong to the viewer's camera navigation.
            if viewer.is_key_down('J'):mode['demo']=False;scene.set_tilt(scene.target_degrees-60*min(elapsed,.05))
            if viewer.is_key_down('L'):mode['demo']=False;scene.set_tilt(scene.target_degrees+60*min(elapsed,.05))
            if viewer.is_key_down('U'):mode['demo']=False;scene.set_tilt(0)
            if viewer.is_key_down('P'):mode['demo']=False;scene.set_tilt(110)
            reset_key_down=viewer.is_key_down('R')
            if reset_key_down and not reset_key_was_down:reset()
            reset_key_was_down=reset_key_down
            should=viewer.should_step()
            fixed=args.fixed_step or (args.headless and not args.wall_clock)
            if fixed or viewer.is_paused():
                count=int(should);accumulator=0.
            else:
                accumulator+=elapsed
                if accumulator>.5:dropped+=accumulator-.5;accumulator=.5
                count=min(8,int(accumulator/scene.frame_dt)) if should else 0
            physics_ms=0.
            for _ in range(count):
                if mode['demo']:scene.set_tilt(demo_target(scene.t))
                tick=time.perf_counter();scene.step();wp.synchronize()
                physics_ms+=(time.perf_counter()-tick)*1000
                if not fixed and not viewer.is_paused():accumulator-=scene.frame_dt
            if frame%15==0:status=scene.status();samples.append(status)
            if frame%120==0:print('STATUS',frame,json.dumps(status),flush=True)
            surf,render=display.render(frame)
            if frame==0:
                window=viewer._window if args.renderer=='rtx' else viewer.renderer.window
                if window:window.set_caption('Newton | Glass bottle & amber water')
                last=time.perf_counter();accumulator=0.
                print('POUR_READY',flush=True)
            labels={1.2:'upright',4.2:'pouring',8.4:'stopped',14.5:'received'}
            label=next((name for t,name in labels.items() if scene.t>=t and name not in snapshot_done),None)
            if writer or (args.snapshots and label):
                if args.renderer=='rtx':
                    from glass_rendering import screenshot_pixels
                    pixels=screenshot_pixels(viewer)
                else:pixels=viewer.get_frame(render_ui=True).numpy()
                if writer:writer.append_data(pixels)
                if args.snapshots and label:
                    from PIL import Image
                    Image.fromarray(pixels).save(OUTPUT/(output_prefix+'_'+label+'.png'));snapshot_done.add(label)
            if not fixed and args.render_fps>0:
                time.sleep(max(0.,1/args.render_fps-(time.perf_counter()-started)))
            total=(time.perf_counter()-started)*1000
            if frame>=60:
                row=[physics_ms,surf,render,total];history.append(row);timings.append(row)
            frame+=1
            if args.frames and frame>=args.frames:break
        a=np.asarray(timings)
        report={'frames':frame,'render_size':[args.width,args.height],
                'fixed_step_capture':bool(args.fixed_step or (args.headless and not args.wall_clock)),
                'render_backend':'Newton ViewerRTX / OVRTX' if args.renderer=='rtx' else 'Newton ViewerGL','surface':not args.particles,
                'target_render_fps':args.render_fps,'warmup_render_frames_excluded':60,
                'device':wp.get_device().name,'simulation_time_s':scene.t,
                'cuda_graph':scene.graph is not None,'solver':args.solver,
                'discarded_wall_time_s':dropped,'remaining_backlog_s':accumulator,
                'samples':samples,'final':scene.status()}
        if len(a):report['timing_ms']={name:{'mean':float(a[:,i].mean()),
            'p95':float(np.quantile(a[:,i],.95)),'max':float(a[:,i].max())}
            for i,name in enumerate(('physics_per_render','surface','render_ui','frame'))}
        (OUTPUT/(output_prefix+'_viewer_report.json')).write_text(json.dumps(report,indent=2))
        print(json.dumps({k:v for k,v in report.items() if k!='samples'}),flush=True)
    except Exception:
        (OUTPUT/'viewer_failure.json').write_text(json.dumps({'frame':frame,'status':scene.status()},indent=2))
        raise
    finally:
        if writer:writer.close()
        viewer.close()

if __name__=='__main__':main()
