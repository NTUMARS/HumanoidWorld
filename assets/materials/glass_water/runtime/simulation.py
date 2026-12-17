"""One original bottle, one original cup, and conserved live water particles."""
from runtime import ROOT
import numpy as np
import warp as wp
import newton
import trimesh
from scipy.spatial.transform import Rotation
from fluid import SolverPBF, mesh_distance
from collision_field import CollisionField,build_field

BOTTLE_HEIGHT=.19849936664104462
PIVOT=(-.075,0.0,.245)
CUP_POSITION=(.075,0.0,0.0)

@wp.kernel
def drive(q:wp.array[wp.transform],qd:wp.array[wp.spatial_vector],angle:wp.array[float],
          target:wp.array[float],height:float,mouth:wp.vec3,dt:float):
    previous=angle[0]
    current=previous+wp.clamp(target[0]-previous,-60.0*dt,60.0*dt)
    angle[0]=current
    rot=wp.quat_from_axis_angle(wp.vec3(0.0,1.0,0.0),current*wp.pi/180.0)
    offset=wp.quat_rotate(rot,wp.vec3(0.0,0.0,height*.5))
    translation=mouth-offset
    angular=wp.vec3(0.0,(current-previous)*wp.pi/(180.0*dt),0.0)
    linear=-wp.cross(angular,offset)
    q[0]=wp.transform(translation,rot)
    qd[0]=wp.spatial_vector(linear,angular)

@wp.kernel
def measure(p:wp.array[wp.vec3],q:wp.array[wp.transform],meshes:wp.array[wp.uint64],
            result:wp.array[wp.vec2]):
    i=wp.tid()
    a,_=mesh_distance(meshes[0],p[i],q[0],.03)
    b,_=mesh_distance(meshes[1],p[i],q[1],.03)
    result[i]=wp.vec2(a,b)

def rotation_y(degrees):
    t=np.deg2rad(degrees);c=np.cos(t);s=np.sin(t)
    return np.array([[c,0,s],[0,1,0],[-s,0,c]])

class PourScene:
    frame_dt=1/60
    def __init__(self,spacing=.0025,iterations=5,substeps=5,use_graph=True,initial_positions=None,external_motion=False):
        wp.set_device('cuda:0')
        self.spacing=spacing;self.substeps=substeps;self.dt=self.frame_dt/substeps
        self.angle=wp.zeros(1,dtype=float);self.target=wp.zeros(1,dtype=float)
        self.target_degrees=0.;self.t=0.;self.graph=None;self.initial_sleep=True
        self.external_motion=external_motion
        self.geometry={name:dict(np.load(ROOT/'assets'/('bottle_thick.npz' if name=='bottle' else 'cup.npz')))
                       for name in ('bottle','cup')}
        builder=newton.ModelBuilder(up_axis=newton.Axis.Z)
        initial_position=np.array(PIVOT)-[0,0,BOTTLE_HEIGHT*.5]
        cup_position=CUP_POSITION
        if initial_positions is not None:initial_position,cup_position=initial_positions
        self.initial_pose=wp.transform(initial_position,wp.quat_identity())
        for i,(name,pos) in enumerate((('bottle',initial_position),('cup',cup_position))):
            body=builder.add_link(xform=wp.transform(pos,wp.quat_identity()),is_kinematic=True,label=name)
            data=self.geometry[name]
            cfg=newton.ModelBuilder.ShapeConfig(density=0,has_shape_collision=False,has_particle_collision=False)
            builder.add_shape_mesh(body,mesh=newton.Mesh(data['vertices'],data['triangles'].flatten(),compute_inertia=False),
                cfg=cfg,label=name+'_visual',color=(.72,.84,.88),opacity=.23)
        coords=np.arange(-.03+spacing/2,.03,spacing)
        z=np.arange(.010+spacing/2,.174,spacing)
        profile_z=np.array([.01,.1415,.1474,.1543,.1613,.1683,.1743])
        profile_r=np.array([.029,.029,.028,.025,.021,.016,.012])
        points=np.array([(x,y,zz) for zz in z for y in coords for x in coords
                         if x*x+y*y<np.interp(zz,profile_z,profile_r)**2],dtype=np.float32)
        # Reference water is about 500 mL; thick glass reduces usable space.
        points=points[:round(400./(spacing**3*1e6))]
        points+=initial_position.astype(np.float32)
        self.volume_ml=len(points)*spacing**3*1e6
        builder.add_particles(pos=points,vel=np.zeros_like(points),
            mass=np.full(len(points),1000*spacing**3),radius=np.full(len(points),spacing*.45))
        self.model=builder.finalize(device='cuda:0');self.state=self.model.state()
        self.collision_meshes=[];self.collision_fields=[]
        for name in ('bottle','cup'):
            data=self.geometry[name]
            # The bottle's derived 2 mm wall needs a smaller collision margin.
            # The original source USD files remain byte-for-byte intact.
            contact=trimesh.Trimesh(data['vertices'],data['triangles'],process=True)
            if not contact.is_watertight:raise ValueError(f'{name} collision shell is not closed')
            margin=.00075 if name=='bottle' else .0015
            vertices=contact.vertices+contact.vertex_normals*margin
            self.collision_meshes.append(wp.Mesh(points=wp.array(vertices,dtype=wp.vec3),
                indices=wp.array(contact.faces.flatten(),dtype=wp.int32)))
            self.collision_fields.append(build_field(name,self.collision_meshes[-1],vertices,contact.faces))
        self.mesh_ids=wp.array([m.id for m in self.collision_meshes],dtype=wp.uint64)
        self.fields=wp.array(self.collision_fields,dtype=CollisionField)
        self.solver=SolverPBF(self.model,self.mesh_ids,self.fields,spacing,iterations)
        self.distance=wp.zeros(len(points),dtype=wp.vec2)
        # The sampled volume starts above the curved bottle floor. Relax it
        # under gravity before showing frame zero, then reuse this state on
        # Reset. The prepared initial state sleeps until the first tilt command;
        # after waking, all water stays live through pouring and settling.
        print('Settling initial water...',flush=True)
        for _ in range(180):self.simulate()
        self.initial_points=self.state.particle_q.numpy().copy()
        self.initial_gpu=wp.clone(self.state.particle_q)
        self.reset()
        if use_graph:
            with wp.ScopedCapture() as capture:self.simulate()
            self.graph=capture.graph
            self.reset()
        print(f'Newton PBF: {len(points)} particles, {self.volume_ml:.2f} mL, {substeps} substeps',flush=True)

    def reset(self):
        self.state.body_q.assign(self.model.body_q);self.state.body_qd.zero_()
        self.state.particle_q.assign(self.initial_gpu);self.state.particle_qd.zero_()
        self.solver.previous.assign(self.model.body_q)
        self.angle.zero_();self.target.zero_();self.target_degrees=0.;self.t=0.
        self.initial_sleep=True

    def set_tilt(self,degrees):
        degrees=float(np.clip(degrees,0,130))
        if degrees!=self.target_degrees:
            self.target.assign(np.array([degrees],dtype=np.float32));self.target_degrees=degrees

    def simulate(self):
        for _ in range(self.substeps):
            if not self.external_motion:
                wp.launch(drive,1,inputs=[self.state.body_q,self.state.body_qd,self.angle,self.target,
                                        BOTTLE_HEIGHT,wp.vec3(PIVOT),self.dt])
            self.solver.step(self.state,self.state,None,None,self.dt)

    def step(self):
        if self.initial_sleep and abs(self.target_degrees)<1.e-6:
            self.t+=self.frame_dt
            return
        self.initial_sleep=False
        if self.graph is None:self.simulate()
        else:
            # Warp 1.17 native/hashgrid.cpp records an H2D copy from a STATIC
            # host grid descriptor in CUDA graphs. ParticleSurface builds a
            # different float grid and overwrites that same descriptor.
            # Refresh this grid eagerly before replay, so the captured H2D
            # copies use our grid, not the surface extractor's. All captured
            # builds below use only this single, fixed-size solver grid.
            self.solver.grid.build(self.state.particle_q,self.solver.h)
            wp.capture_launch(self.graph)
        self.t+=self.frame_dt

    def status(self):
        p=self.state.particle_q.numpy();v=self.state.particle_qd.numpy()
        poses=self.state.body_q.numpy();pose=poses[0];R=Rotation.from_quat(pose[3:]).as_matrix()
        angle=float(np.degrees(np.arctan2(R[0,2],R[2,2])))
        local=(p-pose[:3])@R
        # Interior classification uses a measured radius profile, never drives physics.
        z=np.array([.009,.0155,.1415,.1474,.1543,.1613,.1683,.1743,.1804,.1865,.1926,.1985])
        r=np.array([.03175,.03275,.03275,.03166,.02869,.02470,.01971,.01569,.01306,.01255,.01255,.01385])
        taper=np.clip((z-.0075)/.008,0.,1.);r-=.0015*taper*taper*(3.-2.*taper)
        radial=np.linalg.norm(local[:,:2],axis=1)
        bottom=np.interp(radial,[0,.0080415,.0160797,.0241654,.0300513,.0317545],
                         [.005999,.005998,.004993,.003471,.002720,.008546])
        inside_bottle=(local[:,2]>=bottom-.00015)&(local[:,2]<BOTTLE_HEIGHT)&(radial<np.interp(local[:,2],z,r)+.00015)
        cup=(p-poses[1,:3])@Rotation.from_quat(poses[1,3:]).as_matrix()
        inside_cup=(np.linalg.norm(cup[:,:2],axis=1)<.073)&(cup[:,2]>=.004)&(cup[:,2]<.094)&~inside_bottle
        on_floor=(p[:,2]<self.spacing*1.5)&~inside_bottle&~inside_cup
        airborne=~(inside_bottle|inside_cup|on_floor)
        wp.launch(measure,len(p),inputs=[self.state.particle_q,self.state.body_q,self.mesh_ids,self.distance])
        d=self.distance.numpy()
        scale=self.spacing**3*1e6
        return {'time_s':self.t,'angle_deg':angle,'target_deg':self.target_degrees,
            'initial_sleep':self.initial_sleep,
            'particles':len(p),'initial_water_ml':self.volume_ml,
            **{name+'_ml':float(mask.sum()*scale) for name,mask in
               [('bottle',inside_bottle),('cup',inside_cup),('spilled',on_floor),('airborne',airborne)]},
            'finite':bool(np.isfinite(p).all() and np.isfinite(v).all()),
            'max_wall_penetration_mm':float(max(0,-d.min())*1000),
            'min_height_m':float(p[:,2].min()),'max_speed_m_s':float(np.linalg.norm(v,axis=1).max()),
            'density_ratio_mean':float(self.solver.density.numpy().mean()),
            'density_ratio_max':float(self.solver.density.numpy().max())}

def demo_target(time_s):
    if time_s<2.:return 0.
    if time_s<5.7:return 116.
    if time_s<8.5:return 0.
    if time_s<11.5:return 116.
    return 0.

if __name__=='__main__':
    import json,time
    from runtime import OUTPUT
    scene=PourScene();samples=[];timings=[]
    for frame in range(840):
        scene.set_tilt(demo_target(scene.t))
        tick=time.perf_counter();scene.step();wp.synchronize()
        timings.append((time.perf_counter()-tick)*1000)
        if frame%30==0:
            row=scene.status();samples.append(row);print(json.dumps(row),flush=True)
    result={'samples':samples,'final':scene.status(),'timing_ms':{
        'mean':float(np.mean(timings[60:])),'p95':float(np.quantile(timings[60:],.95)),
        'max':float(max(timings[60:]))}}
    (OUTPUT/'physics_probe.json').write_text(json.dumps(result,indent=2))
