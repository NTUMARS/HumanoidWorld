"""Newton VBD: continuous firm bag and reinforced rim, attached to rigid support fixtures."""
from runtime_setup import configure
configure()
from pathlib import Path
import json,time
import numpy as np
import warp as wp
import newton
from scipy.spatial.transform import Rotation
from deformable_geometry import make_bag,frame_polylines
ROOT=Path(__file__).resolve().parent

@wp.kernel
def damp_fabric_velocity(velocity:wp.array(dtype=wp.vec3),factor:float):
    i=wp.tid()
    velocity[i]=velocity[i]*factor

@wp.kernel
def elastic_rim_restoration(previous:wp.array(dtype=wp.vec3),q:wp.array(dtype=wp.vec3),
    qd:wp.array(dtype=wp.vec3),rest:wp.array(dtype=wp.vec3),ids:wp.array(dtype=wp.int32),
    inv_mass:wp.array(dtype=float),flags:wp.array(dtype=wp.int32),stiffness:float,dt:float):
    i=ids[wp.tid()]
    if (flags[i]&1)!=0:
        w=inv_mass[i]
        blend=w/(w+1.0/(stiffness*dt*dt))
        p=q[i]+blend*(rest[i]-q[i])
        q[i]=p;qd[i]=(p-previous[i])/dt

class DeformableHamper:
    def __init__(self,filled=False,device='cuda:0',asset_path=None):
        if asset_path:
            from pxr import Usd,UsdGeom
            stage=Usd.Stage.Open(str(asset_path));root=stage.GetDefaultPrim()
            self.cfg=json.loads(root.GetAttribute('hamper:physicsConfigJSON').Get())
            mesh=UsdGeom.Mesh(stage.GetPrimAtPath('/Hamper/Simulation/BagMesh'))
            self.v=np.array(mesh.GetPointsAttr().Get(),np.float32);self.f=np.array(mesh.GetFaceVertexIndicesAttr().Get(),np.int32).reshape(-1,3)
            self.pins=np.array(mesh.GetPrim().GetAttribute('hamper:pinnedVertices').Get(),np.int32);self.rim=np.array(mesh.GetPrim().GetAttribute('hamper:rimVertices').Get(),np.int32)
            lines=np.array(root.GetAttribute('hamper:frameLinePoints').Get(),np.float32);offsets=list(root.GetAttribute('hamper:frameLineOffsets').Get())
            self.frame_lines=[lines[a:b] for a,b in zip(offsets[:-1],offsets[1:])]
        else:
            self.cfg=json.loads((ROOT/'deformable_config.json').read_text(encoding='utf-8-sig'));self.v,self.f,self.pins,self.rim=make_bag();self.frame_lines=frame_polylines()
        c=self.cfg;self.bag_count=len(self.v)
        self.t=0.;self.device=device;self.filled=filled
        b=newton.ModelBuilder(up_axis=newton.Axis.Z,gravity=(0,0,-9.81))
        area=np.linalg.norm(np.cross(self.v[self.f[:,1]]-self.v[self.f[:,0]],self.v[self.f[:,2]]-self.v[self.f[:,0]]),axis=1).sum()/2
        b.add_cloth_mesh(pos=wp.vec3(),rot=wp.quat_identity(),scale=1.,vel=wp.vec3(),vertices=self.v.tolist(),indices=self.f.ravel().tolist(),
          density=c['bag_and_rim_mass_kg']/area,tri_ke=c['bag_stretch_stiffness'],tri_ka=c['bag_area_stiffness'],tri_kd=c['triangle_damping'],
          edge_ke=c['bag_bending_stiffness'],edge_kd=c['bending_damping'],particle_radius=c['particle_radius_m'],label='FirmBagWithElasticRim')
        for i,tri in enumerate(b.tri_indices):
            if self.v[tri,2].mean()>=c['rim_band_start_z_m']:
                b.tri_materials[i]=(c['rim_stretch_stiffness'],c['rim_area_stiffness'],c['triangle_damping'],0.,0.)
        for i,edge in enumerate(b.edge_indices):
            valid=[j for j in edge if j>=0]
            if self.v[valid,2].mean()>=c['rim_band_start_z_m']:
                b.edge_bending_properties[i]=(c['rim_bending_stiffness'],c['bending_damping'])
        self.frame_bodies=[]
        cfg=b.default_shape_cfg.copy();cfg.density=0.;cfg.mu=c['friction'];cfg.ke=c['contact_stiffness'];cfg.kd=c['contact_damping'];cfg.margin=.002
        for side,line in enumerate(self.frame_lines):
            body=b.add_link(mass=c['frame_mass_kg']/2,label=f'RigidSupport_{side}');self.frame_bodies.append(body)
            joint=b.add_joint_fixed(parent=-1,child=body,label=f'FillingFixture_{side}');b.add_articulation([joint])
            for k,(a,d) in enumerate(zip(line[:-1],line[1:])):
                axis=d-a;z=axis/np.linalg.norm(axis)
                rot=wp.quat_between_vectors(wp.vec3(0,0,1),wp.vec3(*z))
                b.add_shape_capsule(body,xform=wp.transform(wp.vec3(*((a+d)/2)),rot),radius=.0055,half_height=float(np.linalg.norm(axis)/2),cfg=cfg,label=f'frame_{side}_{k}')
            b.body_inertia[body]=wp.mat33(np.diag([.012,.012,.003]).astype(np.float32))
        b.add_ground_plane(cfg=cfg)
        self.load_ranges=[]
        if filled:
            template=newton.ModelBuilder()
            template.add_soft_grid(pos=wp.vec3(-1,-1,-1),rot=wp.quat_identity(),vel=wp.vec3(),dim_x=5,dim_y=4,dim_z=2,
                cell_x=.4,cell_y=.5,cell_z=1.,density=1.,k_mu=1.,k_lambda=1.,k_damp=0.)
            cube=np.array(template.particle_q);rounded=np.empty_like(cube)
            for axis in range(3):
                others=[k for k in range(3) if k!=axis];a=cube[:,others[0]]**2;d=cube[:,others[1]]**2
                rounded[:,axis]=cube[:,axis]*np.sqrt(np.maximum(0,1-a/2-d/2+a*d/3))
            tetra=np.array(template.tet_indices,np.int32)
            for j in range(c['fill_bundle_count']):
                begin=b.particle_count;dims=np.array(c['fill_bundle_size_m'])
                center=np.array([.008*(-1)**j,0,.685+j*.16]);vertices=rounded*dims/2
                b.add_soft_mesh(pos=wp.vec3(*center),rot=wp.quat_identity(),scale=1.,vel=wp.vec3(),vertices=vertices.tolist(),indices=tetra.ravel().tolist(),density=c['fill_bundle_density_kg_m3'],
                    k_mu=c['fill_bundle_shear_modulus_pa'],k_lambda=c['fill_bundle_lame_lambda_pa'],k_damp=c.get('fill_bundle_viscosity_pa_s',20.),particle_radius=.003)
                self.load_ranges.append((begin,b.particle_count))
        b.color(include_bending=True)
        self.model=b.finalize(device=device)
        flags=self.model.particle_flags.numpy();flags[self.pins]&=~int(newton.ParticleFlags.ACTIVE);self.model.particle_flags.assign(flags)
        self.model.soft_contact_ke=c['contact_stiffness'];self.model.soft_contact_kd=c['contact_damping'];self.model.soft_contact_mu=c['friction'];self.model.soft_contact_margin=.006
        self.solver=newton.solvers.SolverVBD(self.model,iterations=c['solver_iterations'],particle_enable_self_contact=True,
            rigid_compliant_alm=True,
            particle_self_contact_gap=c['self_contact_gap_m'],particle_self_contact_margin=c['self_contact_margin_m'],
            particle_rest_shape_contact_exclusion_radius=c.get('rest_contact_exclusion_m',0.),
            rigid_body_particle_contact_buffer_size=512)
        self.a=self.model.state();self.b=self.model.state();self.control=self.model.control()
        self.user_force=wp.zeros(self.model.particle_count,dtype=wp.vec3,device=device);self.press_until=-1.
        self.rim_band=np.flatnonzero(self.v[:,2]>=c['rim_band_start_z_m']).astype(np.int32)
        self.rim_ids=wp.array(self.rim_band,dtype=wp.int32,device=device)
        self.rest_array=wp.array(self.v,dtype=wp.vec3,device=device)
        self.pipeline=newton.CollisionPipeline(self.model);self.contacts=self.pipeline.contacts()
        self.edges=np.unique(np.sort(self.f[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1),axis=0)
        self.rest_length=np.linalg.norm(self.v[self.edges[:,0]]-self.v[self.edges[:,1]],axis=1)
        self.graph=None
        if wp.get_device(device).is_cuda:
            with wp.ScopedCapture(device=device) as capture:self.advance()
            self.graph=capture.graph
        self.flags_active=self.model.particle_flags.numpy().copy()
        self.initial_q=self.model.particle_q.numpy().copy()

    def enable_filling(self,value):
        flags=self.flags_active.copy()
        if not value:
            for a,b in self.load_ranges:flags[a:b]&=~int(newton.ParticleFlags.ACTIVE)
        self.model.particle_flags.assign(flags)

    def reset(self):
        self.solver.reset(self.a);self.solver.reset(self.b)
        self.solver.rebuild_bvh(self.a);self.pipeline.reset_contact_matching()
        self.t=0.;self.enable_filling(False);self.user_force.zero_();self.press_until=-1.

    def press_rim(self):
        ids=np.flatnonzero((self.v[:,2]>.554)&(self.v[:,1]<-.12)&(np.abs(self.v[:,0])<.065))
        force=np.zeros((self.model.particle_count,3),np.float32);force[ids,2]=-6./len(ids)
        self.user_force.assign(force);self.press_until=self.t+.35

    def tap_bag(self):
        ids=np.flatnonzero((self.v[:,2]>.22)&(self.v[:,2]<.38)&(self.v[:,1]<-.11)&(np.abs(self.v[:,0])<.08))
        force=np.zeros((self.model.particle_count,3),np.float32);force[ids,1]=1./len(ids)
        self.user_force.assign(force);self.press_until=self.t+.12

    def advance(self):
        for _ in range(self.cfg['substeps_per_frame']):
            self.a.clear_forces();wp.copy(self.a.particle_f,self.user_force);self.pipeline.collide(self.a,self.contacts)
            self.solver.step(self.a,self.b,self.control,self.contacts,1/(60*self.cfg['substeps_per_frame']))
            # Reduced compliant shape support for the reinforced rim, anchored to the fixed frame.
            # This is an explicit XPBD attachment approximation, not a measured ring material.
            wp.launch(elastic_rim_restoration,dim=len(self.rim_band),inputs=[self.a.particle_q,self.b.particle_q,
                self.b.particle_qd,self.rest_array,self.rim_ids,self.model.particle_inv_mass,self.model.particle_flags,
                self.cfg.get('rim_shape_support_n_per_m',250.),1/(60*self.cfg['substeps_per_frame'])],device=self.device)
            # Time-step-independent viscous drag on fabric only. This dissipates
            # residual oscillation without pinning the bag or suppressing filling.
            rate=self.cfg.get('fabric_velocity_damping_per_s',0.)
            if rate>0:
                wp.launch(damp_fabric_velocity,dim=self.bag_count,inputs=[self.b.particle_qd,
                    float(np.exp(-rate/(60*self.cfg['substeps_per_frame'])))],device=self.device)
            self.a,self.b=self.b,self.a

    def step(self,frames=1):
        for _ in range(frames):
            if self.press_until>=0 and self.t>=self.press_until:self.user_force.zero_();self.press_until=-1.
            if self.graph:wp.capture_launch(self.graph)
            else:self.advance()
            self.t+=1/60

    def metrics(self):
        allq=self.a.particle_q.numpy();q=allq[:self.bag_count];vel=self.a.particle_qd.numpy()
        ratio=np.linalg.norm(q[self.edges[:,0]]-q[self.edges[:,1]],axis=1)/self.rest_length
        body=self.a.body_q.numpy();mid=(self.v[:,2]>.07)&(self.v[:,2]<.45)
        radial=np.linalg.norm(q[:,:2],axis=1)-np.linalg.norm(self.v[:,:2],axis=1)
        out={'time_s':self.t,'finite':bool(np.isfinite(allq).all()),'max_speed_m_s':float(np.linalg.norm(vel,axis=1).max()),
            'max_strain_ratio':float(ratio.max()),'p99_strain_ratio':float(np.quantile(ratio,.99)),
            'outward_bulge_p95_m':float(np.quantile(radial[mid],.95)),
            'rim_max_displacement_m':float(np.linalg.norm(q[self.rim]-self.v[self.rim],axis=1).max()),
            'pin_max_error_m':float(np.linalg.norm(q[self.pins]-self.v[self.pins],axis=1).max()),
            'min_bag_z_m':float(q[:,2].min()),'frame_max_translation_m':float(np.linalg.norm(body[:,:3],axis=1).max()),
            'bundle_centers':[allq[a:b].mean(0).tolist() for a,b in self.load_ranges]}
        return out

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--filled',action='store_true');p.add_argument('--seconds',type=float,default=3);args=p.parse_args()
    start=time.monotonic();sim=DeformableHamper(filled=args.filled)
    records=[]
    for k in range(round(args.seconds*60)):
        sim.step()
        if k%30==29:
            m=sim.metrics();records.append(m);print(json.dumps(m),flush=True)
            if not m['finite'] or m['max_speed_m_s']>50 or m['max_strain_ratio']>2:raise RuntimeError('Unstable simulation')
    tag='filled' if args.filled else 'empty'
    np.savez_compressed(ROOT/f'deformable_{tag}_state.npz',vertices=sim.a.particle_q.numpy(),body_q=sim.a.body_q.numpy())
    (ROOT/f'deformable_{tag}_test.json').write_text(json.dumps({'elapsed_s':time.monotonic()-start,'samples':records},indent=2))
