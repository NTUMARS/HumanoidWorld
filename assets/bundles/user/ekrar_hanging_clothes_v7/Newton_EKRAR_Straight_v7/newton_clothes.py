"""Load the standalone USD garments into Newton VBD and deform every Gaussian."""
import os,tempfile,json
from pathlib import Path
RUNTIME=Path(os.environ.get('CLOTH_RUNTIME_DIR',str(Path.home()/'AppData/Local/Temp/newton-scanned-clothes')))
RUNTIME.mkdir(parents=True,exist_ok=True)
os.environ['TMP']=str(RUNTIME);os.environ['TEMP']=str(RUNTIME);tempfile.tempdir=str(RUNTIME)
os.environ['WARP_CACHE_PATH']=str(RUNTIME/'warp_cache');os.environ['PXR_WORK_THREAD_LIMIT']='1'
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree
from pxr import Usd,UsdGeom
import newton,warp as wp
from newton.solvers import SolverVBD

ROOT=Path(__file__).resolve().parent
NAMES=['BlackLinen','GreenLinen']

@wp.kernel
def damp_air(vel:wp.array(dtype=wp.vec3),factor:float):
    i=wp.tid();vel[i]=vel[i]*factor

def frames(v,f):
    v=np.asarray(v,dtype=np.float64)
    tri=v[f];a=tri[:,1]-tri[:,0];b=tri[:,2]-tri[:,0];n=np.cross(a,b)
    n/=np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-12)
    return np.stack([a,b,n],axis=2)

class Garment:
    def __init__(self,path,offset,config_override=None,yaw=0.,tilt=0.):
        self.name=Path(path).stem
        stage=Usd.Stage.Open(str(path));root=stage.GetDefaultPrim()
        self.cfg=json.loads(root.GetAttribute('cloth:physicsConfigJSON').Get())
        if config_override:self.cfg.update(config_override)
        self.origin=np.asarray(root.GetAttribute('cloth:sourceOrigin').Get())
        g=stage.GetPrimAtPath('/Garment/ScanFrame/Gaussians')
        self.raw=np.asarray(g.GetAttribute('source:rawFloat32Records').Get(),np.float32).reshape(-1,17).copy()
        self.gaussian=newton.Gaussian.create_from_usd(g,min_response=.001)
        self.ids=np.asarray(g.GetAttribute('cloth:bindingTriangles').Get(),np.int32)
        self.local=np.asarray(g.GetAttribute('cloth:bindingLocalCoordinates').Get(),np.float32)
        mesh=UsdGeom.Mesh(stage.GetPrimAtPath('/Garment/SimulationMesh'))
        self.v=np.asarray(mesh.GetPointsAttr().Get(),np.float32).copy()
        self.f=np.asarray(mesh.GetFaceVertexIndicesAttr().Get(),np.int32).reshape(-1,3).copy()
        self.pins=np.asarray(mesh.GetPrim().GetAttribute('cloth:pinnedVertices').Get(),np.int32)
        self.offset=np.asarray(offset,np.float32)
        self.rotation=(Rotation.from_euler('z',yaw).as_matrix()@Rotation.from_euler('x',tilt).as_matrix()).astype(np.float32)
        local_vertices=self.v.copy()
        binding_attr=g.GetAttribute('cloth:gaussianRestMeshPoints')
        binding_vertices=np.asarray(binding_attr.Get(),np.float32).copy() if binding_attr.HasAuthoredValue() else local_vertices
        self.v=self.v@self.rotation.T+self.offset
        self.binding_v=binding_vertices@self.rotation.T+self.offset
        bend_attr=root.GetAttribute('cloth:topBendingReferencePoints')
        self.bending_reference=np.asarray(bend_attr.Get(),np.float32)@self.rotation.T+self.offset if bend_attr.HasAuthoredValue() else self.v.copy()
        arch_attr=root.GetAttribute('cloth:archFaceIndices')
        self.arch_faces=np.asarray(arch_attr.Get(),np.int32).reshape(-1,3) if arch_attr.HasAuthoredValue() else np.empty((0,3),np.int32)
        center_attr=root.GetAttribute('cloth:branchCenter')
        self.branch_center=np.asarray(center_attr.Get(),np.float32)@self.rotation.T+self.offset if center_attr.HasAuthoredValue() else None
        rim_attr=root.GetAttribute('cloth:necklineVertices')
        self.neckline=np.asarray(rim_attr.Get(),np.int32) if rim_attr.HasAuthoredValue() else self.pins
        self.rest_basis=frames(self.v,self.f)
        self.inv_basis=np.linalg.inv(self.rest_basis)
        rot=Rotation.from_quat(self.raw[:,[14,15,16,13]]).as_matrix()
        display_scale=g.GetAttribute('cloth:displayScaleMultipliers')
        scale_multiplier=np.asarray(display_scale.Get()) if display_scale.HasAuthoredValue() else np.ones((len(self.raw),3))
        scaled=rot*(np.exp(self.raw[:,10:13])*scale_multiplier)[:,None,:]
        self.cov0=(self.rotation@(scaled@scaled.transpose(0,2,1))@self.rotation.T).astype(np.float32)
        self.source_rgb=np.clip(.5+.28209479177387814*self.raw[:,6:9],0,1)
        self.rgb=np.clip(.5+.28209479177387814*np.asarray(g.GetAttribute('radiance:sphericalHarmonicsCoefficients').Get()),0,1)
        self.arch_color=np.quantile(self.rgb,.35,axis=0)*.85
        self.source_alpha=(1/(1+np.exp(-self.raw[:,9])))[:,None]
        display_alpha=g.GetAttribute('cloth:displayOpacity')
        self.alpha=np.asarray(display_alpha.Get(),np.float32)[:,None] if display_alpha.HasAuthoredValue() else self.source_alpha.copy()
        tri=self.v[self.f];self.area=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1).sum()/2
        self.edges=np.unique(np.sort(self.f[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1),axis=0)
        self.rest_lengths=np.linalg.norm(self.v[self.edges[:,0]]-self.v[self.edges[:,1]],axis=1)
        self.positions0=(self.raw[:,:3]-self.origin)@self.rotation.T+self.offset
        # The user requests global soft deformation while preserving the scanned folded shape.
        # Cross-sections share one motion; no independent triangle or Gaussian fragments.
        self.section_z=np.asarray(g.GetAttribute('cloth:sectionHeights').Get())
        self.section_sigma=float(g.GetAttribute('cloth:sectionBlendWidthM').Get())
        fitattr=g.GetAttribute('cloth:fitVertexCount')
        self.fit_vertex_count=int(fitattr.Get()) if fitattr.HasAuthoredValue() else len(self.v)
        vw=np.exp(-.5*((binding_vertices[None,:,2]-self.section_z[:,None])/self.section_sigma)**2)
        vw[:,self.fit_vertex_count:]=0
        vw/=vw.sum(1,keepdims=True);self.section_vertex_weights=vw
        self.section_rest_centers=vw@self.binding_v
        self.section_rest_relative=self.binding_v[None]-self.section_rest_centers[:,None]
        rest_cov=np.einsum('sn,sni,snj->sij',vw,self.section_rest_relative,self.section_rest_relative)
        self.section_rest_cov=rest_cov
        self.section_regularizer=float(self.cfg.get('section_affine_regularization_m2',.000025))
        self.section_inv_cov=np.linalg.inv(rest_cov+np.eye(3)*self.section_regularizer)
        gw=np.exp(-.5*((self.raw[:,2,None]-self.origin[2]-self.section_z[None])/self.section_sigma)**2)
        gw/=gw.sum(1,keepdims=True);self.section_gaussian_weights=gw
        self.collar_binding=None
        self.fold_binding=None
        if self.cfg.get('neckline_local_surface_binding'):
            from collar_binding import CollarBinding
            self.collar_binding=CollarBinding(binding_vertices,self.raw[:,:3]-self.origin,self.rotation,self.offset)
        if self.cfg.get('native_fold_binding'):
            from fold_binding import FoldBinding
            self.fold_binding=FoldBinding(self)

    def deform(self,v):
        if np.array_equal(v,self.binding_v):return self.positions0.astype(np.float32),self.cov0.copy()
        centers=self.section_vertex_weights@v
        rel=v[None]-centers[:,None]
        h=np.einsum('sn,sni,snj->sij',self.section_vertex_weights,self.section_rest_relative,rel)
        u,_,vh=np.linalg.svd(h)
        r=vh.transpose(0,2,1)@u.transpose(0,2,1)
        bad=np.linalg.det(r)<0
        vh[bad,-1,:]*=-1;r=vh.transpose(0,2,1)@u.transpose(0,2,1)
        affine=float(self.cfg.get('section_affine_blend',0.))
        if affine:
            a=(h.transpose(0,2,1)+self.section_regularizer*r)@self.section_inv_cov
            u,s,vh=np.linalg.svd(a)
            # Regularized continuum fit allows the cross-section to flatten on contact.
            # Limits keep underconstrained surface regions from inverting or exploding.
            s=np.clip(s,.30,1.65)
            a=(u*s[:,None,:])@vh
            r=r*(1-affine)+a*affine
        w=self.section_gaussian_weights
        rel=self.positions0[:,None]-self.section_rest_centers[None]
        transported=np.einsum('sij,nsj->nsi',r,rel)+centers[None]
        p=np.einsum('ns,nsi->ni',w,transported)
        blended=np.einsum('ns,sij->nij',w,r)
        if affine:a=blended
        else:
            u,_,vh=np.linalg.svd(blended);a=u@vh
            bad=np.linalg.det(a)<0;u[bad,:,-1]*=-1;a=u@vh
        cov=a@self.cov0@a.transpose(0,2,1)
        if self.collar_binding is not None:p,cov=self.collar_binding.deform(v,self.cov0,p,cov)
        if self.fold_binding is not None:p,cov=self.fold_binding.deform(v,p,cov)
        return p.astype(np.float32),cov.astype(np.float32)

class ClothesSimulation:
    def __init__(self,pinned=True,device='cuda:0',config_override=None,scene=None):
        self.garments=scene.make_garments(config_override) if scene else [Garment(ROOT/n/(n+'.usd'),(x,0,.25),config_override) for n,x in zip(NAMES,[-.32,.32])]
        cfg=self.garments[0].cfg;self.cfg=cfg;self.dt=1/(60*cfg['substeps_per_60hz_frame']);self.time=0.
        builder=newton.ModelBuilder(up_axis=newton.Axis.Z,gravity=(0,0,-9.81))
        allpins=[];cursor=0
        for name,g in zip(NAMES,self.garments):
            g.start=cursor;g.end=cursor+len(g.v);cursor=g.end
            edge_start=len(builder.edge_indices)
            builder.add_cloth_mesh(pos=wp.vec3(),rot=wp.quat_identity(),scale=1.,vel=wp.vec3(),
                vertices=g.v.tolist(),indices=g.f.ravel().tolist(),density=cfg['mass_kg']/g.area,
                tri_ke=cfg['tri_ke'],tri_ka=cfg['tri_ka'],tri_kd=cfg['tri_kd'],
                edge_ke=cfg['edge_ke'],edge_kd=cfg['edge_kd'],particle_radius=cfg['particle_radius_m'],label=name)
            # Reinforce only the gathered upper fold, fading smoothly into the body.
            local_z=((g.binding_v-g.offset)@g.rotation)[:,2]
            if cfg.get('neckline_membrane_multiplier',1.)>1:
                depth=local_z.max()-local_z[g.f].mean(1)
                # Keep the previously validated membrane response. Extending
                # this reinforcement down the body stores an outward pull at
                # the short peg. Only bending gets the graded user adjustment.
                weight=(depth<.035).astype(float)
                for i in np.flatnonzero(weight>0):
                    t=len(builder.tri_materials)-len(g.f)+int(i)
                    ke,ka,kd,drag,lift=builder.tri_materials[t]
                    factor=1+(cfg['neckline_membrane_multiplier']-1)*weight[i]
                    builder.tri_materials[t]=(ke*factor,ka*factor,kd,drag,lift)
            if cfg.get('top_bending_multiplier',1.)>1:
                for edge_id in range(edge_start,len(builder.edge_indices)):
                    edge=np.asarray(builder.edge_indices[edge_id])[-2:]-g.start
                    depth=local_z.max()-local_z[edge].mean()
                    t=np.clip((depth-.025)/.075,0,1);weight=1-t*t*(3-2*t)
                    ke,kd=builder.edge_bending_properties[edge_id]
                    builder.edge_bending_properties[edge_id]=(ke*(1+(cfg['top_bending_multiplier']-1)*weight),kd*(1+2*weight))
                    if cfg.get('top_bending_rest_from_reference') and weight>0:
                        indices=np.asarray(builder.edge_indices[edge_id])-g.start
                        if np.all(indices>=0):
                            x1,x2,x3,x4=g.bending_reference[indices].astype(float)
                            n1=np.cross(x3-x1,x4-x1);n1/=np.linalg.norm(n1)
                            n2=np.cross(x4-x2,x3-x2);n2/=np.linalg.norm(n2)
                            direction=x4-x3;direction/=np.linalg.norm(direction)
                            rest=np.arctan2(np.dot(np.cross(n1,n2),direction),np.clip(np.dot(n1,n2),-1,1))
                            old_rest=builder.edge_rest_angle[edge_id]
                            builder.edge_rest_angle[edge_id]=old_rest+weight*np.angle(np.exp(1j*(rest-old_rest)))
            if len(g.arch_faces):
                # A folded fabric band carries load in its membrane and stays soft in bending.
                # Avoid compression springs: their indefinite Hessian can inject energy when folded.
                factor=cfg.get('arch_membrane_multiplier',1.)
                for t in range(len(builder.tri_materials)-len(g.arch_faces),len(builder.tri_materials)):
                    ke,ka,kd,drag,lift=builder.tri_materials[t]
                    builder.tri_materials[t]=(ke*factor,ka*factor,kd,drag,lift)
            allpins.extend(g.pins+g.start)
        # Retain the scan's folded rest shape, as requested, while allowing elastic bending.
        ground=builder.default_shape_cfg.copy();ground.mu=cfg['friction'];ground.ke=cfg['contact_stiffness'];ground.kd=cfg['contact_damping']
        builder.add_ground_plane(cfg=ground)
        self.support_shapes=[]
        if scene:
            self.support_shapes=scene.add_to_builder(builder,ground)
        elif cfg.get('hanging_support'):
            for name,g in zip(NAMES,self.garments):
                support=ground.copy();support.mu=.65
                pos=g.branch_center.copy();pos[1]+=.045
                shape=builder.add_shape_capsule(-1,xform=wp.transform(wp.vec3(*pos.tolist()),wp.quat_from_axis_angle(wp.vec3(1,0,0),np.pi/2)),
                    radius=cfg['branch_radius_m'],half_height=.12,cfg=support,label=name+'_ReferenceBranch')
                self.support_shapes.append(shape)
        builder.color(include_bending=True)
        self.model=builder.finalize(device=device)
        self.model.soft_contact_ke=cfg['contact_stiffness'];self.model.soft_contact_kd=cfg['contact_damping'];self.model.soft_contact_mu=cfg['friction']
        self.model.soft_contact_margin=.008
        self.pins=np.array(allpins,np.int32);self.flags_active=self.model.particle_flags.numpy().copy()
        self.shape_flags_active=self.model.shape_flags.numpy().copy()
        self.set_pinned(pinned)
        self.solver=SolverVBD(self.model,iterations=cfg['solver_iterations'],particle_enable_self_contact=True,
            friction_epsilon=cfg.get('friction_velocity_regularization_m_s',.01),
            particle_self_contact_margin=cfg['self_contact_margin_m'],particle_self_contact_gap=cfg['self_contact_gap_m'],
            **({'rigid_compliant_alm':True,'rigid_body_particle_contact_buffer_size':4096} if scene else {}))
        self.a=self.model.state();self.b=self.model.state();self.control=self.model.control()
        self.pipeline=newton.CollisionPipeline(self.model,enable_rigid_soft_full_surface_contact=bool(scene));self.contacts=self.pipeline.contacts()
        self.initial=self.a.particle_q.numpy().copy()
        self.initial_body=self.a.body_q.numpy().copy() if self.model.body_count else None
        self.graph=None
        if wp.get_device(device).is_cuda:
            with wp.ScopedCapture(device=device) as capture:
                self._advance()
            self.graph=capture.graph

    def set_pinned(self,value):
        flags=self.flags_active.copy()
        if self.support_shapes:
            shapes=self.shape_flags_active.copy()
            if not value:shapes[self.support_shapes]&=~int(newton.ShapeFlags.COLLIDE_PARTICLES)
            self.model.shape_flags.assign(shapes)
        elif value:flags[self.pins]&=~int(newton.ParticleFlags.ACTIVE)
        self.model.particle_flags.assign(flags);self.pinned=value

    def step(self,frames_count=1):
        for _ in range(frames_count):
            if self.graph:wp.capture_launch(self.graph)
            else:self._advance()
            self.time+=1/60

    def _advance(self):
        for _ in range(self.cfg['substeps_per_60hz_frame']):
            self.a.clear_forces();self.pipeline.collide(self.a,self.contacts)
            self.solver.step(self.a,self.b,self.control,self.contacts,self.dt)
            self.a,self.b=self.b,self.a
            if self.cfg.get('air_drag_rate_per_s',0):
                wp.launch(damp_air,dim=self.model.particle_count,inputs=[self.a.particle_qd,float(np.exp(-self.cfg['air_drag_rate_per_s']*self.dt))],device=self.model.device)

    def reset(self):
        self.a.particle_q.assign(self.initial);self.b.particle_q.assign(self.initial)
        self.a.particle_qd.zero_();self.b.particle_qd.zero_();self.time=0.;self.set_pinned(True)
        if self.initial_body is not None:
            self.a.body_q.assign(self.initial_body);self.b.body_q.assign(self.initial_body)
            self.a.body_qd.zero_();self.b.body_qd.zero_()
        self.solver.reset(self.a,flags=0)
        self.pipeline.reset_contact_matching()
        self.solver.rebuild_bvh(self.a)

    def kick(self):
        vel=self.a.particle_qd.numpy();vel[:,0]+=.25;vel[:,1]+=.10
        if self.pinned:vel[self.pins]=0
        self.a.particle_qd.assign(vel)

    def metrics(self):
        q=self.a.particle_q.numpy();vel=self.a.particle_qd.numpy();result={}
        for name,g in zip(NAMES,self.garments):
            v=q[g.start:g.end];ratio=np.linalg.norm(v[g.edges[:,0]]-v[g.edges[:,1]],axis=1)/g.rest_lengths
            result[name]={'min_z_m':float(v[:,2].min()),'max_edge_stretch_ratio':float(ratio.max()),
                'p99_edge_stretch_ratio':float(np.quantile(ratio,.99)),
                'max_speed_m_s':float(np.linalg.norm(vel[g.start:g.end],axis=1).max()),
                'mean_z_m':float(v[:,2].mean()),'finite':bool(np.isfinite(v).all() and np.isfinite(vel).all())}
        return result
