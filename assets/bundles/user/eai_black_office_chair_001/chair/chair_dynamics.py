"""Unactuated twin-wheel caster chair with Newton/MuJoCo contact dynamics."""
from pathlib import Path
import json,math
import numpy as np
import warp as wp
import newton
from collision_geometry import wheel_contacts, floor_contact

HERE=Path(__file__).resolve().parent;OUT=HERE/'motion'
def row_matrix(transform):
    t=np.asarray(transform,dtype=float);x,y,z,w=t[3:7]
    m=np.eye(4);m[:3,:3]=np.array([[1-2*y*y-2*z*z,2*x*y-2*z*w,2*x*z+2*y*w],
        [2*x*y+2*z*w,1-2*x*x-2*z*z,2*y*z-2*x*w],
        [2*x*z-2*y*w,2*y*z+2*x*w,1-2*x*x-2*y*y]]).T;m[3,:3]=t[:3];return m

class ChairDynamics:
    def __init__(self,stage,device='cpu'):
        from pxr import UsdGeom
        self.rig=json.loads((OUT/'rig.json').read_text());self.params=json.loads((OUT/'parameters.json').read_text())
        self.root=np.array(UsdGeom.Xformable(stage.GetPrimAtPath('/World/ChairReview')).ComputeLocalToWorldTransform(0.))
        self.inverse_root=np.linalg.inv(self.root);self.device=device;self.dt=self.params['dt']
        self.drag=None;self.accumulator=0.;self.hand_force=np.zeros(3);self.clock=0.
        self.pick_mesh=np.load(OUT/'picking.npz');self.pick_groups=self.rig['groups']
        placement=json.loads((HERE/'photo_finish/floor_placement.json').read_text())
        n,point=floor_contact(placement)
        # Scan Z was never calibrated to a plumb line. Treat the observed lab
        # floor as level and infer gravity from its fitted normal, rather than
        # interpreting a small registration tilt as a real downhill slope.
        self.gravity=-9.81*n if self.params.get('gravity_world_m_s2') is None else np.asarray(self.params['gravity_world_m_s2'],dtype=float)
        builder=newton.ModelBuilder(gravity=tuple(self.gravity));newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
        root_quat=wp.quat_from_matrix(wp.mat33(*self.root[:3,:3].T.ravel()))
        self.body={};self.parents={};self.joints={};self.com={}
        def body(key,origin,mass,com,inertia,parent=None):
            world=(np.r_[origin,1.]@self.root)[:3]
            b=builder.add_link(xform=wp.transform(wp.vec3(*world),root_quat),com=wp.vec3(*com),mass=mass,
                inertia=wp.mat33(*np.asarray(inertia).ravel()),lock_inertia=True,label=key.replace('/','_'))
            self.body[key]=b;self.parents[key]=parent;self.com[key]=np.asarray(com);return b
        def hinge(key,parent,pivot,axis,friction,damping):
            j=builder.add_joint_revolute(parent=self.body[parent],child=self.body[key],
                parent_xform=wp.transform(wp.vec3(*pivot),wp.quat_identity()),child_xform=wp.transform_identity(),
                axis=wp.vec3(*axis),target_ke=0.,target_kd=0.,friction=friction,damping=damping,
                armature=1e-6,label=key.replace('/','_')+'_joint')
            self.joints[key]=j;return j
        par=self.params
        base=body('Base',[0,0,0],par['base_mass_kg'],[0,0,.14],np.diag([.10,.10,.18]))
        free=builder.add_joint_free(base,label='chair_free_base');all_joints=[free]
        seat_p=np.array(self.rig['seat_pivot'])
        body('SeatPivot',seat_p,par['seat_mass_kg'],np.array([0,.015,.53])-seat_p,np.diag([.45,.38,.27]),'Base')
        all_joints.append(hinge('SeatPivot','Base',seat_p,[0,0,1],par['seat_swivel_friction_Nm'],par['seat_swivel_damping_Nms_rad']))
        contact_cfg=newton.ModelBuilder.ShapeConfig(density=0.,mu=par['slide_mu'],mu_rolling=par['rolling_length_m'],
            mu_torsional=par['torsional_length_m'],ke=par['contact_ke'],kd=par['contact_kd'],margin=.00005,gap=.002)
        contact_shapes={shape['key']:shape for shape in wheel_contacts(self.rig)}
        for caster in self.rig['casters']:
            i=caster['index'];key=f'Caster_{i}';pivot=np.array(caster['pivot']);center=np.array(caster['center'])
            axle=np.asarray(caster['axle']);axle/=np.linalg.norm(axle);r=caster['radius'];width=caster['width']
            body(key,pivot,par['fork_mass_kg'],center-pivot+[0,0,r*.75],np.eye(3)*.00004,'Base')
            all_joints.append(hinge(key,'Base',pivot,[0,0,1],par['swivel_friction_Nm'],par['swivel_damping_Nms_rad']))
            for wheel in caster['wheels']:
                k=wheel['key'];shape=contact_shapes[k];c=np.array(wheel['center']);m=par['wheel_mass_kg'];half=shape['half_width']
                axial=.5*m*r*r;other=m*(3*r*r+(half*2)**2)/12
                inertia=np.eye(3)*other+(axial-other)*np.outer(axle,axle)
                b=body(k,c,m,[0,0,0],inertia,key)
                all_joints.append(hinge(k,key,c-pivot,axle,par['wheel_bearing_friction_Nm'],par['wheel_bearing_damping_Nms_rad']))
                cylinder_q=wp.quat_between_vectors(wp.vec3(0,0,1),wp.vec3(*axle))
                builder.add_shape_cylinder(b,xform=wp.transform(wp.vec3(0,0,0),cylinder_q),radius=r,half_height=half,
                    cfg=contact_cfg,label=shape['label'],custom_attributes={'mujoco:condim':6})
        builder.add_articulation(all_joints,label='chair_5_passive_twin_wheel_casters')
        collision_path=OUT/'full_collisions.json'
        self.full_collisions=json.loads(collision_path.read_text()) if collision_path.exists() else None
        self.collision_meshes=[]
        if self.full_collisions:
            body_cfg=newton.ModelBuilder.ShapeConfig(density=0.,mu=par['slide_mu'],mu_rolling=0.,
                mu_torsional=par['torsional_length_m'],ke=par['contact_ke'],kd=par['contact_kd'],margin=.00005,gap=.002)
            for part in self.full_collisions['pieces']:
                mesh=newton.Mesh(np.asarray(part['vertices'],np.float32),np.asarray(part['faces'],np.int32).ravel(),
                    compute_inertia=False,maxhullvert=len(part['vertices']))
                self.collision_meshes.append(mesh)
                builder.add_shape_convex_hull(self.body[part['key']],mesh=mesh,cfg=body_cfg,
                    label='chair_'+part['name'],custom_attributes={'mujoco:condim':3})
        # Compound parts intentionally overlap within the chair assembly.
        # Suppress its own internal shape pairs; every part still contacts
        # the floor and can contact separately added external bodies.
        n_chair_shapes=builder.shape_count
        for i in range(n_chair_shapes):
            for j in range(i):builder.shape_collision_filter_pairs.append((j,i))
        builder.add_shape_plane(plane=(*n,-float(n@point)),cfg=contact_cfg,label='B3_scan_fitted_floor',custom_attributes={'mujoco:condim':6})
        self.floor_normal=n;self.floor_point=point
        self.model=builder.finalize(device=device);self.state=self.model.state();self.next_state=self.model.state()
        self.control=self.model.control();self.contacts=self.model.contacts()
        self.solver=newton.solvers.SolverMuJoCo(self.model,use_mujoco_cpu=(str(device)=='cpu'),use_mujoco_contacts=True,
            iterations=60,ls_iterations=12,cone='elliptic',impratio=10.,integrator='implicitfast',nconmax=256,njmax=2048)
        newton.eval_fk(self.model,self.state.joint_q,self.state.joint_qd,self.state)
        self.initial_q=self.state.joint_q.numpy().copy()
        self.refresh()
        print('CHAIR_PASSIVE_CASTER_DYNAMICS',json.dumps(dict(device=str(device),bodies=len(self.body),
            casters=5,independent_wheel_axles=10,contact_dim=6,rolling_length_m=par['rolling_length_m'],
            reference_mass_kg=float(sum(self.model.body_mass.numpy())),measured=False)),flush=True)
        print('CHAIR_COLLISION_SHAPES',json.dumps(dict(chair_shapes=n_chair_shapes,
            convex_mesh_triangles=self.full_collisions['mesh_triangles'] if self.full_collisions else 0,
            total_budget_with_floor=self.full_collisions['with_floor_equivalent_triangles'] if self.full_collisions else None)),flush=True)

    def refresh(self):
        self.transforms=self.state.body_q.numpy();self.velocities=self.state.body_qd.numpy()
        self.world={k:row_matrix(self.transforms[b]) for k,b in self.body.items()}
    def matrices(self):
        return {key:M@np.linalg.inv(self.world[self.parents[key]]) if self.parents[key] else M@self.inverse_root for key,M in self.world.items()}
    def pick(self,origin,direction):
        best=None
        for index,key in enumerate(self.pick_groups):
            vertices=self.pick_mesh[f'v{index}'];faces=self.pick_mesh[f'f{index}']
            if not len(faces):continue
            inv=np.linalg.inv(self.world[key]);start=(np.r_[origin,1.]@inv)[:3];ray=np.asarray(direction)@inv[:3,:3]
            # Cheap slab bounds before triangle intersection.
            with np.errstate(divide='ignore',invalid='ignore'):
                near=(vertices.min(0)-start)/ray;far=(vertices.max(0)-start)/ray
            if max(float(np.max(np.minimum(near,far))),0.)>float(np.min(np.maximum(near,far))):continue
            tri=vertices[faces];e1=tri[:,1]-tri[:,0];e2=tri[:,2]-tri[:,0]
            h=np.cross(ray,e2);det=np.einsum('ij,ij->i',e1,h);valid=abs(det)>1e-10
            inverse=np.divide(1.,det,out=np.zeros_like(det),where=valid);s=start-tri[:,0]
            u=inverse*np.einsum('ij,ij->i',s,h);cross=np.cross(s,e1)
            v=inverse*np.einsum('ij,j->i',cross,ray);t=inverse*np.einsum('ij,ij->i',e2,cross)
            valid&=(u>=0)&(v>=0)&(u+v<=1)&(t>0.)
            if valid.any():
                distance=float(t[valid].min())
                if best is None or distance<best['distance']:
                    point=np.asarray(origin)+distance*np.asarray(direction)
                    best=dict(key=key,distance=distance,local_point=(np.r_[point,1.]@inv)[:3].tolist(),target=point.tolist(),plane_z=float(point[2]))
        return best
    def start_drag(self,hit):
        self.drag=dict(hit);self.drag.setdefault('plane_point',list(hit['target']))
    def reset(self):
        self.drag=None;self.accumulator=0.;self.hand_force=np.zeros(3)
        self.state.joint_q.assign(self.initial_q)
        self.state.joint_qd.zero_();self.state.clear_forces()
        newton.eval_fk(self.model,self.state.joint_q,self.state.joint_qd,self.state)
        self.refresh()
    def stop_drag(self):self.drag=None
    def move_hand(self,origin,direction):
        if self.drag is None:return
        denominator=float(np.asarray(direction)@self.floor_normal)
        if abs(denominator)<1e-6:return
        t=float((np.asarray(self.drag['plane_point'])-origin)@self.floor_normal)/denominator
        if t>0:self.drag['target']=(np.asarray(origin)+t*np.asarray(direction)).tolist()
    def advance(self,elapsed):
        self.accumulator+=min(max(float(elapsed),0.),.12)
        while self.accumulator>=self.dt:
            self.state.clear_forces();self.hand_force=np.zeros(3)
            if self.drag:
                key=self.drag['key'];b=self.body[key];M=self.world[key]
                point=(np.r_[self.drag['local_point'],1.]@M)[:3]
                com=(np.r_[self.com[key],1.]@M)[:3];arm=point-com
                velocity=self.velocities[b,:3]+np.cross(self.velocities[b,3:],arm)
                force=self.params['hand_stiffness_N_m']*(np.asarray(self.drag['target'])-point)-self.params['hand_damping_Ns_m']*velocity
                force-=self.floor_normal*float(force@self.floor_normal)
                mag=np.linalg.norm(force);force*=min(1.,self.params['hand_maximum_force_N']/max(mag,1e-9))
                wrench=np.zeros((len(self.body),6),np.float32);wrench[b,:3]=force;wrench[b,3:]=np.cross(arm,force)
                self.state.body_f.assign(wrench);self.hand_force=force
            self.solver.step(self.state,self.next_state,self.control,self.contacts,self.dt)
            self.state,self.next_state=self.next_state,self.state;self.refresh();self.clock+=self.dt;self.accumulator-=self.dt
            if not np.all(np.isfinite(self.transforms)):raise RuntimeError('Non-finite chair state')
    def report(self):
        q=self.state.joint_q.numpy();angles={k:float(q[int(self.model.joint_q_start.numpy()[j])]) for k,j in self.joints.items()}
        return dict(time_s=self.clock,base_position_m=self.world['Base'][3,:3].tolist(),
            base_speed_m_s=float(np.linalg.norm(self.velocities[self.body['Base'],:3])),joint_angles_rad=angles,
            hand_force_N=self.hand_force.tolist(),dragging=self.drag is not None,device=str(self.device),
            gravity_m_s2=self.gravity.tolist(),parameters_measured=False,
            chair_collision_shapes=len(self.collision_meshes)+10,
            collision_budget_triangles=self.full_collisions['with_floor_equivalent_triangles'] if self.full_collisions else None,
            resistance={k:self.params[k] for k in ['slide_mu','rolling_length_m','torsional_length_m',
                'swivel_damping_Nms_rad','seat_swivel_friction_Nm','seat_swivel_damping_Nms_rad','wheel_bearing_damping_Nms_rad']})
