"""Newton reduced-coordinate pedal/lid linkage with exact 20:85 coupling."""
from pathlib import Path
import json,math
import numpy as np
import warp as wp
import newton

def row_rotation(axis,angle):
    axis=np.asarray(axis,dtype=float);axis/=np.linalg.norm(axis)
    x,y,z=axis;c=math.cos(angle);s=math.sin(angle)
    cross=np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
    return (c*np.eye(3)+(1-c)*np.outer(axis,axis)+s*cross).T

class BinDynamics:
    def __init__(self,stage):
        from pxr import UsdGeom
        self.config=json.loads((Path(__file__).parent/'asset/kinematics.json').read_text())
        self.reference=json.loads((Path(__file__).parent/'interaction_parameters.json').read_text())
        root=stage.GetPrimAtPath('/World/PedalBin')
        self.root=np.array(UsdGeom.Xformable(root).ComputeLocalToWorldTransform(0.))
        self.limit=math.radians(self.config['pedal_limit_deg'])
        self.ratio=self.config['lid_limit_deg']/self.config['pedal_limit_deg']
        self.parts={key:self.config[key] for key in ['pedal','lid']}
        self.q=0.;self.qd=0.;self.drag=None;self.accumulator=0.;self.hand_force=0.
        self.hand_target=None;self.last_torque=0.;self.dt=1/240
        effective=0.
        for key,part in self.parts.items():
            mass=self.reference[key+'_mass_kg'];axis=np.array(part['axis_positive'])
            arm=np.array(part['center_of_mass_m'])-np.array(part['pivot_m'])
            inertia=np.array(part['inertia_per_kg_m2'])*mass
            I=float(axis@inertia@axis+mass*(arm@arm-(arm@axis)**2))
            effective+=I*(self.ratio**2 if key=='lid' else 1.)
        self.effective_inertia=max(effective,.005)
        pivot=self.pivot_world('pedal');axis=np.array(self.parts['pedal']['axis_positive'])@self.root[:3,:3]
        builder=newton.ModelBuilder(gravity=(0.,0.,0.))
        link=builder.add_link(xform=wp.transform(wp.vec3(*pivot),wp.quat_identity()),
            com=wp.vec3(0.,0.,0.),mass=self.reference['pedal_mass_kg']+self.reference['lid_mass_kg'],
            inertia=wp.mat33(*(np.eye(3)*self.effective_inertia).ravel()),lock_inertia=True,label='pedal_bin_linkage')
        joint=builder.add_joint_revolute(parent=-1,child=link,
            parent_xform=wp.transform(wp.vec3(*pivot),wp.quat_identity()),child_xform=wp.transform_identity(),
            axis=wp.vec3(*axis),target_ke=0.,target_kd=0.,damping=0.,armature=0.,
            limit_lower=0.,limit_upper=self.limit,limit_ke=8000.,limit_kd=35.,label='measured_bin_pedal_axis')
        builder.add_articulation([joint],label='exact_20_to_85_pedal_lid_linkage')
        self.model=builder.finalize(device='cpu');self.state=self.model.state();self.next_state=self.model.state()
        self.control=self.model.control();self.contacts=self.model.contacts()
        self.solver=newton.solvers.SolverFeatherstone(self.model,angular_damping=0.)
        newton.eval_fk(self.model,self.state.joint_q,self.state.joint_qd,self.state)
        self.pick_mesh=np.load(Path(__file__).parent/'asset/picking.npz')
        print('NEWTON_BIN_LINKAGE',json.dumps(dict(pedal_limit_deg=self.config['pedal_limit_deg'],
            lid_limit_deg=self.config['lid_limit_deg'],ratio=self.ratio,
            effective_inertia_kgm2=self.effective_inertia,axes_from='assembled STEP',parameters_measured=False)),flush=True)

    def angle(self,key):return self.q*(self.ratio if key=='lid' else 1.)
    def pivot_world(self,key):return (np.r_[self.parts[key]['pivot_m'],1.]@self.root)[:3]
    def matrix(self,key):
        m=np.eye(4);m[:3,:3]=row_rotation(self.parts[key]['axis_positive'],self.angle(key));m[3,:3]=self.parts[key]['pivot_m']
        return m
    def world_matrix(self,key):return self.matrix(key)@self.root

    def pick(self,origin,direction):
        """Pick the actual exposed pedal triangles; reject occlusion by body."""
        def triangles(vertices,faces,matrix):
            inverse=np.linalg.inv(matrix)
            start=(np.r_[origin,1.]@inverse)[:3];ray=direction@inverse[:3,:3]
            tri=vertices[faces];e1=tri[:,1]-tri[:,0];e2=tri[:,2]-tri[:,0]
            h=np.cross(ray,e2);det=np.sum(e1*h,axis=1)
            valid=abs(det)>1e-10;inv=np.divide(1.,det,out=np.zeros_like(det),where=valid)
            s=start-tri[:,0];u=inv*np.sum(s*h,axis=1);v=inv*np.sum(np.cross(s,e1)*ray,axis=1)
            t=inv*np.sum(e2*np.cross(s,e1),axis=1)
            valid&=(u>=0)&(v>=0)&(u+v<=1)&(t>1e-5)
            return float(t[valid].min()) if valid.any() else math.inf
        distance=triangles(self.pick_mesh['pedal_vertices'],self.pick_mesh['pedal_faces'],self.world_matrix('pedal'))
        if not math.isfinite(distance):return None
        body=self.pick_mesh['body_vertices'];inverse=np.linalg.inv(self.root)
        start=(np.r_[origin,1.]@inverse)[:3];ray=direction@inverse[:3,:3]
        lower=body.min(0);upper=body.max(0);t0=0.;t1=math.inf
        for axis in range(3):
            if abs(ray[axis])<1e-10:
                if not lower[axis]<=start[axis]<=upper[axis]:t1=-1.;break
            else:
                a,b=(lower[axis]-start[axis])/ray[axis],(upper[axis]-start[axis])/ray[axis]
                t0=max(t0,min(a,b));t1=min(t1,max(a,b))
        body_distance=triangles(body,self.pick_mesh['body_faces'],self.root) if t1>=t0 and t0<distance-.001 else math.inf
        if body_distance<distance-.001:return None
        point=origin+distance*direction
        local=(np.r_[point,1.]@np.linalg.inv(self.world_matrix('pedal')))[:3]
        radius=np.linalg.norm(np.cross(local,self.parts['pedal']['axis_positive']))
        return dict(distance=distance,local_point=local.tolist(),radius=max(.025,float(radius)))

    def start_drag(self,hit):
        self.hand_target=None;self.drag=dict(target=self.q,radius=hit['radius'],local_point=hit['local_point'])
    def stop_drag(self):self.drag=None
    def set_drag_target(self,target):
        if self.drag is not None:self.drag['target']=float(np.clip(target,0.,self.limit))
    def trajectory(self,local_point,angles):
        return np.array([(np.r_[np.asarray(local_point)@row_rotation(self.parts['pedal']['axis_positive'],q)+self.parts['pedal']['pivot_m'],1.]@self.root)[:3] for q in angles])

    def advance(self,elapsed):
        self.accumulator+=min(max(float(elapsed),0.),.12)
        while self.accumulator>=self.dt:
            gravity=0.
            for key,part in self.parts.items():
                ratio=self.ratio if key=='lid' else 1.
                arm=(np.array(part['center_of_mass_m'])-part['pivot_m'])@row_rotation(part['axis_positive'],self.q*ratio)@self.root[:3,:3]
                axis=np.array(part['axis_positive'])@self.root[:3,:3]
                gravity+=self.reference[key+'_mass_kg']*np.dot(np.cross(axis,arm),[0.,0.,-9.81])*ratio
            return_torque=gravity-self.reference['return_spring_Nm_rad']*self.q-self.reference['return_preload_Nm']
            speed=self.limit/self.reference['soft_close_seconds']
            damper=max(.05,-return_torque)/speed
            damping=damper if self.qd<=0 and self.drag is None else self.reference['opening_damping_Nms_rad']
            torque=return_torque-damping*self.qd;self.hand_force=0.
            target=self.drag['target'] if self.drag is not None else self.hand_target
            if target is not None:
                radius=self.drag['radius'] if self.drag else self.reference['default_pedal_lever_m']
                hand=self.reference['mouse_hand']
                self.hand_force=float(np.clip(hand['stiffness_N_m']*radius*(target-self.q)-
                    hand['damping_Ns_m']*radius*self.qd-return_torque/radius,
                    -hand['maximum_force_N'],hand['maximum_force_N']))
                torque+=self.hand_force*radius
            self.state.clear_forces();self.control.joint_f.assign(np.array([torque],np.float32))
            self.solver.step(self.state,self.next_state,self.control,self.contacts,self.dt)
            self.state,self.next_state=self.next_state,self.state
            self.q=float(self.state.joint_q.numpy()[0]);self.qd=float(self.state.joint_qd.numpy()[0])
            if self.q<0 or self.q>self.limit:
                self.q=float(np.clip(self.q,0.,self.limit))
                self.qd=max(0.,self.qd) if self.q==0 else min(0.,self.qd)
                self.state.joint_q.assign(np.array([self.q],np.float32));self.state.joint_qd.assign(np.array([self.qd],np.float32))
                newton.eval_fk(self.model,self.state.joint_q,self.state.joint_qd,self.state)
            if not math.isfinite(self.q) or not math.isfinite(self.qd):raise RuntimeError('Non-finite pedal linkage state')
            self.last_torque=torque;self.accumulator-=self.dt
