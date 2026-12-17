"""Opt-in flat-ground swing-leg reference offsets on native SONIC motor commands.

The planner's target sole height schedules a smooth extra lift. Canonical FK/IK
shortens the measured swing leg while retaining foot XY and orientation. Only
received motor position/velocity references change; native gains, feed-forward,
effort limits, balance feedback and physical model remain in force.
"""
import numpy as np
from scipy.spatial.transform import Rotation


class SwingClearance:
    def __init__(self, model, names, extra_m, *, reference_height_m=.06, ramp_s=.08):
        import mujoco
        if not np.isfinite([extra_m,reference_height_m,ramp_s]).all() or extra_m < 0 or reference_height_m <= 0 or ramp_s <= 0:
            raise ValueError('Invalid swing clearance configuration')
        self.model, self.data = model, mujoco.MjData(model)
        self.names = list(names)
        self.extra_m, self.reference_height_m, self.ramp_s = extra_m, reference_height_m, ramp_s
        self.qadr = np.array([int(model.joint(n).qposadr[0]) for n in names])
        self.legs = {s:np.array([i for i,n in enumerate(names) if n.startswith(s+'_') and any(
            p in n for p in ('_hip_','_knee_','_ankle_'))]) for s in ('left','right')}
        self.soles = {s:[i for i in range(model.ngeom) if model.body(int(model.geom_bodyid[i])).name==s+'_ankle_roll_link'
            and (model.geom_contype[i] or model.geom_conaffinity[i])] for s in self.legs}
        if any(not ids or any(model.geom_type[i]!=mujoco.mjtGeom.mjGEOM_SPHERE for i in ids)
               for ids in self.soles.values()):
            raise ValueError('Swing clearance requires registered sole spheres')
        self.offset = np.zeros(len(names)); self.velocity = self.offset.copy()
        self.last = None; self.tick = self.time_s = None

    def set_pose(self, root, joints):
        import mujoco
        d=self.data;d.qpos[:]=self.model.qpos0;d.qpos[:7]=root;d.qpos[self.qadr]=joints
        mujoco.mj_kinematics(self.model,d);mujoco.mj_comPos(self.model,d)

    def leg_offset(self, root, joints, side, lift_m):
        """Canonical six-joint IK delta; fixed root and original foot attitude/XY."""
        import mujoco
        self.set_pose(root,joints)
        m,d=self.model,self.data;body=m.body(side+'_ankle_roll_link').id
        goal=d.xpos[body].copy()+[0.,0.,lift_m];rotation=d.xmat[body].reshape(3,3).copy()
        indices=self.legs[side];q=np.asarray(joints,float).copy()
        dofs=np.array([int(m.joint(self.names[i]).dofadr[0]) for i in indices])
        for _ in range(30):
            self.set_pose(root,q)
            error=np.r_[goal-d.xpos[body],(Rotation.from_matrix(rotation) *
                Rotation.from_matrix(d.xmat[body].reshape(3,3)).inv()).as_rotvec()]
            if np.linalg.norm(error[:3])<1e-6 and np.linalg.norm(error[3:])<1e-5:break
            jp,jr=np.zeros((3,m.nv)),np.zeros((3,m.nv));mujoco.mj_jacBody(m,d,jp,jr,body)
            jac=np.vstack([jp[:,dofs],jr[:,dofs]])
            delta=jac.T@np.linalg.solve(jac@jac.T+1e-5*np.eye(6),error)
            for i,v in zip(indices,delta):q[i]=np.clip(q[i]+v,*m.joint(self.names[i]).range)
        return q-joints

    def update(self, obs, reference, *, enabled, time_s):
        desired=np.zeros_like(self.offset);heights={};lifts={}
        if enabled and reference and all(k in reference for k in ('base_trans_target','base_quat_target','body_q_target')):
            quat=reference['base_quat_target']
            self.set_pose([*reference['base_trans_target'],quat[3],*quat[:3]],reference['body_q_target'])
            for side,ids in self.soles.items():
                h=min(float(self.data.geom_xpos[i,2]-self.model.geom_size[i,0]) for i in ids)
                heights[side]=h
            swing=max(heights,key=heights.get)
            self.set_pose(obs['floating_base_pose'],obs['body_q'])
            actual_heights={s:min(float(self.data.geom_xpos[i,2]-self.model.geom_size[i,0])
                for i in ids) for s,ids in self.soles.items()}
            for side,h in heights.items():
                u=float(np.clip(h/self.reference_height_m,0.,1.))
                lift=(self.extra_m*u**3*(10.-15.*u+6.*u*u)
                    if side==swing and actual_heights[side]>0. else 0.)
                lifts[side]=lift
                if lift>0:desired+=self.leg_offset(obs['floating_base_pose'],obs['body_q'],side,lift)
        dt=.02 if self.time_s is None else max(1e-6,time_s-self.time_s)
        previous=self.offset.copy()
        self.offset += -np.expm1(-dt/self.ramp_s)*(desired-self.offset)
        self.velocity=(self.offset-previous)/dt
        self.time_s=time_s
        self.last=dict(planner_sole_height_m=heights,extra_reference_lift_m=lifts,
            fallback=None if heights or not enabled else 'Missing native planner target; fading to native references',motors={})

    def apply(self, commands, obs, low_cmd, limits, *, reference, enabled, policy_tick, time_s, gain_factors=None):
        if policy_tick!=self.tick:
            self.update(obs,reference,enabled=enabled,time_s=time_s);self.tick=policy_tick
        motors={}
        for indices in self.legs.values():
            for i in indices:
                if abs(self.offset[i])+abs(self.velocity[i])<1e-10:continue
                n=self.names[i];c=low_cmd.motor_cmd[i]
                kp,kd=(gain_factors or {}).get(n,(1.,1.));q=c.q+self.offset[i];dq=c.dq+self.velocity[i]
                tau=c.tau+kp*c.kp*(q-obs['body_q'][i])+kd*c.kd*(dq-obs['body_dq'][i])
                if not np.isfinite([tau,q,dq]).all():
                    raise ValueError('Nonfinite swing motor reference')
                commands[n]=float(np.clip(tau,-limits[n],limits[n]))
                motors[n]=dict(q_offset_rad=float(self.offset[i]),dq_offset_rad_s=float(self.velocity[i]),
                    q=float(q),dq=float(dq),tau=commands[n])
        self.last['motors']=motors
