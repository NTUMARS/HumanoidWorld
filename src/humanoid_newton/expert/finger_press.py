"""Canonical INSPIRE index-tip IK for pressing; neutral wrist pitch/yaw.

The CPU solve is a geometric proposal. Actual contacts and switch travel must
be checked in the native scene; FK alone cannot establish task success.
"""
import numpy as np
import mujoco
from scipy.optimize import least_squares
from scipy.interpolate import CubicSpline
from humanoid_newton.expert.hand_frames import hand_geometry,THUMB_OPPOSED_RAD
from humanoid_newton.expert.whole_body import WholeBodyIK,BODY_JOINTS
from humanoid_newton.runtime.project_catalog import asset_file

PRESS_HAND=np.array([.15,.15,.15,1.,.6,0.])


class FingerPressIK:
    def __init__(self):
        self.ik=WholeBodyIK(asset_file('robot:g1','inspire_controller_mjcf'))
        for side in ('left','right'):
            for n,v in hand_geometry(side,THUMB_OPPOSED_RAD)['joints'].items():
                self.ik.d.qpos[self.ik.m.joint(n).qposadr[0]]=v
        self.arm=np.array([BODY_JOINTS.index('right_'+n+'_joint') for n in
            ['shoulder_pitch','shoulder_roll','shoulder_yaw','elbow','wrist_roll']])
        geometry=hand_geometry('right',THUMB_OPPOSED_RAD,thumb_bend_rad=.4*.523477,
            finger_positions=dict(index=0.,middle=.85*1.344277,ring=.85*1.344277,pinky=.85*1.344277))
        for n,v in geometry['joints'].items():self.ik.d.qpos[self.ik.m.joint(n).qposadr[0]]=v
        vertices=np.concatenate([v for digit,_,v in geometry['geoms'] if digit=='index'])
        anchor=geometry['anchors']['right_hand_index_joint']
        distance=np.linalg.norm(vertices-anchor,axis=1)
        self.point_h=vertices[distance>=np.quantile(distance,.96)].mean(0)
        self.axis_h=self.point_h-anchor;self.axis_h/=np.linalg.norm(self.axis_h)

    def point_axis(self,root,body):
        self.ik.set(root,body);p,R=self.ik.pose('right_hand_base_link')
        return p+R.apply(self.point_h),R.apply(self.axis_h)

    def translate(self,root,body,point,*,roll=None):
        """Nearest index-position solution with a fixed forearm roll.

        A short press must not restart the multi-branch orientation solve used
        for the reach. The three shoulder axes and elbow position the tip;
        pitch/yaw remain neutral and roll retains its approach value.
        """
        body=np.asarray(body,float).copy();body[27:29]=0.
        if roll is not None:body[self.arm[-1]]=roll
        active=self.arm;seed=body[active].copy()
        def residual(x):
            q=body.copy();q[active]=x;p,_=self.point_axis(root,q)
            return np.r_[20*(p-point),.02*(x-seed)]
        lower=self.ik.lo[active].copy();upper=self.ik.hi[active].copy()
        upper[1]=min(upper[1],.05)  # Keep the upper arm outside the torso.
        anchor=float(body[self.arm[-1]] if roll is None else roll)
        lower[-1]=max(lower[-1],anchor-.2);upper[-1]=min(upper[-1],anchor+.2)
        result=least_squares(residual,np.clip(seed,lower+1e-6,upper-1e-6),
            bounds=(lower,upper),max_nfev=60,
            xtol=1e-9,ftol=1e-9,gtol=1e-9)
        body[active]=result.x;p,a=self.point_axis(root,body)
        return body,dict(point_error_m=float(np.linalg.norm(p-point)),axis_world=a.tolist(),
            forearm_roll_rad=float(body[self.arm[-1]]))

    def translation_path(self,root,body,point,seconds):
        """C2 Cartesian translation, continued on the same joint branch."""
        body=np.asarray(body,float).copy();start,_=self.point_axis(root,body)
        roll=float(body[self.arm[-1]]);rows=[];errors=[]
        for x in np.linspace(0,1,101):
            u=x*x*x*(10+x*(-15+6*x))
            body,review=self.translate(root,body,start+u*(point-start),roll=roll)
            rows.append(body.copy());errors.append(review['point_error_m'])
        spline=CubicSpline(np.linspace(0,1,101),np.array(rows),bc_type='clamped')
        grid=np.linspace(0,1,1201);v=float(np.max(abs(spline(grid,1))));a=float(np.max(abs(spline(grid,2))))
        duration=np.ceil(max(seconds,v/.8,np.sqrt(a/2.))/.02)*.02
        x=np.linspace(0,1,int(round(duration/.02))+1)
        return spline(x),spline(x,1)/duration,dict(duration_s=float(duration),rows=len(x),
            max_position_error_m=max(errors),max_axis_error_rad=0.,forearm_roll_rad=roll,
            peak_speed_radps=v/duration,peak_accel_radps2=a/duration**2,
            method='cartesian_quintic_bounded_forearm_roll')

    def solve(self,root,body,point,axis,*,multi_start=False):
        body=np.asarray(body,float).copy();body[27:29]=0.
        seeds=[body[self.arm]]
        if multi_start:
            seeds.extend([np.array(s) for s in [[-.7,-.2,0.,.2,0.],[-.9,-.1,.2,-.4,1.2],[-1.2,-.3,.1,-.2,-1.2]]])
        lower=self.ik.lo[self.arm].copy();upper=self.ik.hi[self.arm].copy()
        lower[3]=max(lower[3],-1.1);upper[3]=min(upper[3],.9)
        upper[1]=min(upper[1],.05)
        axis=np.asarray(axis,float);axis/=np.linalg.norm(axis)
        def residual(x):
            q=body.copy();q[self.arm]=x;p,a=self.point_axis(root,q)
            return np.r_[20*(p-point),.8*(a-axis),.002*(x-seeds[0])]
        results=[least_squares(residual,np.clip(seed,lower+1e-6,upper-1e-6),bounds=(lower,upper),max_nfev=100,
            xtol=1e-8,ftol=1e-8,gtol=1e-8) for seed in seeds]
        valid=[r for r in results if np.linalg.norm(r.fun[:3])<.003*20 and np.linalg.norm(r.fun[3:6])<.12*.8]
        result=(min(valid,key=lambda r:np.linalg.norm(r.x-seeds[0])) if valid else
            min(results,key=lambda r:np.linalg.norm(r.fun[:3])+.2*np.linalg.norm(r.fun[3:6])))
        body[self.arm]=result.x;p,a=self.point_axis(root,body)
        return body,dict(point_error_m=float(np.linalg.norm(p-point)),axis_error_rad=float(np.arccos(np.clip(a@axis,-1,1))),
            point_world_m=p.tolist(),tip_h=self.point_h.tolist(),arm_joints_rad=result.x.tolist())

    def path(self,root,body,point,axis,seconds,*,curved=False,elbow_flexion_rad=.8,shoulder_lead_rad=0.):
        """C2 joint reach with temporary elbow flexion; endpoint IK fixes the press direction.

        Transits need not preserve a straight Cartesian finger path. The full
        resulting sweep must pass scene collision checks before native use.
        """
        goal,review=self.solve(root,body,np.asarray(point,float),axis,multi_start=True)
        knots=[];body=np.asarray(body,float)
        for x in np.linspace(0,1,61):
            u=x*x*x*(10+x*(-15+6*x))
            current=body+u*(goal-body)
            if curved:
                bend=16*u*u*(1-u)*(1-u)
                current[25]-=elbow_flexion_rad*bend
                current[22]-=shoulder_lead_rad*bend
            knots.append(current)
        spline=CubicSpline(np.linspace(0,1,61),np.array(knots),bc_type='clamped')
        grid=np.linspace(0,1,1201);v=float(np.max(abs(spline(grid,1))));a=float(np.max(abs(spline(grid,2))))
        seconds=max(seconds,v/.8,np.sqrt(a/2.));count=max(2,int(np.ceil(seconds/.02)))
        x=np.linspace(0,1,count+1);duration=count*.02
        return spline(x),spline(x,1)/duration,dict(duration_s=duration,rows=count+1,
            max_position_error_m=review['point_error_m'],max_axis_error_rad=review['axis_error_rad'],
            endpoint_review=review,peak_speed_radps=v/duration,peak_accel_radps2=a/duration**2,curved=curved,
            method='joint_quintic_with_temporary_elbow_flexion' if curved else 'joint_quintic')
