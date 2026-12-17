"""Measured overhand trolley references; no attachment or fixture actuation.

Keep wrist deviation/flexion neutral and solve the proximal arm and forearm
rotation. Kinematic feasibility alone never qualifies the resulting motion.
"""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from humanoid_newton.expert.hand_frames import inspire_web, hand_geometry
from humanoid_newton.env.robot import inspire_to_sim
from humanoid_newton.expert.reach import ArmKinematics, arm_joint_names


def projected_gap(points,radius):
    poly = np.asarray(points,float)
    poly = poly[ConvexHull(poly).vertices]
    a,b = poly,np.roll(poly,-1,axis=0)
    edge = b-a
    t = np.clip(-np.sum(a*edge,axis=1)/np.sum(edge*edge,axis=1),0.,1.)
    distance = float(np.linalg.norm(a+t[:,None]*edge,axis=1).min())
    cross = edge[:,0]*(-a[:,1])-edge[:,1]*(-a[:,0])
    return (-distance if np.all(cross>=0.) else distance)-radius


class TrolleyArms:
    def __init__(self, radius, closure_command=(.5, .5, .5, .5, .5, 0.), grip_kind='horizontal'):
        self.kin = ArmKinematics()
        closure = inspire_to_sim(closure_command)
        self.webs = {s: inspire_web(s, closed_thumb_bend_rad=float(closure[1]),
                                   closed_fingers_rad=float(closure[2])) for s in ('left', 'right')}
        self.frames = {s: web.frame(radius) for s, web in self.webs.items()}
        self.radius = float(radius)
        self.closure_command = np.asarray(closure_command,float)
        self.grip_kind = grip_kind

    def solve_release(self, root, joints, side, position, rotation, wrist_reference):
        """Withdraw an open measured hand without the loaded grasp transform/bias.

        Retain its measured natural wrist pitch/yaw and solve only the proximal
        arm and forearm turn. The full measured hand rotation prevents the soft
        bar-axis objective from rotating an unloaded palm back onto the handle.
        """
        kin = self.kin
        names = arm_joint_names(side)[:5]
        lo,hi = np.asarray([kin.model.joint(n).range for n in names],float).T
        lo,hi = lo.copy(),hi.copy()
        lo[2],hi[2] = max(lo[2],-1.2),min(hi[2],1.2)
        lo[3],hi[3] = max(lo[3],-.6),min(hi[3],.9)
        if side=='left':lo[4] = max(lo[4],0.)
        else:hi[4] = min(hi[4],0.)
        initial = np.clip([joints[n] for n in names],lo+1e-8,hi-1e-8)
        fixed = {f'{side}_wrist_{axis}_joint':wrist_reference[f'{side}_wrist_{axis}_joint']
                 for axis in ('pitch','yaw')}
        def residual(x):
            kin.set(root,{**joints,**fixed,**dict(zip(names,x))})
            p,r = kin.hand_pose(side)
            return np.r_[40.*(p-position),3.*Rotation.from_matrix(r@rotation.T).as_rotvec(),
                         .03*(x-initial)]
        best = least_squares(residual,initial,bounds=(lo,hi),max_nfev=50)
        solution = {**fixed,**dict(zip(names,best.x))}
        kin.set(root,{**joints,**solution})
        p,r = kin.hand_pose(side)
        return solution,dict(position_error_m=float(np.linalg.norm(p-position)),
            rotation_error_rad=float(Rotation.from_matrix(r@rotation.T).magnitude()),
            wrist_reference_rad=dict(fixed))

    def native_gaps(self,geometry,poses,center,rotation,side):
        gaps = {}
        for shape in geometry:
            if f'/g1/{side}_hand_' not in shape['label']:
                continue
            digit = next((s for s in ('thumb','index','middle','ring','pinky')
                          if '_hand_'+s in shape['label']),'palm')
            pose = poses[shape['body']]
            from scipy.spatial.transform import Rotation
            r = Rotation.from_quat(pose[3:]).as_matrix()
            world = np.asarray(shape['vertices_body_m'])@r.T+pose[:3]
            projected = ((world-center)@rotation)[:,[0,2]]
            value = projected_gap(projected,self.radius)
            gaps[digit] = min(gaps.get(digit,float('inf')),value)
        return gaps

    def solve_one(self,root,joints,side,center,axis,*,restarts=False):
        kin,frame = self.kin,self.frames[side]
        names = arm_joint_names(side)[:5]
        lo = np.array([kin.model.joint(n).range[0] for n in names],float)
        hi = np.array([kin.model.joint(n).range[1] for n in names],float)
        lo[2],hi[2] = max(lo[2],-1.2),min(hi[2],1.2)
        lo[3],hi[3] = max(lo[3],-.6),min(hi[3],.9)
        sign = 1. if side == 'left' else -1.
        if side == 'left':lo[4] = max(lo[4],0.)
        else:hi[4] = min(hi[4],0.)
        initial = np.clip([joints[n] for n in names],lo+1e-8,hi-1e-8)
        neutral = {f'{side}_wrist_pitch_joint':0.,f'{side}_wrist_yaw_joint':0.}
        def residual(x):
            kin.set(root,{**joints,**neutral,**dict(zip(names,x))})
            p,r = kin.hand_pose(side)
            torso,tr = kin.body_pose('torso_link')
            elbow = tr.T@(kin.body_pose(f'{side}_elbow_link')[0]-torso)
            return np.r_[40.*(p+r@frame.origin_h-center),3.*(r@frame.axis_h+sign*np.asarray(axis)),
                .3*(r@frame.palm_normal_h-[0.,0.,-1.]),2.*max(0.,.17-sign*elbow[1]),
                .03*(x-initial)]
        starts = [initial]
        if restarts:
            starts.extend(np.clip([-.4,.15*sign,0.,q,1.5*sign],lo+1e-8,hi-1e-8) for q in (-.3,.2,.7))
        best = min((least_squares(residual,x,bounds=(lo,hi),max_nfev=100 if restarts else 35)
                    for x in starts),key=lambda s:np.linalg.norm(s.fun))
        solution = {**neutral,**dict(zip(names,best.x))}
        kin.set(root,{**joints,**solution})
        p,r = kin.hand_pose(side)
        return solution,dict(position_error_m=float(np.linalg.norm(p+r@frame.origin_h-center)),
            axis_error=float(np.linalg.norm(r@frame.axis_h+sign*np.asarray(axis))),
            elbow_rad=float(best.x[3]),wrist_roll_rad=float(best.x[4]))

    def tangent_closure(self, side, hand_position, hand_rotation, bar_center, bar_rotation, preload=0.):
        """Plan each digit's first contact from canonical hulls, not a blind curl.

        The straight bar spans every digit at the selected inner grip points.
        Project each convex hand piece normal to the bar and solve its first
        cylinder tangency. This changes only DFX commands, never collision data.
        """
        max_angles = inspire_to_sim(self.closure_command)
        command = np.ones(6)
        command[5] = 0.
        evidence = {}

        for digit,channel in [('pinky',0),('ring',1),('middle',2),('index',3),('thumb',4)]:
            limit = float(max_angles[1] if digit == 'thumb' else max_angles[2])

            def gap(angle):
                geometry = hand_geometry(side,float(max_angles[0]),
                    thumb_bend_rad=angle if digit == 'thumb' else 0.,
                    fingers_rad=0. if digit == 'thumb' else angle)
                distances = []
                for name,_,points in geometry['geoms']:
                    if name != digit:
                        continue
                    world = np.asarray(points)@np.asarray(hand_rotation).T+hand_position
                    projected = ((world-bar_center)@bar_rotation)[:,[0,2]]
                    distances.append(projected_gap(projected,self.radius))
                return min(distances)

            previous, tangent = 0., limit
            for angle in np.linspace(0.,limit,17):
                if gap(float(angle)) <= 0.:
                    low,high = previous,float(angle)
                    for _ in range(14):
                        middle = (low+high)/2
                        if gap(middle) > 0.: low = middle
                        else: high = middle
                    tangent = low
                    break
                previous = float(angle)
            full_range = float(limit/(1.-self.closure_command[channel]))
            command[channel] = max(float(self.closure_command[channel]),1.-tangent/full_range-preload)
            evidence[digit] = dict(tangent_rad=tangent,tangent_gap_m=gap(tangent),
                                   target_command=float(command[channel]))
        return command,evidence

    def solve_pair(self, root, joints, centers, axis, *, restarts=False, fixed_pitch=None, axis_weight=3.,
                   fixed_roll=None):
        """Couple both arms through a small natural torso lean, wrists neutral."""
        kin = self.kin
        sides = ('left', 'right')
        names = {s: arm_joint_names(s)[:5] for s in sides}
        lo, hi, initial = [-.05], [.35], [joints['waist_pitch_joint']]
        for side in sides:
            lower = [float(kin.model.joint(n).range[0]) for n in names[side]]
            upper = [float(kin.model.joint(n).range[1]) for n in names[side]]
            lower[2], upper[2] = max(lower[2], -1.2), min(upper[2], 1.2)
            # Canonical FK: q=0 already has ~73 deg elbow flexion; q=1.3
            # is nearly straight. Constrain actual flexion (~22..108 deg),
            # rather than incorrectly treating a negative G1 angle as reverse.
            lower[3],upper[3] = max(lower[3],-.6),min(upper[3],.9)
            if self.grip_kind == 'uprights':
                lower[4],upper[4] = max(lower[4],-.8),min(upper[4],.8)
            elif side == 'left': lower[4] = max(lower[4], 0.)
            else: upper[4] = min(upper[4], 0.)
            lo.extend(lower); hi.extend(upper)
            initial.extend(joints[n] for n in names[side])
        lo, hi = np.array(lo), np.array(hi)
        if fixed_pitch is not None:
            lo[0], hi[0] = float(fixed_pitch)-1e-7, float(fixed_pitch)+1e-7
        if fixed_roll is not None:
            lo[5],hi[5] = fixed_roll-1e-7,fixed_roll+1e-7
            lo[10],hi[10] = -fixed_roll-1e-7,-fixed_roll+1e-7
        initial = np.clip(initial, lo+1e-8, hi-1e-8)
        neutral = {f'{s}_wrist_{j}_joint': 0. for s in sides for j in ('pitch', 'yaw')}

        def unpack(x):
            return {**joints, **neutral, 'waist_pitch_joint': x[0],
                    **{n: v for k,s in enumerate(sides) for n,v in zip(names[s],x[1+5*k:6+5*k])}}

        def residual(x):
            kin.set(root, unpack(x))
            torso, tr = kin.body_pose('torso_link')
            result = []
            lateral = np.asarray(centers['left'])-centers['right']
            lateral = lateral/np.linalg.norm(lateral)
            for side, sign in zip(sides, (1., -1.)):
                frame = self.frames[side]
                p, r = kin.hand_pose(side)
                elbow = tr.T@(kin.body_pose(f'{side}_elbow_link')[0]-torso)
                result.extend(40.*(p+r@frame.origin_h-centers[side]))
                axis_goal = np.asarray(axis) if self.grip_kind == 'uprights' else -sign*np.asarray(axis)
                palm_goal = -sign*lateral if self.grip_kind == 'uprights' else np.array([0.,0.,-1.])
                result.extend(axis_weight*(r@frame.axis_h-axis_goal))
                result.extend(.3*(r@frame.palm_normal_h-palm_goal))
                result.append(2.*max(0., .17-sign*elbow[1]))
                result.append(.15*(kin.data.qpos[kin.qadr[f'{side}_elbow_joint']]-.7))
            return np.r_[result, .2*(x[0]-.1), .03*(x[1:]-initial[1:])]

        starts = [initial]
        if restarts:
            for pitch in (.0,.15,.30):
                roll = 0. if self.grip_kind == 'uprights' else 1.6
                starts.append(np.clip([pitch,-.4,.15,0.,.7,roll,-.4,-.15,0.,.7,-roll],lo+1e-8,hi-1e-8))
        best = min((least_squares(residual,x,bounds=(lo,hi),max_nfev=100 if restarts else 35)
                    for x in starts),key=lambda s:np.linalg.norm(s.fun))
        solution = unpack(best.x)
        kin.set(root,solution)
        evidence = {}
        for side in sides:
            p,r = kin.hand_pose(side)
            sign = 1. if side == 'left' else -1.
            axis_goal = np.asarray(axis) if self.grip_kind == 'uprights' else -sign*np.asarray(axis)
            evidence[side] = dict(position_error_m=float(np.linalg.norm(p+r@self.frames[side].origin_h-centers[side])),
                                  axis_error=float(np.linalg.norm(r@self.frames[side].axis_h-axis_goal)),
                                  elbow_rad=float(solution[f'{side}_elbow_joint']),
                                  wrist_roll_rad=float(solution[f'{side}_wrist_roll_joint']))
        evidence['waist_pitch_rad'] = float(best.x[0])
        return solution,evidence

