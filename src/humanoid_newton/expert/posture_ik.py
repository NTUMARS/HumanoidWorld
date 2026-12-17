"""Optional nonlinear goal solve on the registered whole-body kinematics.

References are proposals, never simulation state. Native balance and contact
remain necessary evidence. The default streamed experts keep their old solver.
"""
import numpy as np
from scipy.optimize import least_squares, minimize
from scipy.spatial.transform import Rotation


def solve_pose(ik, root, q, feet, *, pelvis_z, torso_goal, pelvis_goal,
               com_xy, hands=None, posture=None, keep_out=(), joint_min=None,
               joint_max=None, fixed=None, iterations=200, pelvis_weight=4.,
               torso_weight=1., pelvis_weights=(3.,1.5,3.), hand_weight=20.,
               avoid_boxes=()):
    """Bounded trust-region IK; collision inequalities polish the goal if needed.

    Fixed coordinates are excluded rather than given enlarged model limits.
    Hand tuples and plane tuples use the shared bimanual reference contract.
    Collision queries only mutate an IK scratch model.
    """
    from .whole_body import BODY_JOINTS, _rotation_error
    from .bimanual import _plane_body_point
    from .collision import box_clearance_rows

    root,q = np.asarray(root,float).copy(),np.asarray(q,float).copy()
    lo,hi = ik.lo.copy(),ik.hi.copy()
    for name,value in (joint_min or {}).items():
        index = BODY_JOINTS.index(name)
        lo[index] = max(lo[index],value)
    for name,value in (joint_max or {}).items():
        index = BODY_JOINTS.index(name)
        hi[index] = min(hi[index],value)
    for name,value in (fixed or {}).items():
        index = BODY_JOINTS.index(name)
        lo[index] = hi[index] = np.clip(value,ik.lo[index],ik.hi[index])
    if np.any(lo>hi):
        raise ValueError('Empty whole-body command profile')
    q = np.clip(q,lo,hi)
    free = np.flatnonzero(hi>lo)
    seed_rotation = Rotation.from_quat(root[[4,5,6,3]])
    x0 = np.r_[root[:3],np.zeros(3),q[free]]
    lower,upper = np.r_[np.full(6,-np.inf),lo[free]],np.r_[np.full(6,np.inf),hi[free]]
    post = np.array([(posture or {}).get(name,np.nan) for name in BODY_JOINTS])
    post_mask = np.isfinite(post)
    post_weights = np.array([.05 if 'shoulder' in name or 'elbow' in name else .15
                            for name in np.array(BODY_JOINTS)[post_mask]])

    def unpack(value):
        turn = Rotation.from_rotvec(value[3:6])*seed_rotation
        proposed_root = np.r_[value[:3],turn.as_quat()[[3,0,1,2]]]
        proposed_q = q.copy()
        proposed_q[free] = value[6:]
        return proposed_root,proposed_q

    def evaluate(value, *, collision_cost=True):
        proposed_root,proposed_q = unpack(value)
        ik.set(proposed_root,proposed_q)
        rows = []
        for body,(position,turn) in feet.items():
            p,r = ik.pose(body)
            rows.extend([60.*(p-position),60.*(turn*r.inv()).as_rotvec()])
        p,r = ik.pose('pelvis')
        rows.extend([np.array([pelvis_weight*(p[2]-pelvis_z)]),
            np.asarray(pelvis_weights)*r.inv().apply((pelvis_goal*r.inv()).as_rotvec()),
            40.*(ik.com()[:2]-com_xy),
            torso_weight*(torso_goal*ik.pose('torso_link')[1].inv()).as_rotvec()])
        for side,(position,turn,point,axis) in (hands or {}).items():
            p,r = ik.pose(side+'_hand_base_link')
            rows.extend([hand_weight*(p+r.apply(point)-position),
                .3*hand_weight*_rotation_error(turn.as_matrix(),r.as_matrix(),axis)])
        for item in keep_out:
            body,local,point,normal,clearance = item if len(item)==5 else (item[0],None,*item[1:])
            p,r = ik.pose(body)
            local = _plane_body_point(local,r,normal)
            if local is not None:
                p += r.apply(local)
            rows.append(np.array([30.*max(0.,float((p-point)@normal)+clearance)]))
        rows.extend([.03*(value-x0),post_weights*.1*(proposed_q[post_mask]-post[post_mask])])
        if avoid_boxes and collision_cost:
            depths = box_clearance_rows(ik,avoid_boxes)[2]
            rows.append(1000.*np.maximum(0.,list(depths.values())))
        return np.concatenate(rows)

    result = least_squares(evaluate,x0,bounds=(lower,upper),method='trf',
        max_nfev=max(1,iterations),ftol=1e-9,xtol=1e-9,gtol=1e-7)
    chosen = result.x
    constrained_success = None
    if avoid_boxes:
        proposed_root,proposed_q = unpack(chosen)
        ik.set(proposed_root,proposed_q)
        if max(box_clearance_rows(ik,avoid_boxes)[2].values())>0.:
            def objective(value):
                error = evaluate(value,collision_cost=False)
                return .5*float(error@error)
            def clearance(value):
                ik.set(*unpack(value))
                return -np.array(list(box_clearance_rows(ik,avoid_boxes)[2].values()))
            polish = minimize(objective,chosen,method='SLSQP',bounds=list(zip(lower,upper)),
                constraints=[dict(type='ineq',fun=clearance)],
                options=dict(maxiter=max(1,iterations),ftol=1e-9))
            constrained_success = bool(polish.success)
            if np.all(np.isfinite(polish.x)) and np.min(clearance(polish.x))>=-np.sqrt(np.finfo(float).eps):
                # An unfinished feasible iterate can be useful, but numerical
                # divergence must never replace a better reference proposal.
                before,after = evaluate(chosen),evaluate(polish.x)
                if float(after@after)<=float(before@before):
                    chosen = polish.x
    proposed_root,proposed_q = unpack(chosen)
    ik.set(proposed_root,proposed_q)
    residual = dict(feet_m=max(float(np.linalg.norm(ik.pose(body)[0]-goal[0]))
                              for body,goal in feet.items()),
        com_m=float(np.linalg.norm(ik.com()[:2]-com_xy)),
        pelvis_z_m=float(ik.pose('pelvis')[0][2]-pelvis_z),
        optimizer_success=bool(result.success),optimizer_nfev=result.nfev,
        collision_optimizer_success=constrained_success)
    for side,(position,turn,point,axis) in (hands or {}).items():
        p,r = ik.pose(side+'_hand_base_link')
        residual[side+'_hand_m'] = float(np.linalg.norm(p+r.apply(point)-position))
    if avoid_boxes:
        residual['body_box_depth_m'] = box_clearance_rows(ik,avoid_boxes)[2]
        residual['clearance_fallbacks'] = int(constrained_success is False)
    return proposed_root,proposed_q,residual
