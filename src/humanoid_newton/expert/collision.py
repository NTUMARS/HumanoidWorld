"""Read-only planner collision queries on the registered model's colliders.

MuJoCo3.11 signed convex distances drive the reference constraints. A scratch
copy of the registered model adds world obstacle boxes, without writing an asset
or changing the simulation. Native contacts remain the task evidence.
"""
import numpy as np


def collision_support(ik, body, direction):
    """World support point of a body's colliding geoms along ``direction``."""
    model, data = ik.m, ik.d
    cache = getattr(ik, '_collision_geoms', None)
    if cache is None:
        cache = ik._collision_geoms = {}
    if body not in cache:
        bid = model.body(body).id
        cache[body] = np.flatnonzero((model.geom_bodyid == bid) &
            ((model.geom_contype != 0) | (model.geom_conaffinity != 0)))
    direction = np.asarray(direction, float)
    candidates = []
    for geom in cache[body]:
        rotation = data.geom_xmat[geom].reshape(3, 3)
        local = rotation.T @ direction
        size = model.geom_size[geom]
        kind = int(model.geom_type[geom])
        if kind == 7:  # Compiled mesh vertices already include the MJCF mesh scale.
            mesh = int(model.geom_dataid[geom])
            start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
            vertices = model.mesh_vert[start:start+count]
            point = vertices[np.argmax(vertices @ local)]
        elif kind == 6:  # Box half-extents.
            point = np.sign(local)*size
        elif kind in (2, 3):  # Sphere or z-axis capsule.
            point = size[0]*local/np.linalg.norm(local)
            if kind == 3:
                point[2] += np.sign(local[2])*size[1]
        elif kind == 5:  # z-axis cylinder.
            point = np.array([0., 0., np.sign(local[2])*size[1]])
            radial = np.linalg.norm(local[:2])
            if radial:
                point[:2] = size[0]*local[:2]/radial
        elif kind == 4:  # Ellipsoid.
            point = size**2*local/np.linalg.norm(size*local)
        else:
            raise ValueError(f'Unsupported robot collision geom type {kind} on {body}')
        candidates.append(data.geom_xpos[geom]+rotation @ point)
    if not candidates:
        raise ValueError(f'No registered collision geoms on {body}')
    return max(candidates, key=lambda point:float(point @ direction))


def _box_face_separation(ik, body, centre, half, rotation, *, pose=None, allow_below=False):
    """Least-penetrated face of a floor-standing box, optionally at a proposed pose.

    The floor prevents routing under the box. Non-floor obstacles may explicitly
    opt into their bottom face with ``allow_below``.
    """
    centre, half, rotation = (np.asarray(value,float) for value in (centre,half,rotation))
    faces = []
    if pose is not None:
        current_position,current_rotation = ik.pose(body)
        current_rotation = current_rotation.as_matrix()
        goal_position,goal_rotation = pose
        goal_rotation = np.asarray(goal_rotation,float)
    for axis in range(3):
        for sign in (-1.,1.):
            if axis == 2 and sign == -1. and not allow_below:
                continue
            outward = sign*rotation[:,axis]
            inward = -outward
            boundary = centre+half[axis]*outward
            if pose is None:
                point = collision_support(ik,body,inward)
            else:
                support = collision_support(ik,body,current_rotation @ goal_rotation.T @ inward)
                point = goal_position+goal_rotation @ current_rotation.T @ (support-current_position)
            faces.append((float((point-boundary) @ inward),point,inward))
    return min(faces,key=lambda face:face[0])


def box_separation(ik, body, centre, half, rotation, *, pose=None, allow_below=False):
    """True convex separation using MuJoCo's native GJK distance/witness points.

    ``pose`` changes only scratch query geom transforms, never the measured
    robot or IK state. For a floor-standing box, an intersecting foot cannot
    resolve by projecting under the floor; only that case uses a separating
    side/top face. Disjoint mesh corners never trigger face-envelope repulsion.
    """
    import mujoco
    from scipy.spatial.transform import Rotation
    centre,half,rotation = (np.asarray(value,float) for value in (centre,half,rotation))
    key = tuple(np.r_[centre,half,rotation.ravel()])
    cache = getattr(ik,'_box_distance_queries',None)
    if cache is None:
        cache = ik._box_distance_queries = {}
    if key not in cache:
        source = getattr(ik,'collision_spec',None)
        spec = source.copy() if source is not None else mujoco.MjSpec.from_file(str(ik.path))
        quat = Rotation.from_matrix(rotation).as_quat()[[3,0,1,2]]
        spec.worldbody.add_geom(name='reference_obstacle_box',type=mujoco.mjtGeom.mjGEOM_BOX,
            size=half,pos=centre,quat=quat,contype=1,conaffinity=1)
        model = spec.compile()
        model.opt.disableflags &= ~int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)
        if model.nq != ik.m.nq or not np.array_equal(model.jnt_qposadr,ik.m.jnt_qposadr):
            raise ValueError('Planner obstacle changed the registered joint contract')
        cache[key] = dict(model=model,data=mujoco.MjData(model),qpos=None)
    query = cache[key]
    model,data = query['model'],query['data']
    if query['qpos'] is None or not np.array_equal(query['qpos'],ik.d.qpos):
        data.qpos[:] = ik.d.qpos
        mujoco.mj_kinematics(model,data)
        query['qpos'] = ik.d.qpos.copy()
    bid = model.body(body).id
    geoms = np.flatnonzero((model.geom_bodyid == bid) &
        ((model.geom_contype != 0) | (model.geom_conaffinity != 0)))
    if not len(geoms):
        raise ValueError(f'No registered collision geoms on {body}')
    old_position,old_rotation = data.geom_xpos[geoms].copy(),data.geom_xmat[geoms].copy()
    if pose is not None:
        position,current = ik.pose(body)
        goal_position,goal_rotation = pose
        transform = np.asarray(goal_rotation) @ current.as_matrix().T
        data.geom_xpos[geoms] = (old_position-position) @ transform.T+goal_position
        data.geom_xmat[geoms] = (transform @ old_rotation.reshape(-1,3,3)).reshape(-1,9)
    obstacle = model.geom('reference_obstacle_box').id
    best = None
    try:
        for geom in geoms:
            segment = np.zeros(6)
            bound = float(np.linalg.norm(data.geom_xpos[geom]-centre)+
                          model.geom_rbound[geom]+np.linalg.norm(half))
            distance = mujoco.mj_geomDistance(model,data,int(geom),obstacle,bound,segment)
            normal = (segment[3:]-segment[:3])/distance if distance else np.zeros(3)
            item = (-distance,segment[:3].copy(),normal)
            if best is None or item[0]>best[0]:
                best = item
    finally:
        data.geom_xpos[geoms],data.geom_xmat[geoms] = old_position,old_rotation
    up = rotation[:,2]
    vertical = float(best[2] @ up)
    if best[0]>0. and not allow_below and vertical>np.sqrt(np.finfo(float).eps):
        if pose is None:
            lowest = collision_support(ik,body,-up)
        else:
            position,current = ik.pose(body)
            goal_position,goal_rotation = pose
            transform = np.asarray(goal_rotation) @ current.as_matrix().T
            lowest = collision_support(ik,body,transform.T @ -up)
            lowest = goal_position+transform @ (lowest-position)
        floor_gap = float((lowest-(centre-half[2]*up)) @ up)
        if floor_gap-best[0]*vertical<min(floor_gap,0.):
            return _box_face_separation(ik,body,centre,half,rotation,pose=pose)
    return best


def box_clearance_rows(ik, obstacles, *, include_clear=False):
    """Return signed distance Jacobians for body/box colliders.

    Each obstacle is ``(body, box_centre_world, half_extents, rotation_matrix)``.
    The deepest intersecting geom supplies the witness point and distance
    gradient. With ``include_clear``, rows also describe the available gap of
    clear bodies: ``row @ delta <= error`` prevents stepping through the wall.
    This does not replace native contact and motion qualification.
    """
    rows, errors, depths = [], [], {}
    for body, centre, half, rotation in obstacles:
        depth, point, normal = box_separation(ik,body,centre,half,rotation)
        depths[body] = depth
        if (depth <= 0. and not include_clear) or not np.any(normal):
            continue
        position, _ = ik.pose(body)
        linear, angular = ik._jac(body)
        lever = point-position
        skew = np.array([[0.,-lever[2],lever[1]], [lever[2],0.,-lever[0]],
                         [-lever[1],lever[0],0.]])
        rows.append((normal @ (linear-skew @ angular))[None])
        errors.append([-depth])
    return rows, errors, depths


def _bounded_step(A, b, lower, upper):
    """Keep the bounded objective if the dense SVD fails on finite input."""
    from scipy.optimize import lsq_linear
    try:
        return lsq_linear(A,b,bounds=(lower,upper),method='bvls').x
    except np.linalg.LinAlgError as exc:
        finite = {name:bool(np.all(np.isfinite(value))) for name,value in
                  [('A',A),('b',b),('lower',lower),('upper',upper)]}
        if not all(finite.values()):
            raise np.linalg.LinAlgError('Non-finite bounded reference system: '+str(finite)) from exc
        import warnings
        warnings.warn('Reference BVLS SVD failed on finite input; retrying the same '
                      'bounded objective with iterative LSMR.',RuntimeWarning,stacklevel=2)
        return lsq_linear(A,b,bounds=(lower,upper),method='trf',lsq_solver='lsmr').x


def clearance_step(A, b, lower, upper, rows, errors):
    """Bounded least squares with linearized nonpenetration constraints.

    Returns the step and whether the constrained optimizer did not converge.
    A feasible iterate is retained; an infeasible result uses a bounded penalty
    fallback. Callers must check the nonlinear geometry after
    integrating the step; linear inequalities alone do not prove clearance.
    """
    from scipy.optimize import minimize
    nominal = _bounded_step(A,b,lower,upper)
    if not rows:
        return nominal,False
    C = np.vstack(rows)
    gap = np.concatenate([np.atleast_1d(value) for value in errors])
    if np.all(C@nominal <= gap):
        return nominal,False
    H,g = A.T@A,-A.T@b
    scale = max(1.,float(np.max(np.diag(H))))
    H,g = H/scale,g/scale
    result = minimize(lambda x:.5*x@H@x+g@x,np.clip(np.zeros_like(nominal),lower,upper),
        jac=lambda x:H@x+g,bounds=list(zip(lower,upper)),method='SLSQP',
        constraints=[dict(type='ineq',fun=lambda x:gap-C@x,jac=lambda x:-C)],
        options=dict(ftol=1e-10,maxiter=80))
    if np.all(np.isfinite(result.x)) and np.all(C@result.x <= gap+np.sqrt(np.finfo(float).eps)):
        return result.x,not result.success
    # Clear, inactive gaps are inequalities, never attraction objectives.
    active = C@nominal>gap
    return _bounded_step(np.vstack((A,1000.*C[active])),np.r_[b,1000.*gap[active]],
        lower,upper),True


def integrate_clearance_step(ik, root, q, delta, obstacles, depths):
    """Integrate a bounded tangent step without increasing mesh intersection.

    MuJoCo free-joint angular increments use the current body's frame. Only
    the IK scratch state is changed. No accepted increment leaves it unchanged.
    """
    from scipy.spatial.transform import Rotation
    rotation = Rotation.from_quat(root[[4,5,6,3]])
    tolerance = np.sqrt(np.finfo(float).eps)
    for scale in (.5**i for i in range(14)):
        next_root = root.copy()
        next_root[:3] += scale*delta[:3]
        turn = Rotation.from_rotvec(rotation.apply(scale*delta[3:6]))*rotation
        next_root[3:] = turn.as_quat()[[3,0,1,2]]
        next_q = np.clip(q+scale*delta[6:],ik.lo,ik.hi)
        ik.set(next_root,next_q)
        updated = box_clearance_rows(ik,obstacles)[2]
        if all(value<=max(depths[body],tolerance) for body,value in updated.items()):
            return next_root,next_q
    ik.set(root,q)
    return root,q
