"""Opt-in quasistatic leg/waist references with canonical gravity support.

This is an experimental motor controller, not a simulated support or constraint.
Contact wrenches are inverse-dynamics calculations only: they are converted to
motor torques, with received gains and registered effort limits. Walking remains
the responsibility of the native controller after an explicit handoff.
"""
import numpy as np
from scipy.spatial.transform import Rotation


def point_support_forces(jacobians, required, normals, friction, force_reference, *, diagnostics=None):
    """Find forces near the reference balancing the base inside Coulomb cones.

    Solve in body-weight units for numerical conditioning. These forces only
    calculate motor feedforward; they are never applied to simulated bodies.
    None means this point set cannot balance the quasistatic load.
    """
    from scipy.optimize import linprog, minimize
    if not jacobians:
        return None
    normals, friction, force_reference = map(np.asarray, (normals, friction, force_reference))
    matrix = np.concatenate([j.T[:6] for j in jacobians], axis=1)
    scale = max(float(np.linalg.norm(required[:3])), 1.)
    target = np.asarray(required[:6])/scale
    initial = force_reference.ravel()/scale

    # A feasible inscribed-cone LP supplies a stable start at unloaded cone
    # vertices. The nonlinear refinement still uses the exact circular cone.
    # Auxiliary variables minimize L1 change from measured forces.
    inequalities = []
    for i, (normal, mu) in enumerate(zip(normals, friction)):
        tangent = np.cross(normal, np.eye(3)[np.argmin(np.abs(normal))])
        tangent /= np.linalg.norm(tangent)
        other = np.cross(normal, tangent)
        for s1, s2 in ((1.,1.), (1.,-1.), (-1.,1.), (-1.,-1.)):
            row = np.zeros(len(initial))
            row[3*i:3*i+3] = s1*tangent+s2*other-mu*normal
            inequalities.append(row)
        row = np.zeros(len(initial)); row[3*i:3*i+3] = -normal
        inequalities.append(row)
    cone_matrix = np.asarray(inequalities)
    identity = np.eye(len(initial))
    feasible = linprog(np.r_[np.zeros(len(initial)), np.ones(len(initial))],
        A_ub=np.vstack([np.c_[cone_matrix, np.zeros_like(cone_matrix)],
                        np.c_[identity, -identity], np.c_[-identity, -identity]]),
        b_ub=np.r_[np.zeros(len(cone_matrix)), initial, -initial],
        A_eq=np.c_[matrix, np.zeros_like(matrix)], b_eq=target,
        bounds=[(None,None)]*len(initial)+[(0.,None)]*len(initial), method='highs')
    seed = feasible.x[:len(initial)] if feasible.success else initial

    def cones(x):
        forces = x.reshape(-1, 3)
        normal = np.einsum('ij,ij->i', forces, normals)
        tangent = forces-normal[:, None]*normals
        return np.r_[normal, friction*normal-np.linalg.norm(tangent, axis=1)]

    def cone_jac(x):
        forces = x.reshape(-1, 3)
        tangent = forces-np.einsum('ij,ij->i', forces, normals)[:, None]*normals
        length = np.linalg.norm(tangent, axis=1)
        direction = np.divide(tangent, length[:, None], out=np.zeros_like(tangent), where=length[:, None] > 0.)
        result = np.zeros((2*len(normals), len(x)))
        for i, normal in enumerate(normals):
            result[i, 3*i:3*i+3] = normal
            result[len(normals)+i, 3*i:3*i+3] = friction[i]*normal-direction[i]
        return result

    fit = minimize(lambda x: .5*np.sum((x-initial)**2), seed,
                   jac=lambda x: x-initial, method='SLSQP',
                   constraints=[dict(type='eq', fun=lambda x: matrix@x-target, jac=lambda x: matrix),
                                dict(type='ineq', fun=cones, jac=cone_jac)],
                   options=dict(ftol=1e-8, maxiter=30))
    equilibrium_error = float(np.max(np.abs(matrix@fit.x-target)))
    cone_margin = float(np.min(cones(fit.x)))
    if diagnostics is not None:
        diagnostics.update(optimizer_converged=bool(fit.success), optimizer_message=str(fit.message),
                           iterations=int(fit.nit), normalized_base_residual=equilibrium_error,
                           normalized_cone_margin=cone_margin,
                           feasible_lp_seed=bool(feasible.success), used_feasible_lp_seed=False)
    # Numerical solver tolerances, not task or simulation acceptance gates.
    # A feasible iterate remains a valid support allocation even if the
    # secondary least-change objective stalls at a zero-force cone vertex.
    if (not np.isfinite(fit.x).all() or equilibrium_error > 1e-7 or cone_margin < -1e-7):
        if (feasible.success and np.max(np.abs(matrix@seed-target)) <= 1e-7
                and np.min(cones(seed)) >= -1e-7):
            if diagnostics is not None:
                diagnostics.update(used_feasible_lp_seed=True,
                    normalized_base_residual=float(np.max(np.abs(matrix@seed-target))),
                    normalized_cone_margin=float(np.min(cones(seed))))
            return seed.reshape(-1, 3)*scale
        return None
    return fit.x.reshape(-1, 3)*scale


def balanced_support_wrenches(jacobians, bias):
    """Minimum weighted correction of equal vertical support, balancing base DOFs."""
    matrix = np.concatenate([j.T[:6] for j in jacobians], axis=1)
    initial = np.zeros(6*len(jacobians))
    initial[2::6] = bias[2]/len(jacobians)
    inverse_weight = np.tile([1., 1., 1., .01, .01, .01], len(jacobians))
    weighted = matrix*inverse_weight
    correction = weighted.T@np.linalg.solve(weighted@matrix.T, bias[:6]-matrix@initial)
    return (initial+correction).reshape(-1, 6)


class StanceReferencePD:
    """Fifteen leg/waist motors; arms and hands retain their existing owners."""
    def __init__(self, model, names):
        import mujoco
        self.model, self.data = model, mujoco.MjData(model)
        self.names = list(names)
        self.indices = [i for i, n in enumerate(names) if any(
            part in n for part in ('_hip_', '_knee_', '_ankle_', 'waist_'))]
        self.full_indices = self.indices.copy()
        self.scope = 'full'
        self.qadr = np.array([int(model.joint(n).qposadr[0]) for n in names])
        self.dofs = np.array([int(model.joint(n).dofadr[0]) for n in names])
        self.reference = self.last = None
        self._cached_tick = self._feedforward = None
        self._transition = None
        self.loads = ()
        self.support_contacts = None
        self.allocation = None
        self._last_notice = None
        self.support_geometry = 'measured_points'
        self._floor_frames = {}

    def set_reference(self, root, joints, velocity=None, *, support=('left', 'right'), scope='full', loads=(),
                      support_contacts=None, support_geometry='measured_points'):
        root, joints = np.asarray(root, float), np.asarray(joints, float)
        velocity = np.zeros_like(joints) if velocity is None else np.asarray(velocity, float)
        if root.shape != (7,) or joints.shape != (len(self.names),) or velocity.shape != joints.shape:
            raise ValueError('Stance reference requires a free root and canonical body joint vectors')
        if not np.isfinite(np.r_[root, joints, velocity]).all() or abs(np.linalg.norm(root[3:])-1.) > 1e-4:
            raise ValueError('Stance references must be finite, with a unit wxyz root quaternion')
        if not support or len(set(support)) != len(support) or any(s not in ('left', 'right') for s in support):
            raise ValueError('Stance support must name one or both registered feet')
        if scope not in ('full', 'sagittal'):
            raise ValueError('Stance scope must be full or sagittal')
        if support_geometry not in ('measured_points', 'registered_soles'):
            raise ValueError('Support geometry must be measured_points or registered_soles')
        measured_loads = []
        for body, point, force in loads:
            point, force = np.asarray(point, float), np.asarray(force, float)
            if point.shape != (3,) or force.shape != (3,) or not np.isfinite(np.r_[point, force]).all():
                raise ValueError('Measured stance loads require finite world points and robot-on-object forces')
            self.model.body(body)  # registered robot body, never a simulated prop
            measured_loads.append((body, point.copy(), force.copy()))
        self.loads = tuple(measured_loads)
        contacts = None
        if support_contacts is not None:
            contacts = []
            for body, point, normal, mu, force in support_contacts:
                point, normal, force = map(lambda v: np.asarray(v, float), (point, normal, force))
                if (any(v.shape != (3,) for v in (point, normal, force))
                        or not np.isfinite(np.r_[point, normal, force, mu]).all()
                        or abs(np.linalg.norm(normal)-1.) > 1e-4 or mu < 0.):
                    raise ValueError('Support contacts require finite measured points, unit normals, friction and forces')
                if body not in [side+'_ankle_roll_link' for side in support]:
                    raise ValueError('Support contacts must belong to the selected registered feet')
                contacts.append((body, point.copy(), normal.copy(), float(mu), force.copy()))
            contacts = tuple(contacts)
        self.support_contacts = contacts
        if self.reference is None or self.support_geometry != support_geometry:
            self._floor_frames = {}
        self.support_geometry = support_geometry
        if contacts is not None:
            for side in support:
                body = side+'_ankle_roll_link'
                rows = [c for c in contacts if c[0] == body]
                if rows:
                    self._floor_frames[body] = (rows[0][2].copy(), min(c[3] for c in rows))
        self.scope = scope
        self.indices = (self.full_indices.copy() if scope == 'full' else
                        [i for i,n in enumerate(self.names) if n.endswith(('_hip_pitch_joint', '_knee_joint')) or n=='waist_pitch_joint'])
        self.reference = root.copy(), joints.copy(), velocity.copy(), tuple(support)
        self._cached_tick = None
        self._transition = None

    def clear(self, time_s, transition_s=.6):
        if transition_s < 0. or not np.isfinite(transition_s):
            raise ValueError('Stance handoff duration must be finite and nonnegative')
        self.reference = None
        self.loads = ()
        self.support_contacts = None
        self.allocation = None
        self._floor_frames = {}
        self._transition = ((float(time_s), float(transition_s), self.last) if self.last and transition_s else None)

    def _gravity_support(self, obs):
        import mujoco
        root, joints, _, support = self.reference
        m, d = self.model, self.data
        d.qpos[:] = m.qpos0
        d.qpos[:7] = obs['floating_base_pose']
        d.qpos[self.qadr] = obs['body_q']
        d.qvel[:] = 0.
        mujoco.mj_forward(m, d)
        self.load_generalized = np.zeros(m.nv)
        for body, point, force in self.loads:
            jp = np.zeros((3, m.nv))
            mujoco.mj_jac(m, d, jp, None, point, m.body(body).id)
            # The object pushes back on the robot. Counter that measured
            # reaction through motors and include its load in foot balance.
            self.load_generalized += jp.T@force
        required = d.qfrc_bias+self.load_generalized
        if self.support_contacts is not None:
            contacts = self.support_contacts
            if self.support_geometry == 'registered_soles':
                # Planned finite support, not a claim that every sphere is
                # currently touching. Ankle PD must plant the soles physically.
                # Reuse measured floor normals/materials, retaining the last
                # observation across transient unloading during this stance.
                planned = []
                for side in support:
                    body = side+'_ankle_roll_link'
                    if body not in self._floor_frames:
                        planned = []
                        break
                    normal, mu = self._floor_frames[body]
                    bid = m.body(body).id
                    geoms = np.flatnonzero((m.geom_bodyid == bid) & ((m.geom_contype != 0) | (m.geom_conaffinity != 0)))
                    if not len(geoms) or np.any(m.geom_type[geoms] != mujoco.mjtGeom.mjGEOM_SPHERE):
                        planned = []
                        break
                    for g in geoms:
                        point = d.geom_xpos[g]-m.geom_size[g, 0]*normal
                        planned.append((body, point, normal, mu, np.zeros(3)))
                contacts = tuple((b,p,n,mu,required[:3]/len(planned)) for b,p,n,mu,_ in planned)
            jacobians = []
            for body, point, normal, mu, force in contacts:
                jp = np.zeros((3, m.nv))
                mujoco.mj_jac(m, d, jp, None, point, m.body(body).id)
                jacobians.append(jp)
            diagnostics = {}
            forces = point_support_forces(jacobians, required,
                        [c[2] for c in contacts], [c[3] for c in contacts],
                        [c[4] for c in contacts], diagnostics=diagnostics)
            self.allocation = dict(mode=('registered_sole_support' if self.support_geometry == 'registered_soles'
                                         else 'measured_point_support') if forces is not None else 'native_fallback',
                support_geometry=self.support_geometry,
                contacts=[dict(body=b, point_world_m=p, normal_world=n, friction=mu, force_reference_world_n=f)
                          for b,p,n,mu,f in contacts], force_allocated_world_n=forces,
                measured_floor_contacts=[dict(body=b,point_world_m=p,normal_world=n,friction=mu,force_on_robot_world_n=f)
                                         for b,p,n,mu,f in self.support_contacts],
                solver=diagnostics)
            if forces is None:
                return None, None
            wrenches = np.zeros((len(support), 6))
            for contact, force in zip(contacts, forces):
                body, point = contact[:2]
                i = support.index(body.removesuffix('_ankle_roll_link'))
                wrenches[i, :3] += force
                wrenches[i, 3:] += np.cross(point-d.xpos[m.body(body).id], force)
            generalized = sum((j.T@f for j,f in zip(jacobians, forces)), start=np.zeros(m.nv))
            return required-generalized, wrenches
        self.allocation = None
        jacobians = []
        for side in support:
            jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
            mujoco.mj_jacBody(m, d, jp, jr, m.body(side+'_ankle_roll_link').id)
            jacobians.append(np.vstack([jp, jr]))
        wrenches = balanced_support_wrenches(jacobians, required)
        generalized = sum((j.T@f for j, f in zip(jacobians, wrenches)), start=np.zeros(m.nv))
        return required-generalized, wrenches

    def apply(self, commands, obs, low_cmd, limits, *, policy_tick, time_s):
        if self.reference is None:
            if self._transition is None:
                return
            start, duration, previous = self._transition
            t = np.clip((time_s-start)/duration, 0., 1.)
            u = t**3*(10.-15.*t+6.*t*t)
            applied = {}
            for name, row in previous.items():
                commands[name] = float(np.clip((1.-u)*row['tau']+u*commands[name], -limits[name], limits[name]))
                applied[name] = dict(tau=commands[name], native_blend=float(u), mode='native_handoff')
            self.last = applied
            if t >= 1.:
                self._transition = None
                self.last = None
            return
        if self._cached_tick != policy_tick:
            self._feedforward, self.wrenches = self._gravity_support(obs)
            self._cached_tick = policy_tick
        if self._feedforward is None:
            self.last = None
            notice = 'Finite sole support cannot balance the quasistatic load; retaining native leg/waist commands.'
            if notice != self._last_notice:
                print(notice, flush=True)
            self._last_notice = notice
            return
        self._last_notice = None
        root, q, dq, _ = self.reference
        measured = np.asarray(obs['floating_base_pose'])
        error = (Rotation.from_quat(root[[4, 5, 6, 3]]).inv()*
                 Rotation.from_quat(measured[[4, 5, 6, 3]])).as_rotvec()
        balance = 2.*error+.2*np.asarray(obs['floating_base_vel'])[3:]
        applied = {}
        for i in self.indices:
            name = self.names[i]; motor = low_cmd.motor_cmd[i]
            gravity = float(self._feedforward[self.dofs[i]])
            correction = balance[1] if '_ankle_pitch_' in name else balance[0] if '_ankle_roll_' in name else 0.
            joint = self.model.joint(name)
            target = float(np.clip(q[i]+correction, *joint.range))
            torque = gravity+motor.kp*(target-obs['body_q'][i])+motor.kd*(dq[i]-obs['body_dq'][i])
            if not np.isfinite([torque, motor.kp, motor.kd, limits[name]]).all():
                raise ValueError(f'Nonfinite stance torque: {name}')
            commands[name] = float(np.clip(torque, -limits[name], limits[name]))
            applied[name] = dict(q=target, q_nominal=float(q[i]), balance_correction_rad=float(target-q[i]),
                                 dq=float(dq[i]), tau=commands[name],
                                 tau_gravity_support=gravity,
                                 tau_measured_load=float(self.load_generalized[self.dofs[i]]))
        self.last = applied
