"""Experimental streamed arm PD with canonical-model gravity, derived from sonic_upper_body.

SONIC continues to observe the whole robot and control legs/waist by default. An
explicit transport option controls waist motors after the native handoff blend,
yielding to active stance references. This override
uses its received gains and the registered motor limits; no motor tuning occurs.
The CPU model is a gravity/Jacobian oracle, never a second physics integration.
"""
import numpy as np


class ArmReferencePD:
    def __init__(self, model, names, reference_names):
        import mujoco
        self.model, self.data = model, mujoco.MjData(model)
        self.policy_data = mujoco.MjData(model)
        self.grip_geometry = None
        self._capture_grip = False
        self._projection_tick, self._projected_policy = None, None
        self.last_projection = None
        self.names = list(names)
        self.reference_names = list(reference_names)
        self.arm = [i for i, n in enumerate(names) if any(x in n for x in ('_shoulder_', '_elbow_', '_wrist_'))]
        self.waist = [i for i, n in enumerate(names) if n.startswith('waist_')]
        self.waist_reference_enabled = False
        self.waist_contact_loads = ()
        self.last_waist = None
        self.qadr = [int(model.joint(n).qposadr[0]) for n in names]
        self.dofs = [int(model.joint(names[i]).dofadr[0]) for i in self.arm]
        self.hands = {side: [model.joint(int(j)).name for j in model.actuator_trnid[:, 0]
                             if model.joint(int(j)).name.startswith(side+'_hand_')]
                      for side in ('left', 'right')}
        self.contact_forces = {}
        self.contact_bodies = {}
        self.payload_support = {}
        self.aperture_compliance = False
        self.aperture_preserve_wrists = False
        self.policy_blend = 0.
        self.policy_wrist_blend = None
        self.empty_wrist_reference = None
        self.empty_arm_transition_s = 0.
        self._empty_transition = None
        self.reference_friction = {}
        self.reference_acceleration = {}
        self._reference_mass_matrix = None
        self.last, self.last_forces = None, {}

    def set_reference_acceleration(self, acceleration=None):
        """Explicit planned arm accelerations for opt-in canonical inertia feed-forward."""
        acceleration = {} if acceleration is None else acceleration
        allowed = {self.names[i] for i in self.arm}
        if not set(acceleration) <= allowed:
            raise ValueError('Reference acceleration may only name registered arm joints')
        values = {name:float(value) for name,value in acceleration.items()}
        if not all(np.isfinite(value) for value in values.values()):
            raise ValueError('Nonfinite arm reference acceleration')
        self.reference_acceleration = values

    def set_reference_friction(self, parameters):
        """Opt-in motor feed-forward for streamed joints; never changes passive friction."""
        allowed = {self.names[i] for i in self.arm}
        if not set(parameters) <= allowed:
            raise ValueError('Reference friction may only name registered arm joints')
        copied = {}
        for name, values in parameters.items():
            values = tuple(float(v) for v in values)
            if (len(values) != 3 or not np.isfinite(values).all()
                    or min(values[:2]) < 0. or values[2] <= 0.):
                raise ValueError(f'Invalid reference friction parameters: {name}')
            copied[name] = values
        self.reference_friction = copied

    def set_contact_force(self, side, force_world, point_world, *, body=None):
        """Motor feed-forward J(point)^T F; this never applies a body/object force."""
        if side not in self.hands:
            raise ValueError(f'Unknown hand: {side}')
        force, point = np.asarray(force_world, float), np.asarray(point_world, float)
        if force.shape != (3,) or point.shape != (3,) or not np.isfinite([force, point]).all():
            raise ValueError('Contact force and point require finite world xyz vectors')
        body = body or side+'_hand_base_link'
        if not (body == side+'_elbow_link' or body.startswith((side+'_wrist_', side+'_hand_'))):
            raise ValueError('Contact Jacobian must belong to the same registered distal arm')
        self.model.body(body)  # Resolve before mutating the live reference.
        self.contact_forces[side] = (force.copy(), point.copy())
        self.contact_bodies[side] = body

    def set_payload_support(self, side, force_world):
        """Additional arm-motor load compensation at an existing measured contact point."""
        force = np.asarray(force_world, float)
        if side not in self.hands or force.shape != (3,) or not np.isfinite(force).all():
            raise ValueError('Payload support requires a known hand and finite world xyz force')
        self.payload_support[side] = force.copy()

    def set_waist_reference(self, enabled, *, loads=()):
        """Opt-in waist motor references with actual robot-on-object point loads."""
        measured = []
        for body, point, force in loads:
            point, force = np.asarray(point, float), np.asarray(force, float)
            if point.shape != (3,) or force.shape != (3,) or not np.isfinite([point, force]).all():
                raise ValueError('Waist loads require finite world point/force vectors')
            self.model.body(body)
            measured.append((body, point.copy(), force.copy()))
        self.waist_reference_enabled = bool(enabled)
        self.waist_contact_loads = tuple(measured) if enabled else ()
        if not enabled:
            self.last_waist = None

    def apply_waist(self, commands, obs, low_cmd, limits, reference, *, active=True):
        """Run after apply/stance blend; a full stance reference takes precedence.

        Reuse the canonical model state prepared by apply. Only three waist
        motors change; there is no body wrench or synthetic foot support.
        """
        if not self.waist_reference_enabled or not active or reference is None:
            self.last_waist = None
            return
        import mujoco
        refs = dict(zip(self.reference_names, zip(*reference), strict=True))
        load_torque = np.zeros(self.model.nv)
        for body, point, force in self.waist_contact_loads:
            jac = np.zeros((3, self.model.nv))
            mujoco.mj_jac(self.model, self.data, jac, None, point, self.model.body(body).id)
            load_torque += jac.T@force
        applied = {}
        for i in self.waist:
            name = self.names[i]
            joint = self.model.joint(name)
            dof = int(joint.dofadr[0])
            q, dq = refs[name]
            target = float(np.clip(q, *joint.range))
            motor = low_cmd.motor_cmd[i]
            gravity, load = float(self.data.qfrc_bias[dof]), float(load_torque[dof])
            tau = gravity+load+motor.kp*(target-obs['body_q'][i])+motor.kd*(dq-obs['body_dq'][i])
            if not np.isfinite([tau, target, dq, motor.kp, motor.kd, limits[name]]).all():
                raise ValueError(f'Nonfinite waist reference: {name}')
            commands[name] = float(np.clip(tau, -limits[name], limits[name]))
            applied[name] = dict(q=target, dq=float(dq), tau=commands[name],
                tau_gravity=gravity, tau_measured_load=load,
                controller='received_gain_waist_reference_pd')
        self.last_waist = applied

    def set_grip_coupling(self, enabled):
        """Couple only arm references; never constrain an object or physical body."""
        self._capture_grip = bool(enabled)
        self.grip_geometry = None
        self._projection_tick = None
        self._projected_policy = None

    def _coupled_policy_fixed_wrists(self, low_cmd, refs, policy_tick):
        """Project native shoulder/elbow motion onto the retained two-hand chain.

        Fixed wrist references remain the motor targets. Only robot FK and
        native collision geometry are evaluated; no object state is constrained.
        """
        import mujoco
        from scipy.optimize import least_squares
        from scipy.spatial.transform import Rotation
        m, d = self.model, self.policy_data
        d.qpos[:] = self.data.qpos
        free = [i for i in self.arm if '_wrist_' not in self.names[i]]
        wrists = [i for i in self.arm if '_wrist_' in self.names[i]]
        for i in wrists:
            d.qpos[self.qadr[i]] = refs[self.names[i]][0]
        ranges = np.array([m.joint(self.names[i]).range for i in free])
        native = np.array([low_cmd.motor_cmd[i].q for i in free])
        reference = np.array([refs[self.names[i]][0] for i in free])
        seed = np.array([(self._projected_policy or {}).get(i, self.data.qpos[self.qadr[i]]) for i in free])
        left, right = [m.body(side+'_hand_base_link').id for side in ('left', 'right')]
        local_p, local_r = self.grip_geometry['right']
        def residual(x):
            d.qpos[[self.qadr[i] for i in free]] = x
            mujoco.mj_kinematics(m, d)
            lr, rr = d.xmat[left].reshape(3, 3), d.xmat[right].reshape(3, 3)
            return np.r_[100*(lr.T@(d.xpos[right]-d.xpos[left])-local_p),
                         10*Rotation.from_matrix((lr.T@rr)@local_r.T).as_rotvec(),
                         .1*(x-native), .02*(x-reference)]
        solved = least_squares(residual, np.clip(seed, ranges[:, 0]+1e-6, ranges[:, 1]-1e-6),
                               bounds=(ranges[:, 0]+1e-6, ranges[:, 1]-1e-6), max_nfev=50)
        error = residual(solved.x)
        mujoco.mj_forward(m, d)
        baseline = {tuple(sorted((int(c.geom1), int(c.geom2)))): float(c.dist) for c in self.data.contact}
        collisions = [float(c.dist) for c in d.contact
                      if c.dist < min(0., baseline.get(tuple(sorted((int(c.geom1), int(c.geom2)))), 0.))-1e-5]
        ep, er = float(np.linalg.norm(error[:3])/100), float(np.linalg.norm(error[3:6])/10)
        accepted = ep < .002 and er < .02 and not collisions
        result = {i: float(d.qpos[self.qadr[i]]) for i in self.arm}
        if not accepted:
            result = dict(self._projected_policy or {i: refs[self.names[i]][0] for i in self.arm})
            result.update({i: refs[self.names[i]][0] for i in wrists})
        self.last_projection = dict(accepted=accepted, mode='fixed_wrist_closed_chain',
            errors=dict(pair_position_m=ep, pair_rotation_rad=er),
            minimum_new_collision_m=min(collisions, default=None))
        self._projected_policy, self._projection_tick = result, policy_tick
        return result

    def _coupled_policy_targets(self, low_cmd, refs, policy_tick):
        import mujoco
        from scipy.spatial.transform import Rotation
        if policy_tick is not None and policy_tick == self._projection_tick:
            return self._projected_policy
        if self.policy_wrist_blend == 0.:
            return self._coupled_policy_fixed_wrists(low_cmd, refs, policy_tick)
        m, d = self.model, self.policy_data
        d.qpos[:] = self.data.qpos
        native = {i: float(low_cmd.motor_cmd[i].q) for i in self.arm}
        for i, value in native.items():
            d.qpos[self.qadr[i]] = value
        mujoco.mj_forward(m, d)
        candidates = []
        for side, (local_p, local_r) in self.grip_geometry.items():
            body = m.body(side+'_hand_base_link').id
            rotation = d.xmat[body].reshape(3, 3)@local_r.T
            candidates.append((d.xpos[body]-rotation@local_p, rotation))
        position = np.mean([x[0] for x in candidates], axis=0)
        quaternion = Rotation.from_matrix(np.array([x[1] for x in candidates])).as_quat()
        if quaternion[0]@quaternion[1] < 0.:
            quaternion[1] *= -1.
        rotation = Rotation.from_quat(quaternion.sum(axis=0)).as_matrix()
        # Seed at the preceding projected pose for a continuous redundant branch.
        if self._projected_policy is not None:
            for i, value in self._projected_policy.items():
                d.qpos[self.qadr[i]] = value
        else:
            d.qpos[:] = self.data.qpos
        result, errors = {}, {}
        for side, (local_p, local_r) in self.grip_geometry.items():
            body = m.body(side+'_hand_base_link').id
            indices = [i for i in self.arm if self.names[i].startswith(side+'_')]
            dofs = [int(m.joint(self.names[i]).dofadr[0]) for i in indices]
            target_p, target_r = position+rotation@local_p, rotation@local_r
            ranges = np.array([m.joint(self.names[i]).range for i in indices])
            for _ in range(18):
                mujoco.mj_forward(m, d)
                error = np.r_[target_p-d.xpos[body],
                              Rotation.from_matrix(target_r@d.xmat[body].reshape(3, 3).T).as_rotvec()]
                if np.linalg.norm(error[:3]) < 1e-5 and np.linalg.norm(error[3:]) < 1e-4:
                    break
                jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
                mujoco.mj_jacBody(m, d, jp, jr, body)
                jac = np.vstack((jp[:, dofs], jr[:, dofs]))
                step = jac.T@np.linalg.solve(jac@jac.T+1e-4*np.eye(6), error)
                q = np.array([d.qpos[self.qadr[i]] for i in indices])
                for i, value in zip(indices, np.clip(q+step, ranges[:, 0], ranges[:, 1])):
                    d.qpos[self.qadr[i]] = value
            mujoco.mj_forward(m, d)
            ep = float(np.linalg.norm(target_p-d.xpos[body]))
            er = float(Rotation.from_matrix(target_r@d.xmat[body].reshape(3, 3).T).magnitude())
            errors[side] = dict(position_m=ep, rotation_rad=er)
            result.update({i: float(d.qpos[self.qadr[i]]) for i in indices})
        # An unreachable proposal keeps the preceding coupled reference; it does
        # not independently peel one hand away from a retained object.
        accepted = all(e['position_m'] < .002 and e['rotation_rad'] < .02 for e in errors.values())
        if not accepted:
            result = self._projected_policy or {i: float(self.data.qpos[self.qadr[i]]) for i in self.arm}
        self.last_projection = dict(accepted=accepted, errors=errors)
        self._projected_policy, self._projection_tick = result, policy_tick
        return result

    def clear_contact_forces(self):
        self.contact_forces.clear()
        self.contact_bodies.clear()
        self.payload_support.clear()
        self.reference_friction.clear()
        self.reference_acceleration.clear()
        self.set_waist_reference(False)
        self.set_grip_coupling(False)
        self.aperture_compliance = False

    def apply(self, commands, obs, low_cmd, limits, reference, *, policy_tick=None, time_s=None):
        empty_wrists=reference is None and self.empty_wrist_reference is not None
        if not empty_wrists:self._empty_transition=None
        if reference is None and not empty_wrists:
            self.last, self.last_forces = None, {}
            return
        import mujoco
        if empty_wrists:refs={}
        else:
            qref, dqref = reference
            refs = dict(zip(self.reference_names, zip(qref, dqref), strict=True))
        d = self.data
        d.qpos[:7] = obs['floating_base_pose']
        d.qpos[self.qadr] = obs['body_q']
        for side, names in self.hands.items():
            if side+'_hand_q' in obs:
                for name, value in zip(names, obs[side+'_hand_q'], strict=True):
                    d.qpos[int(self.model.joint(name).qposadr[0])] = value
        for e in range(self.model.neq):
            if self.model.eq_type[e] == mujoco.mjtEq.mjEQ_JOINT and self.model.eq_obj2id[e] >= 0:
                follower, leader = self.model.eq_obj1id[e], self.model.eq_obj2id[e]
                value = d.qpos[self.model.jnt_qposadr[leader]]
                d.qpos[self.model.jnt_qposadr[follower]] = sum(c*value**k for k, c in enumerate(self.model.eq_data[e, :5]))
        d.qvel[:] = 0.
        mujoco.mj_forward(self.model, d)
        if empty_wrists:
            applied={}
            if (self._empty_transition is None and self.empty_arm_transition_s>0. and time_s is not None
                    and self.last and all(self.names[i] in self.last for i in self.arm)):
                self._empty_transition=(float(time_s),{name:row['tau'] for name,row in self.last.items()})
            if self._empty_transition is not None:
                start,previous=self._empty_transition
                t=float(np.clip((time_s-start)/self.empty_arm_transition_s,0.,1.))
                blend=t**3*(10.-15.*t+6.*t*t)
                if t<1.:
                    for i in self.arm:
                        name=self.names[i]
                        if name.endswith(('_wrist_pitch_joint','_wrist_yaw_joint')):continue
                        native=commands[name]
                        tau=(1.-blend)*previous[name]+blend*native
                        if not np.isfinite([tau,native,limits[name]]).all():
                            raise ValueError(f'Nonfinite empty arm handoff: {name}')
                        commands[name]=float(np.clip(tau,-limits[name],limits[name]))
                        applied[name]=dict(tau=commands[name],mode='empty_arm_handoff',native_blend=blend)
            for i,dof in zip(self.arm,self.dofs):
                name=self.names[i]
                if name.endswith('_wrist_pitch_joint'):index=0
                elif name.endswith('_wrist_yaw_joint'):index=1
                else:continue
                q=float(self.empty_wrist_reference[index]);motor=low_cmd.motor_cmd[i]
                tau=d.qfrc_bias[dof]+motor.kp*(q-obs['body_q'][i])-motor.kd*obs['body_dq'][i]
                if not np.isfinite([tau,q,motor.kp,motor.kd,limits[name]]).all():
                    raise ValueError(f'Nonfinite empty wrist reference: {name}')
                commands[name]=float(np.clip(tau,-limits[name],limits[name]))
                applied[name]=dict(q=q,dq=0.,tau=commands[name],mode='empty_wrist_reference')
            self.last,self.last_forces=applied,{}
            return
        if self._capture_grip:
            left = self.model.body('left_hand_base_link').id
            p0, r0 = d.xpos[left].copy(), d.xmat[left].reshape(3, 3).copy()
            self.grip_geometry = {}
            for side in self.hands:
                body = self.model.body(side+'_hand_base_link').id
                self.grip_geometry[side] = (r0.T@(d.xpos[body]-p0), r0.T@d.xmat[body].reshape(3, 3))
            self._capture_grip = False
        feedforward = np.zeros(self.model.nv)
        support_torque = np.zeros(self.model.nv)
        self.last_forces = {}
        for side, (force, point) in self.contact_forces.items():
            jp = np.zeros((3, self.model.nv))
            body = self.contact_bodies.get(side, side+'_hand_base_link')
            mujoco.mj_jac(self.model, d, jp, None, point, self.model.body(body).id)
            indices = [i for i, n in enumerate(self.names) if n.startswith(side+'_') and i in self.arm]
            dofs = [int(self.model.joint(self.names[i]).dofadr[0]) for i in indices]
            feedforward[dofs] += jp[:, dofs].T@force
            support = self.payload_support.get(side, np.zeros(3))
            support_torque[dofs] += jp[:, dofs].T@support
            self.last_forces[side] = dict(force_reference_world_n=force.tolist(), point_world_m=point.tolist(),
                                          payload_support_world_n=support.tolist(), body=body)
        blends = {i: (self.policy_wrist_blend if '_wrist_' in self.names[i]
                      and self.policy_wrist_blend is not None else self.policy_blend) for i in self.arm}
        projected = (self._coupled_policy_targets(low_cmd, refs, policy_tick)
                     if self.grip_geometry is not None and self.policy_blend > 0. else None)
        policy_targets = {i: projected[i] if projected is not None else
                          float(low_cmd.motor_cmd[i].q) if blends[i] else 0. for i in self.arm}
        position_torque = np.array([low_cmd.motor_cmd[i].kp*((1.-blends[i])*refs[self.names[i]][0]
                                    +(blends[i]*policy_targets[i] if blends[i] else 0.)-obs['body_q'][i])
                                    for i in self.arm])
        removed = np.zeros_like(position_torque)
        # The paired contact-force direction is the gradient of the internal
        # hand aperture. Leave that coordinate to force control while retaining
        # position control in the orthogonal arm coordinates. Gravity, damping
        # and the canonical final effort limits are unchanged.
        paired = len(self.contact_forces) == 2 and np.array_equal(
            self.contact_forces['left'][0], -self.contact_forces['right'][0])
        basis = feedforward[self.dofs].copy()
        if self.aperture_preserve_wrists:
            basis[[a for a, i in enumerate(self.arm) if '_wrist_' in self.names[i]]] = 0.
        norm2 = float(basis@basis)
        if self.aperture_compliance and paired and norm2 > 0.:
            removed = basis*float(basis@position_torque)/norm2
            position_torque -= removed
        inertia_ff = {}
        if self.reference_acceleration:
            acceleration = np.zeros(self.model.nv)
            active = {}
            for i,dof in zip(self.arm,self.dofs):
                name = self.names[i]
                if name in self.reference_acceleration and blends[i] == 0.:
                    acceleration[dof] = self.reference_acceleration[name]
                    active[name] = dof
            if active:
                if self._reference_mass_matrix is None:
                    self._reference_mass_matrix = np.empty((self.model.nv,self.model.nv))
                mujoco.mj_fullM(self.model,d,self._reference_mass_matrix)
                torque = self._reference_mass_matrix@acceleration
                # Only explicitly selected arm motors receive feed-forward.
                # Native legs/waist and the resting arm retain their own control.
                inertia_ff = {name:float(torque[dof]) for name,dof in active.items()}
        applied = {}
        for a, (i, dof) in enumerate(zip(self.arm, self.dofs)):
            name = self.names[i]
            blend = blends[i]
            q, dq = refs[name]
            motor = low_cmd.motor_cmd[i]
            bias = (1.-blend)*d.qfrc_bias[dof]+(blend*motor.tau if blend else 0.)
            velocity = (1.-blend)*dq+(blend*motor.dq if blend and projected is None else 0.)
            tau = feedforward[dof] + support_torque[dof] + bias + position_torque[a] + motor.kd*(velocity-obs['body_dq'][i])
            friction_ff = 0.
            if name in self.reference_friction and blend == 0.:
                from .joint_friction import friction_torque
                # Smooth reference model, not cancellation of solver constraints.
                # At zero reference velocity it contributes exactly zero.
                friction_ff = -friction_torque(float(dq), *self.reference_friction[name])
                tau += friction_ff
            if name in inertia_ff:
                tau += inertia_ff[name]
            if not np.isfinite([tau, q, dq, motor.kp, motor.kd, limits[name]]).all():
                raise ValueError(f'Nonfinite arm reference: {name}')
            commands[name] = float(np.clip(tau, -limits[name], limits[name]))
            applied[name] = dict(q=float(q), dq=float(dq), tau=commands[name], tau_contact_ff=float(feedforward[dof]), tau_payload_support=float(support_torque[dof]),
                                 tau_reference_friction_ff=float(friction_ff), kp=float(motor.kp), kd=float(motor.kd),
                                 ddq=float(self.reference_acceleration.get(name,0.)),
                                 tau_reference_inertia_ff=float(inertia_ff.get(name,0.)),
                                 tau_aperture_position_removed=float(removed[a]),
                                 policy_blend=float(blend), q_policy=float(policy_targets[i]) if blend else None,
                                 q_policy_raw=float(motor.q) if blend else None,
                                 grip_coupled=projected is not None)
        self.last = applied
