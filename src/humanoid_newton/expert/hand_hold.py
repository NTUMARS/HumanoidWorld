"""Measured hand-pose holding through SONIC joint references, without motor overrides.

Capture an already reached pose, then compensate measured base/waist/body drift
while another arm moves or the expert stops/closes. Acquisition targets stay
in the world. After a confirmed loaded grasp, the caller may explicitly retarget
the captured hands for object transport. The caller owns enclosure/contact
checks, collision validation and retention throughout that motion.
"""
import numpy as np

from humanoid_newton.env.robot import UPPER_BODY
from .reach import (ARM_ACCEL, ARM_OMEGA, ARM_SPEED, BIAS_ALPHA, BIAS_LIMIT_RAD,
                    CORRECT_EVERY, arm_joint_names, dls_step, pose_error, pose7)


class ForwardLeanReference:
    """Blend waist pitch on a retained upper-body command; never write hand closure or physics."""

    def __init__(self, reference, angle_rad, duration_s):
        self.reference = np.asarray(reference, float).copy()
        if (self.reference.shape != (len(UPPER_BODY),) or not np.isfinite(self.reference).all()
                or not np.isfinite([angle_rad, duration_s]).all() or angle_rad < 0 or duration_s <= 0):
            raise ValueError('Forward lean needs a finite upper-body reference, nonnegative angle and positive duration')
        self.angle, self.duration = float(angle_rad), float(duration_s)
        self.index = UPPER_BODY.index('waist_pitch_joint')
        self.start, self.origin, self.target = 0., 0., 0.

    def sample(self, now, active):
        u = float(np.clip((now-self.start)/self.duration, 0., 1.))
        blend = u**3*(10.-15.*u+6.*u*u)
        value = self.origin+(self.target-self.origin)*blend
        target = self.angle if active else 0.
        if target != self.target:
            self.start, self.origin, self.target = float(now), value, target
            u = 0.
        velocity = (self.target-self.origin)*30.*u*u*(1.-u)**2/self.duration
        q, dq = self.reference.copy(), np.zeros_like(self.reference)
        q[self.index] += value
        dq[self.index] = velocity
        return q, dq


class HandPoseHold:
    """Correct only captured arms in a named SONIC upper-body reference.

    Measured base/waist changes are compensated by kinematic feedforward. A
    slower filtered integral corrects persistent policy tracking offsets.
    Feedback smoothing reuses the standing reach executor's limits. These
    bound reference changes, not physical motor gains, torque or object motion.
    The captured command is an absolute anchor so an already corrected packet
    can be supplied again without accumulating that correction a second time.
    """

    def __init__(self, kinematics, *, dt_s=.02, time_scale=1., residual_gain=.05, error_filter_s=.5,
                 correction_filter_s=None):
        if not np.isfinite([dt_s, time_scale, residual_gain, error_filter_s]).all() or (
                dt_s <= 0. or time_scale < 1. or residual_gain < 0. or error_filter_s <= 0.):
            raise ValueError('Hand holding needs a positive control period and time scale >= 1')
        self.kin = kinematics
        self.dt, self.scale = float(dt_s), float(time_scale)
        if correction_filter_s is not None and (not np.isfinite(correction_filter_s) or correction_filter_s <= 0.):
            raise ValueError('Hand correction filter time must be finite and positive')
        self.correction_alpha = (1.-(1.-BIAS_ALPHA)**(1./self.scale) if correction_filter_s is None
                                 else -np.expm1(-self.dt/(correction_filter_s*self.scale)))
        self.hands, self.trace = {}, []
        self.period = 0
        self.residual_gain, self.error_filter_s = float(residual_gain), float(error_filter_s)

    def capture(self, side, base_pose, joints, reference, *, control_point_h,
                free_twist_axis_h=None, preferred_joints=None):
        names = arm_joint_names(side)
        self.kin.set(base_pose, joints)
        position, rotation = self.kin.hand_pose(side)
        point = np.asarray(control_point_h, float)
        if point.shape != (3,) or not np.isfinite(point).all():
            raise ValueError('Hand holding needs a finite hand-local control point')
        ids = [UPPER_BODY.index(n) for n in names]
        anchor = np.asarray(reference, float)[ids].copy()
        measured = np.array([joints[n] for n in names], float)
        limits = np.array([self.kin.model.joint(n).range for n in names])
        self.hands[side] = dict(names=names, ids=ids, position=position, rotation=rotation, point=point.copy(),
            anchor=anchor, measured_anchor=measured, ik=measured.copy(), limits=limits,
            nominal=measured.copy(), nominal_applied=measured.copy(),
            moving=False, pose_nominal=False, previous_target=anchor.copy(),
            bias=np.zeros(7), filtered_error=np.zeros(6), applied=np.zeros(7), x=anchor.copy(), v=np.zeros(7))
        hand = self.hands[side]
        axis = None if free_twist_axis_h is None else np.asarray(free_twist_axis_h, float)
        if axis is not None and (axis.shape != (3,) or not np.isfinite(axis).all() or np.linalg.norm(axis) == 0.):
            raise ValueError('A free twist needs a finite nonzero hand-local axis')
        hand['free_axis'] = None if axis is None else axis/np.linalg.norm(axis)
        posture = dict(preferred_joints or {})
        if any(n not in names or not np.isfinite(v) for n, v in posture.items()):
            raise ValueError('Hand hold posture must name finite joints of the captured arm')
        hand['posture'] = posture
        return dict(hand_world_xyz_xyzw=pose7(position, rotation), control_point_h=point.copy(),
                    reference_joints=dict(zip(names, anchor)))

    @staticmethod
    def _rotation_weights(hand):
        if hand['free_axis'] is None:
            return np.eye(3)
        axis = hand['rotation']@hand['free_axis']
        return np.eye(3)-np.outer(axis, axis)

    def retarget(self, side, position, rotation, nominal_joints=None):
        """Follow a world pose with supplied joints or a smoothed IK nominal.

        Intended pose motion stays separate from bounded residual tracking
        correction. Both modes preserve the existing reference slew limits.
        """
        p, r = np.asarray(position, float), np.asarray(rotation, float)
        q = None if nominal_joints is None else np.asarray(nominal_joints, float)
        if (p.shape != (3,) or r.shape != (3, 3) or
                not all(np.isfinite(v).all() for v in (p, r)) or
                (q is not None and (q.shape != (7,) or not np.isfinite(q).all()))):
            raise ValueError('Retargeting needs a world pose and optionally seven nominal arm joints')
        hand = self.hands[side]
        if q is not None:
            hand['ik'] += q-hand['nominal']
            hand['nominal'] = q.copy()
        elif not hand['pose_nominal']:
            # Absorb the previous IK feedforward without jumping the existing
            # reference when switching from a fixed hold to a pose trajectory.
            hand['nominal_applied'] = hand['nominal']+hand['applied']
            hand['applied'] = np.zeros(7)
        hand.update(position=p.copy(), rotation=r.copy(), moving=True, pose_nominal=q is None)

    def solve_reference(self, side, base_pose, joints):
        """Solve the captured task with the same optional free-axis posture prior."""
        hand = self.hands[side]
        self.kin.set(base_pose, joints)
        rotation_weights = self._rotation_weights(hand)
        for _ in range(6):
            self.kin.set(joints=dict(zip(hand['names'], hand['ik'])))
            ik_error = pose_error(hand['position'], hand['rotation'], *self.kin.hand_pose(side),
                                  control_point_h=hand['point'])
            jac = self.kin.jacobian(f'{side}_hand_base_link', hand['names'], point_h=hand['point'])
            ik_error[3:] = rotation_weights@ik_error[3:]
            jac[3:] = rotation_weights@jac[3:]
            step = dls_step(jac, ik_error)
            if hand['posture']:
                prior = np.array([hand['posture'].get(n, hand['ik'][i])-hand['ik'][i]
                                  for i, n in enumerate(hand['names'])])
                step += .2*(np.eye(7)-np.linalg.pinv(jac)@jac)@prior
            hand['ik'] = np.clip(hand['ik']+step,
                                 hand['limits'][:, 0], hand['limits'][:, 1])
        return hand['ik'].copy()

    def correct(self, base_pose, joints, reference, velocity):
        """Return corrected 17-joint references and optional 10 Hz measured telemetry."""
        q, dq = np.asarray(reference, float).copy(), np.asarray(velocity, float).copy()
        if q.shape != (len(UPPER_BODY),) or dq.shape != q.shape:
            raise ValueError('Hand holding takes the shared named SONIC upper-body vector')
        sampled, telemetry = self.period % CORRECT_EVERY == 0, {}
        for side, hand in self.hands.items():
            self.kin.set(base_pose, joints)
            p, r = self.kin.hand_pose(side)
            error = pose_error(hand['position'], hand['rotation'], p, r, control_point_h=hand['point'])
            rotation_weights = self._rotation_weights(hand)
            error[3:] = rotation_weights@error[3:]
            error_alpha = 1.-np.exp(-self.dt/self.error_filter_s)
            hand['filtered_error'] += error_alpha*(error-hand['filtered_error'])
            if sampled:
                jac = self.kin.jacobian(f'{side}_hand_base_link', hand['names'], point_h=hand['point'])
                jac[3:] = rotation_weights@jac[3:]
                hand['bias'] = np.clip(hand['bias']+self.residual_gain/self.scale*dls_step(jac, hand['filtered_error']),
                                       -BIAS_LIMIT_RAD, BIAS_LIMIT_RAD)
            # Solve against the current measured torso while preserving the
            # captured command-to-measured offset. Unlike fast integration of
            # actual arm error, this does not chase delayed SONIC arm motion.
            self.solve_reference(side, base_pose, joints)
            if hand['pose_nominal']:
                # A pose-only trajectory still needs a moving nominal joint
                # reference. Its intended motion is not bounded tracking error.
                hand['nominal'] = hand['ik'].copy()
                # Preserve the original feedforward bandwidth. Sending raw
                # measured-torso IK here would add a faster control path.
                hand['nominal_applied'] += (1.-(1.-BIAS_ALPHA)**(1./self.scale))*(
                    hand['nominal']-hand['nominal_applied'])
                feedforward = hand['nominal']-hand['measured_anchor']
                correction = np.clip(hand['bias'], -BIAS_LIMIT_RAD, BIAS_LIMIT_RAD)
            else:
                feedforward = hand['ik']-hand['nominal']
                correction = np.clip(feedforward+hand['bias'], -BIAS_LIMIT_RAD, BIAS_LIMIT_RAD)
            hand['applied'] += self.correction_alpha*(correction-hand['applied'])
            nominal = hand['nominal_applied'] if hand['pose_nominal'] else hand['nominal']
            target = np.clip(hand['anchor']+nominal-hand['measured_anchor']+hand['applied'],
                             hand['limits'][:, 0], hand['limits'][:, 1])
            omega, speed, accel = ARM_OMEGA/self.scale, ARM_SPEED/self.scale, ARM_ACCEL/self.scale**2
            feed = np.clip((target-hand['previous_target'])/self.dt, -speed, speed) if hand['moving'] else np.zeros(7)
            acceleration = np.clip(omega**2*(target-hand['x'])+2.*omega*(feed-hand['v']), -accel, accel)
            hand['previous_target'] = target.copy()
            hand['v'] = np.clip(hand['v']+acceleration*self.dt, -speed, speed)
            candidate = hand['x']+hand['v']*self.dt
            hand['x'] = np.clip(candidate, hand['limits'][:, 0], hand['limits'][:, 1])
            hand['v'][hand['x'] != candidate] = 0.
            q[hand['ids']], dq[hand['ids']] = hand['x'], hand['v']
            if sampled:
                telemetry[side] = dict(position_error_m=float(np.linalg.norm(error[:3])),
                    rotation_error_rad=float(np.linalg.norm(error[3:])),
                    max_bias_rad=float(np.abs(hand['applied']).max()), command=hand['x'].copy(),
                    reference_mode='pose_nominal' if hand['pose_nominal'] else 'planned_joints_or_hold',
                    feedforward_rad=feedforward.copy(), residual_bias_rad=hand['bias'].copy(),
                    filtered_position_error_m=float(np.linalg.norm(hand['filtered_error'][:3])))
        self.period += 1
        return q, dq, telemetry if sampled else None

    def release(self, side):
        """Return one arm to its planner without issuing a new motor/hand command."""
        self.hands.pop(side, None)
