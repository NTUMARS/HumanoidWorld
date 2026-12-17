"""a30: put the held umbrella into the umbrella stand (079 home entrance).

Configuration: ``configs/tasks/a30.yaml``; start state ``configs/tasks/a30_initial_state.json`` (the source package's
scene/initial_state.json). Every reset settles the robot with the package's arm posture, places the umbrella in the
right fist from the measured wrist (the package's hand-relative pose) and closes the hand on the shaft before the
episode clock starts (not recorded). Expert: walk with the umbrella held (streamed arm, no arm swing) round the shoe
cabinet's south end to the stance, raise the umbrella (right-arm IK on the controller MJCF, closed loop on the
measured grasp), bring the tip over the stand's mouth, lower it to just above the rim, open the hand, lower the arm
and stand. Success: the umbrella tip inside the stand's bore, the umbrella leaning at most umbrella_tilt_max_deg, the
stand upright, the robot standing.
"""
import json
import math
from pathlib import Path

import numpy as np

from humanoid_newton.env.robot import CONTROL_STEPS, HAND_OPEN, UPPER_BODY, heading_vector
from humanoid_newton.env.task_env import TaskEnv, yaw_quat_wxyz
from humanoid_newton.expert import stand, walk_to
from humanoid_newton.expert.umbrella_arm import RIGHT_ARM, UmbrellaArmIK, pose_mat

HERE = Path(__file__).resolve()
REPO = HERE.parents[3]
STATE = json.loads((REPO / 'configs/tasks/a30_initial_state.json').read_text())
# grip: the umbrella along the fist's finger row, the start arm re-solved for it upright
_GRIP_PATH = REPO / 'configs/tasks/a30_grip.json'
GRIP = json.loads(_GRIP_PATH.read_text()) if _GRIP_PATH.exists() else None
DZ = 1.4585  # 079 USD world -> scene frame (assets/scenes/project/hws_079/asset.json)
# INSPIRE commands (INSPIRE_ORDER pinky, ring, middle, index, thumb_bend, thumb_rotation; 1 = open)
GRIP_READY = np.array([1., 1., 1., 1., 1., .12])     # open, thumb rotated across the palm
GRIP_CLOSED = np.array([0., 0., 0., 0., .05, .12])   # closes onto the shaft (the package's fist: about 0.1)
PLACE_S, CLOSE_S, HOLD_SETTLE_S = .8, .9, .6
WRIST = 'g1/right_wrist_yaw_link'


def _min_jerk(n):
    t = np.linspace(0., 1., n)
    return t ** 3 * (10 - 15 * t + 6 * t * t)


class a30(TaskEnv):  # noqa: N801 (RoboDojo rule: class name == task id)
    read_contacts = True

    # start state ------------------------------------------------------------------------------------------------
    def start_upper_body(self):
        joints = dict(STATE['joints'])
        if GRIP is not None and not self._ex().get('package_arm'):
            joints.update(GRIP['right_arm_start'])
        return np.array([joints[n] for n in UPPER_BODY], float)

    def _nominal_T_wu(self):
        if getattr(self, '_T_wu0', None) is None and GRIP is not None:
            self._T_wu0 = np.array(GRIP['T_wrist_umbrella'], float)
            self._T_wu0[:3, 3] += np.asarray(self._ex().get('grip_offset_wrist_m', [0., 0., 0.]), float)
        if getattr(self, '_T_wu0', None) is None:
            ik = self._ik()
            ik.set_state(np.array(STATE['robot_base_pos_world']) + [0, 0, DZ], STATE['robot_base_quat_wxyz'],
                         STATE['joints'])
            yaw = math.radians(STATE['umbrella_yaw_deg'])
            U = pose_mat(np.array(STATE['umbrella_pos_world']) + [0, 0, DZ], [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])
            self._T_wu0 = np.linalg.inv(ik.wrist_pose()) @ U
            # grip offset in the wrist frame (x along the hand, y towards the curled fingers, z along the finger row)
            self._T_wu0[:3, 3] += np.asarray(self._ex().get('grip_offset_wrist_m', [0., 0., 0.]), float)
        return self._T_wu0

    def _ex(self):
        import os
        ex = dict(self.config['expert'])
        if os.environ.get('A30_EXPERT_JSON'):  # iteration variants (parallel lanes); the recipe freezes in the yaml
            ex.update(json.loads(os.environ['A30_EXPERT_JSON']))
        return ex

    def _ik(self):
        if getattr(self, '_ik_solver', None) is None:
            self._ik_solver = UmbrellaArmIK(REPO)
        return self._ik_solver

    def _umbrella_label(self):
        return self._instance_root_label('umbrella')

    def _place_umbrella_in_hand(self):
        pos, quat = self.scene.body_pose(WRIST)
        U = pose_mat(pos, quat) @ self._nominal_T_wu()
        from scipy.spatial.transform import Rotation
        B = U @ self._umb_off
        xyzw = Rotation.from_matrix(B[:3, :3]).as_quat()
        self.scene.set_free_body_poses({self._umbrella_label(): (B[:3, 3], np.r_[xyzw[3], xyzw[:3]])})

    def reset(self, seed: int, levels=()) -> dict:
        """TaskEnv.reset with the umbrella put into the right hand during the (unrecorded) settle."""
        import time
        from humanoid_newton.env.seed import resolve_episode
        from humanoid_newton.env.task_env import episode_placements
        self.setup()
        started = time.perf_counter()
        self.reset_seed, self.reset_levels = seed, list(levels)
        resolved = resolve_episode(self.config, seed, levels)
        robot_start, objects = episode_placements(resolved)
        self._recording = False
        self.stage = None
        self.notices = list(resolved.get('notices') or [])
        scene, robot = self.scene, self.robot
        start_xy, start_z, start_yaw = self._start_root()
        if robot_start is not None:
            start_xy = robot_start['xy']
            start_z = robot_start.get('z', start_z)
            start_yaw = math.radians(robot_start['yaw_deg'])
        self._prepare_reset(start_yaw)
        scene.restore_start_state()
        poses = {'g1/pelvis': ((*start_xy, start_z), yaw_quat_wxyz(start_yaw))}
        for name, item in objects.items():
            label = self._instance_root_label(name)
            poses[label] = self._instance_body_pose(name, item['position_m'], item['quat_wxyz'], label=label)
        scene.set_free_body_poses(poses)
        # rigid_usd bodies sit at the asset origin (the stand's recorded body pose equals its layout pose); the umbrella
        # itself falls over while SONIC starts, before the start state is saved, so its saved pose cannot be used
        self._umb_off = np.eye(4)
        robot.reseed()
        upper = self.start_upper_body()
        robot.command(mode=0, facing=heading_vector(start_yaw), upper_body=upper, upper_body_velocity=np.zeros_like(upper))
        robot.set_hands(HAND_OPEN, GRIP_READY)
        period = CONTROL_STEPS * scene.dt_s
        for _ in range(int(round(PLACE_S / period))):
            self._place_umbrella_in_hand()
            self.control_period(1)
        robot.set_hands(None, GRIP_CLOSED)
        for _ in range(int(round(CLOSE_S / period))):
            self._place_umbrella_in_hand()
            self.control_period(1)
        for _ in range(int(round(HOLD_SETTLE_S / period))):
            self.control_period(1)
        settle_s = PLACE_S + CLOSE_S + HOLD_SETTLE_S
        scene.reset_clock()
        self.contact_impulses = None
        self.episode = dict(seed=seed, levels=list(levels), randomization=resolved, settle_s=settle_s,
                            start_object_pose=scene.object_pose())
        self.reward.reset()
        self._frame_index, self._next_frame_step = -1, 0
        self._recording = True
        self._episodes += 1
        self.timing['reset_s'] = time.perf_counter() - started
        tip, axis = self.umbrella_tip_axis()
        self.episode['start_umbrella'] = dict(tip=tip.round(4).tolist(), tilt_deg=round(self._tilt(axis), 2))
        return dict(self.get_obs(), randomization=resolved)

    def _body_offset(self, name):
        """Asset-origin -> body transform of a task instance (its body pose while at the layout pose)."""
        from scipy.spatial.transform import Rotation
        item = [i for i in self.scene.definition.get('instances', []) if i['name'] == name][0]
        L = np.eye(4)
        L[:3, :3] = Rotation.from_euler('xyz', item['rotation_deg'], degrees=True).as_matrix()
        L[:3, 3] = item['position_m']
        bp, bq = self.scene.body_pose(self._instance_root_label(name))
        return np.linalg.inv(L) @ pose_mat(bp, bq)

    # measurements -----------------------------------------------------------------------------------------------
    def _umbrella_origin(self):
        pos, quat = self.scene.body_pose(self._umbrella_label())
        return pose_mat(pos, quat) @ np.linalg.inv(self._umb_off)

    def umbrella_tip_axis(self):
        U = self._umbrella_origin()
        return U[:3, 3].copy(), U[:3, 2].copy()

    def stand_pose(self):
        pos, quat = self.scene.body_pose(self._instance_root_label('umbrella_stand'))
        return np.asarray(pos, float), pose_mat(pos, quat)[:3, 2].copy()

    @staticmethod
    def _tilt(axis):
        return float(np.degrees(np.arccos(np.clip(axis[2], -1., 1.))))

    def task_state(self) -> dict:
        tip, axis = self.umbrella_tip_axis()
        sp, sa = self.stand_pose()
        return dict(umbrella_tip=tip.tolist(), umbrella_tilt_deg=self._tilt(axis), stand_pos=sp.tolist(),
                    stand_tilt_deg=self._tilt(sa))

    def _hook_dir(self):
        """World direction the crook should face: away from the cabinet/wall corner (default south-west)."""
        h = self._ex().get('hook_dir')
        if h is None:
            return None
        h = np.asarray(h, float)
        h = np.r_[h[:2], 0.]  # a horizontal world direction (yaml gives x, y)
        return h / np.linalg.norm(h)

    def _tip_mean(self, seconds):
        """Tip and axis averaged over ``seconds`` while holding (control periods advance; the arm command is kept)."""
        n = max(1, int(round(seconds / (CONTROL_STEPS * self.scene.dt_s))))
        tips, axes = [], []
        for _ in range(n):
            self.control_period(1)
            t, a = self.umbrella_tip_axis()
            tips.append(t)
            axes.append(a)
        a = np.mean(axes, 0)
        return np.mean(tips, 0), a / np.linalg.norm(a)

    def _measured_T_wu(self):
        wp, wq = self.scene.body_pose(WRIST)
        return np.linalg.inv(pose_mat(wp, wq)) @ self._umbrella_origin()

    def _ik_from_measured(self, from_command=False):
        """IK state at the measured base and body; ``from_command``: the right arm at its streamed command instead
        (plans continue from what SONIC tracks, so the loaded arm's sag is not commanded away and back again)."""
        ik = self._ik()
        fb = np.asarray(self.robot.obs['floating_base_pose'], float)
        q = dict(zip(self.robot.names, np.asarray(self.robot.obs['body_q'], float)))
        if from_command:
            held = self.robot.held_command().get('upper_body')
            if held is not None:
                q.update({n: float(held[0][UPPER_BODY.index(n)]) for n in RIGHT_ARM})
        ik.set_state(fb[:3], fb[3:7], q)
        return ik

    # expert -----------------------------------------------------------------------------------------------------
    def _upper_now(self):
        held = self.robot.held_command().get('upper_body')
        if held is not None:
            return np.asarray(held[0], float).copy()
        return self.start_upper_body()

    def _hold(self, seconds):
        """Stand in place keeping the streamed upper body (expert.stand would hand the arms back to SONIC's own and
        drop the umbrella)."""
        q = self._upper_now()
        self.robot.command(mode=0, upper_body=q, upper_body_velocity=np.zeros_like(q))
        self.control_period(max(1, int(round(seconds / (CONTROL_STEPS * self.scene.dt_s)))))

    def _stream_arm(self, rows, seconds, other=None):
        """Stream a right-arm joint path (N, 7) through SONIC, min-jerk in time, the rest of the upper body held;
        ``other`` ({joint: value}) blends further upper-body joints to those values on the same time law."""
        robot = self.robot
        base = self._upper_now()
        oidx = [UPPER_BODY.index(n) for n in (other or {})]
        o0 = base[oidx].copy() if oidx else None
        o1 = np.array(list((other or {}).values()), float) if oidx else None
        idx = [UPPER_BODY.index(n) for n in RIGHT_ARM]
        period = CONTROL_STEPS * self.scene.dt_s
        n = max(2, int(round(seconds / period)))
        s = _min_jerk(n) * (len(rows) - 1)
        prev = None
        for k in range(n):
            i0 = min(int(s[k]), len(rows) - 2)
            a = s[k] - i0
            q7 = (1 - a) * rows[i0] + a * rows[i0 + 1]
            q = base.copy()
            q[idx] = q7
            if oidx:
                q[oidx] = o0 + (o1 - o0) * (s[k] / max(len(rows) - 1, 1))
            dq = np.zeros_like(q) if prev is None else (q - prev) / period
            robot.command(mode=0, upper_body=q, upper_body_velocity=dq)
            prev = q
            self.control_period(1)
        robot.command(mode=0, upper_body=prev, upper_body_velocity=np.zeros_like(prev))

    def _choose_axis(self, target):
        """Umbrella axis for the insertion: vertical or leaning up to 15 deg, whichever the arm reaches with the most
        natural posture (wrist nearest straight, shoulder roll/yaw small); the package's sweep enters at <= 25 deg."""
        QN = np.array([-1.6, -.3, 0., .5, 0., 0., 0.])
        WT = np.array([.3, 1., 1., .3, 1.5, 3., 1.5])
        T_wu = self._measured_T_wu()
        axes = [(0., 0., 1.)] + [(math.sin(t) * math.cos(a), math.sin(t) * math.sin(a), math.cos(t))
                                 for t in np.radians([8., 15.]) for a in np.radians(np.arange(0, 360, 45))]
        seeds = [np.array([-2.1, -.4, 0., 1.14, 0., 1.17, .15]), QN, np.array([-1.87, -.21, -.14, 1.04, .2, .8, .1])]
        best = None
        for ax in axes:
            for sd in seeds:
                ik = self._ik_from_measured()
                ik.d.qpos[ik.qadr] = sd
                q, ep, ea = ik.solve(T_wu, target, axis_target=ax, iters=150, q_rest=QN, rest_weight=.03,
                                     hook_target=self._hook_dir())
                if ep < .01 and ea < 3:
                    lim = np.maximum(0, .15 - np.minimum(q - ik.lo, ik.hi - q)).sum()
                    cost = float(np.sum(WT * (q - QN) ** 2) + 5 * lim + .01 * math.degrees(math.acos(ax[2])))
                    if best is None or cost < best[0]:
                        best = (cost, np.array(ax), q)
        if best is None:
            return np.array([0., 0., 1.]), None
        return best[1], best[2]

    def _plan_tip_path(self, points, axis_target=None):
        """IK along tip waypoints (densified), warm-started; returns (N, 7) rows and the worst tip error."""
        if axis_target is None:
            axis_target = getattr(self, '_axis', (0., 0., 1.))
        T_wu = self._measured_T_wu()
        ik = self._ik_from_measured(from_command=True)
        # waypoints are measured-tip targets; the streamed command sits off the measured pose by the loaded arm's
        # sag, so the plan starts at the commanded tip and every later waypoint carries that offset
        tip_cmd, a0 = ik.tip_and_axis(T_wu)
        offset = tip_cmd - np.asarray(points[0], float)
        if np.linalg.norm(offset) > .25:  # no usable command (e.g. after SONIC's own arms): plan from the measured
            ik = self._ik_from_measured()
            tip_cmd, a0 = ik.tip_and_axis(T_wu)
            offset = np.zeros(3)
        points = [tip_cmd] + [np.asarray(p, float) + offset for p in points[1:]]
        self.record.setdefault('cmd_offsets', []).append(np.round(offset, 4).tolist())
        a1 = np.asarray(axis_target, float)
        segs = [max(2, int(np.ceil(np.linalg.norm(np.asarray(b) - a) / .02))) for a, b in zip(points[:-1], points[1:])]
        total, done = sum(segs), 0
        rows, worst = [ik.q()], 0.
        ex_rest = self._ex().get('ik_continuity_weight', .05)
        # wrist towards straight (otherwise the wrist bent ~90 deg raising the umbrella): the height then
        # comes from the shoulder and elbow
        ww = self._ex().get('wrist_rest_weight', 0.)
        posture, pweight = (np.zeros(7), np.r_[np.zeros(4), ww, ww, ww]) if ww > 0 else (None, None)
        qg, gw = getattr(self, '_q_goal', None), self._ex().get('goal_posture_weight', 0.)
        if qg is not None and gw > 0:  # pull towards the low-bend goal arm found for this raise (_low_bend_goal)
            posture, pweight = qg, np.full(7, gw)
            if self._ex().get('goal_wrist_only'):  # the shoulder and elbow make up for the wrist; only
                # the wrist joints are pulled (the whole-arm goal swung the upper arm overhead and SONIC stepped back)
                pweight = np.r_[np.zeros(4), gw, gw, gw]
        aw = self._ex().get('plan_anchor_weight', 0.)
        if posture is None and aw > 0:  # the plan's own start arm anchors the null space (dropping the raise
            # goal let the arm drift 5-17 cm off the mouth)
            posture, pweight = ik.q().copy(), np.full(7, aw)
        for (a, b), m in zip(zip(points[:-1], points[1:]), segs):
            for t in np.linspace(0, 1, m + 1)[1:]:
                done += 1
                f = min(1., 1.5 * done / total)  # the lean is reached within the first two thirds of the path
                lp = getattr(self, '_axis_late_p', None)
                if lp:  # the umbrella follows the arm's own lean and comes upright late (over the mouth), like
                    # a person; upright all the way up forced the wrist to ~90 deg near the shoulder
                    f = (done / total) ** lp
                ax = (1 - f) * a0 + f * a1
                p = (1 - t) * np.asarray(a) + t * np.asarray(b)
                # continuity: each step stays near the previous solution (no branch flips between 2 cm steps)
                q, ep, ea = ik.solve(T_wu, p, axis_target=ax / np.linalg.norm(ax), iters=80, hook_target=self._hook_dir(),
                                     q_rest=rows[-1], rest_weight=ex_rest, posture=posture, posture_weight=pweight)
                rows.append(q)
                worst = max(worst, ep)
        return np.array(rows), worst

    def _low_bend_goal(self, target, seeds=80):
        """Many-seed IK for the upright umbrella's tip at ``target`` from the measured base: the solution with the
        smallest elbow-to-hand bend (a high bend put the wrist at ~90 deg). Returns (bend deg, q) or None."""
        import mujoco as mj
        from scipy.spatial.transform import Rotation
        T_wu = self._measured_T_wu()
        rng = np.random.default_rng(int(self.reset_seed) + 17)
        best = None
        q_now = self._ik_from_measured(from_command=True).q().copy()
        # offline low-bend arms (stand 0.33-0.42 m ahead / 0.2-0.3 m right) first
        known = [[-2.21, -.8, .17, 1.43, .13, .82, -.06], [-2.22, -.71, -.18, 1.41, -.2, .84, .42],
                 [-2.59, -.93, .01, 1.96, -.34, .6, .97], [-2.78, -.67, -.26, 1.82, -.31, .98, -.2],
                 [-2.65, -1.14, -.61, 1.96, -1.03, .73, .48]]
        for s in range(seeds + len(known)):
            ik = self._ik_from_measured(from_command=True)
            m, d = ik.m, ik.d
            E = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, 'right_elbow_link')
            Wb = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, 'right_wrist_yaw_link')
            d.qpos[ik.qadr] = np.clip(known[s], ik.lo, ik.hi) if s < len(known) else rng.uniform(ik.lo, ik.hi)
            mj.mj_kinematics(m, d); mj.mj_comPos(m, d)
            q, ep, ea = ik.solve(T_wu, target, axis_target=(0., 0., 1.), iters=250)
            if ep < self._ex().get('goal_tip_tol_m', .015) and ea < self._ex().get('goal_axis_tol_deg', 4.):
                b = float(np.degrees((Rotation.from_matrix(d.xmat[E].reshape(3, 3)).inv() *
                                      Rotation.from_matrix(d.xmat[Wb].reshape(3, 3))).magnitude()))
                # also near the arm now (a far low-bend arm swung the upper arm back and SONIC stepped back)
                cost = b + self._ex().get('goal_dist_weight', 0.) * float(np.linalg.norm(q - q_now))
                if best is None or cost < best[2]:
                    best = (b, q.copy(), cost)
        return None if best is None else best[:2]

    # raise the umbrella while walking in (no step back at the raise; a person lifts it on the way) ----
    def control_period(self, n: int = 1) -> None:
        if getattr(self, '_walk_arm', None) is None:
            return super().control_period(n)
        for _ in range(n):
            self._walk_arm_tick()
            super().control_period(1)

    def _walk_arm_tick(self):
        wa = self._walk_arm
        if wa.get('done'):
            return
        robot = self.robot
        rem = float(np.linalg.norm(np.asarray(wa['target_xy'], float) - robot.pelvis_pose()[0][:2]))
        now = self.scene.sim_time_s
        if wa.get('t0') is None:
            if rem > wa['start_rem']:
                return
            wa['t0'] = now
            self.record['walk_raise_start'] = dict(t=now, remaining_m=rem)
        tau = min(1., (now - wa['t0']) / wa['dur'])
        u = tau ** 3 * (10 - 15 * tau + 6 * tau * tau)
        held = robot.held_command()
        rows = held.get('upper_body')
        if rows is None:
            return
        q = np.asarray(rows[0], float).copy()
        idx = [UPPER_BODY.index(n) for n in RIGHT_ARM]
        q[idx] = wa['q0'] + (wa['q1'] - wa['q0']) * u
        robot.command(mode=held['mode'], movement=held['movement'], facing=heading_vector(held['facing_yaw']),
                      speed=held['speed'], height=held.get('height'), upper_body=q, upper_body_velocity=np.zeros_like(q))
        if tau >= 1.:
            wa['done'] = True

    def _low_bend_goal_at(self, target, base_xy, yaw, seeds=80):
        """_low_bend_goal with the base put at a planned pose (the stance) instead of the measured one."""
        import mujoco as mj
        from scipy.spatial.transform import Rotation
        T_wu = self._measured_T_wu()
        fb = np.asarray(self.robot.obs['floating_base_pose'], float)
        rng = np.random.default_rng(int(self.reset_seed) + 29)
        q_cmd = self._ik_from_measured(from_command=True).q().copy()
        known = [[-2.21, -.8, .17, 1.43, .13, .82, -.06], [-2.22, -.71, -.18, 1.41, -.2, .84, .42],
                 [-2.59, -.93, .01, 1.96, -.34, .6, .97], [-2.78, -.67, -.26, 1.82, -.31, .98, -.2]]
        best = None
        for s_ in range(seeds + len(known)):
            ik = self._ik_from_measured(from_command=True)
            m, d = ik.m, ik.d
            d.qpos[0:2] = base_xy
            d.qpos[2] = fb[2]
            d.qpos[3:7] = [math.cos(yaw / 2), 0., 0., math.sin(yaw / 2)]
            E = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, 'right_elbow_link')
            Wb = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, 'right_wrist_yaw_link')
            d.qpos[ik.qadr] = np.clip(known[s_], ik.lo, ik.hi) if s_ < len(known) else rng.uniform(ik.lo, ik.hi)
            mj.mj_kinematics(m, d); mj.mj_comPos(m, d)
            q, ep, ea = ik.solve(T_wu, target, axis_target=(0., 0., 1.), iters=250)
            if ep < self._ex().get('goal_tip_tol_m', .015) and ea < self._ex().get('goal_axis_tol_deg', 4.):
                b = float(np.degrees((Rotation.from_matrix(d.xmat[E].reshape(3, 3)).inv() *
                                      Rotation.from_matrix(d.xmat[Wb].reshape(3, 3))).magnitude()))
                cost = b + self._ex().get('goal_dist_weight', 0.) * float(np.linalg.norm(q - q_cmd))
                if best is None or cost < best[2]:
                    best = (b, q.copy(), cost)
        return None if best is None else best[:2]

    def play_expert(self) -> None:
        ex, su = self._ex(), self.config['success']
        robot = self.robot
        self.record = {'expert': ex}
        self._q_goal = None
        if ex.get('follow_stand'):  # the stand is randomized (L1, front/back +-10 cm, right 1-10 cm);
            # the stand target, the stance and the walk-curve control points move with the stand's actual offset
            nominal = np.asarray(su['stand_xy_m'], float)
            actual = np.asarray(self.stand_pose()[0][:2], float)
            d = actual - nominal
            su = dict(su, stand_xy_m=actual.tolist())
            st = dict(ex['stance'])
            st['xy_m'] = (np.asarray(st['xy_m'], float) + d * np.asarray(ex.get('follow_stance_gain', [1., 1.]), float)).tolist()
            ex['stance'] = st
            if ex.get('curve'):
                c = dict(ex['curve'])
                g = np.asarray(ex.get('follow_control_gain', [1., 1.]), float)
                for k in ('control_xy_m', 'control2_xy_m'):
                    if c.get(k) is not None:
                        c[k] = (np.asarray(c[k], float) + d * g).tolist()
                ex['curve'] = c
            self.record['follow_stand'] = dict(delta=d.round(4).tolist(), stand=actual.round(4).tolist(),
                                               stance=np.round(st['xy_m'], 4).tolist())
        # lift the umbrella's tip off the floor before walking (the package start holds it 6 cm up)
        self.stage = 'lift'
        tip, axis = self.umbrella_tip_axis()
        self.record['start_tip'] = dict(tip=tip.tolist(), tilt_deg=self._tilt(axis))
        carry = tip + np.array([0., 0., ex.get('carry_lift_m', .10)])
        ct = ex.get('carry_tip_robot_m')
        if ct is not None:  # carried at the right side like a person (in front it walked into the stand)
            fb = np.asarray(robot.obs['floating_base_pose'], float)
            yaw0 = robot.yaw()
            carry[:2] = fb[:2] + [math.cos(yaw0) * ct[0] - math.sin(yaw0) * ct[1], math.sin(yaw0) * ct[0] + math.cos(yaw0) * ct[1]]
        self.record['carry_target'] = carry.tolist()
        carry_axis = np.array([0., 0., 1.])
        if ex.get('carry_axis_right_deg') or ex.get('carry_axis_fwd_deg'):  # (the legs brushed the
            # upright umbrella): the shaft leans so the tip hangs outside the right leg / ahead of the knee
            y0 = robot.yaw()
            fwd, right = np.array([math.cos(y0), math.sin(y0), 0.]), np.array([math.sin(y0), -math.cos(y0), 0.])
            a_r, a_f = math.radians(ex.get('carry_axis_right_deg', 0.)), math.radians(ex.get('carry_axis_fwd_deg', 0.))
            carry_axis = carry_axis + math.tan(a_r) * right + math.tan(a_f) * fwd
            carry_axis = carry_axis / np.linalg.norm(carry_axis)
        self.record['carry_axis'] = carry_axis.tolist()
        rows, _ = self._plan_tip_path([tip, carry], axis_target=tuple(carry_axis))
        # the left arm drawn in to the body while lifting (opened 0.18 rad it passed the cabinet front by ~2 cm)
        self._stream_arm(rows, ex.get('lift_s', 1.0), other=ex.get('left_arm_tuck'))
        if ex.get('grip_test'):
            from humanoid_newton.expert.locomotion import turn_to
            self.stage = 'grip_test'
            self._hold(.6)
            yaw0 = math.degrees(robot.yaw())
            turn_to(self, yaw0 + 40., 5., holding=('right',))
            turn_to(self, yaw0, 5., holding=('right',))
            self._hold(1.0)
            tip, axis = self.umbrella_tip_axis()
            self.record['grip_test'] = dict(tip=tip.tolist(), tilt_deg=self._tilt(axis),
                                            inspire_right=np.asarray(robot.obs.get('inspire_state', {}).get('right', [])
                                                                     if isinstance(robot.obs.get('inspire_state'), dict) else []).tolist())
            if self.out_dir is not None:
                (self.out_dir / 'a30_record.json').write_text(json.dumps(self.record, indent=1, default=float))
            return
        self.stage = 'walk'
        st = ex['stance']
        self._walk_arm = None
        if ex.get('walk_raise'):
            sy = math.radians(st['yaw_deg'])
            ff = np.asarray(ex.get('raise_bias_robot_m', [0., 0.]), float)
            ffw = np.array([math.cos(sy) * ff[0] - math.sin(sy) * ff[1], math.sin(sy) * ff[0] + math.cos(sy) * ff[1]])
            sxy = np.asarray(su['stand_xy_m'], float)
            tgt = np.r_[sxy + ffw + np.asarray(ex.get('raise_aim_offset_m', [0., 0.]), float), ex['raise_tip_z_m']]
            base = np.asarray(st['xy_m'], float) - ex.get('walk_raise_base_back_m', .20) * np.array([math.cos(sy), math.sin(sy)])
            found = self._low_bend_goal_at(tgt, base, sy, ex.get('goal_seeds', 80))
            if found is not None:
                q0 = self._upper_now()[[UPPER_BODY.index(n) for n in RIGHT_ARM]]
                self._walk_arm = dict(q0=q0, q1=found[1], target_xy=st['xy_m'], start_rem=ex.get('walk_raise_start_m', 1.0),
                                      dur=ex.get('walk_raise_s', 2.0))
                self.record['walk_raise_goal'] = dict(bend_deg=found[0], q=found[1].tolist(), base=base.tolist())
        curve = ex.get('curve')
        if curve:  # one bend start -> stance, the facing slewed to the stance heading while stepping
            from humanoid_newton.expert import locomotion as loco
            c2 = curve.get('control2_xy_m')
            orig_path = loco.quadratic_walk_path
            if c2 is not None:  # a cubic bend (first control east, along the cabinet front): the quadratic
                # started south-west and the right hip passed 8 cm from the dining chairs
                def cubic(start_xy, control_xy, end_xy):
                    pts = np.asarray([start_xy, control_xy, c2, end_xy], float)
                    t = np.linspace(0., 1., 301)[:, None]
                    path = ((1 - t) ** 3 * pts[0] + 3 * (1 - t) ** 2 * t * pts[1] + 3 * (1 - t) * t * t * pts[2]
                            + t ** 3 * pts[3])
                    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
                    return path, arc
                loco.quadratic_walk_path = cubic
            try:
                self.record['walk'] = loco.walk_curve(self, curve['control_xy_m'], st['xy_m'], st['yaw_deg'], ex['speed_mps'],
                                                      radius_m=ex.get('curve_radius_m', su['radius_m']), holding=('right',),
                                                      **{k: v for k, v in curve.items() if k not in ('control_xy_m', 'control2_xy_m')})
            finally:
                loco.quadratic_walk_path = orig_path
            self.record['walk'].pop('path_xy_m', None)
            # walk_curve brakes early (0.17-0.24 m short, the stand then at the arm's reach limit and the wrist
            # bent ~100 deg): one short step to the stance keeping the heading
            fix = ex.get('curve_fix_m')
            if fix and self.record['walk']['distance_m'] > fix:
                self.record['walk_fix'] = walk_to(self, st['xy_m'], st['yaw_deg'], ex.get('fix_speed_walk_mps', .3),
                                                  holding=('right',), radius_m=fix * .6, yaw_tol_deg=20.,
                                                  face_travel=False, final_turn=False, max_walks=1,
                                                  settle_s=ex.get('fix_settle_s', .3))
        else:
            self.record['walk'] = walk_to(self, st['xy_m'], st['yaw_deg'], ex['speed_mps'], holding=('right',),
                                          via=[tuple(v) for v in np.reshape(ex.get('via_xy_m', []), (-1, 2))],
                                          radius_m=su['radius_m'], yaw_tol_deg=su['yaw_tol_deg'],
                                          **ex.get('walk_kwargs', {}))
        if self._walk_arm is not None:  # finish the blend if the walk stopped first, then release the hook
            wa = self._walk_arm
            if wa.get('t0') is None:
                wa['t0'] = self.scene.sim_time_s; wa['start_rem'] = 9.
            while not wa.get('done'):
                self._walk_arm_tick(); super().control_period(1)
            self._walk_arm = None
        # the turn to the stance heading spread over the last steps (walk_kwargs face_goal_within_m and
        # facing_rate_deg_s) and the rest turned at a capped rate with stepping, not one whole-turn command
        if ex.get('final_turn_rate_deg_s'):
            from humanoid_newton.expert.locomotion import turn_to
            err = math.degrees(math.remainder(math.radians(st['yaw_deg']) - robot.yaw(), 2 * math.pi))
            self.record['turn_left_deg'] = err
            if abs(err) > ex.get('final_turn_tol_deg', 10.):
                dur = ex.get('final_turn_duration_s')  # a min-jerk turn of the whole residual (a slow rate ramp
                # twisted the pelvis over planted feet, the foot-slide gate)
                turn_to(self, st['yaw_deg'], ex.get('final_turn_tol_deg', 10.), holding=('right',),
                        rate_deg_s=None if dur else ex['final_turn_rate_deg_s'], calm_s=ex.get('turn_calm_s', .5),
                        timeout_s=ex.get('final_turn_timeout_s', 4.), duration_s=dur)
        self._hold(ex.get('post_walk_hold_s', .4))
        stand_xy = np.asarray(su['stand_xy_m'], float)
        # align/descend aim a little off the corner (the folded canopy clears the wall and the cabinet by 2.2 cm
        # over the mouth); the mouth/insert still go to the centre (tip offsets up to 6 cm slide in)
        aim_xy = stand_xy + np.asarray(ex.get('aim_offset_m', [0., 0.]), float)
        # raise: straight up, then over the mouth, then down to just above the rim
        self.stage = 'raise'
        tip, _ = self.umbrella_tip_axis()
        if ex.get('free_axis'):  # lean up to 15 deg for a more natural wrist; upright by default (
            # turning the axis upright near the mouth swung the tip onto the rim)
            self._axis, q_goal = self._choose_axis(np.r_[stand_xy, ex['release_tip_z_m']])
        else:
            self._axis, q_goal = np.array([0., 0., 1.]), None
        self.record['axis'] = self._axis.tolist()
        self.record['axis_goal_q'] = None if q_goal is None else q_goal.tolist()
        if ex.get('low_bend_goal'):
            found = self._low_bend_goal(np.r_[stand_xy, ex['raise_tip_z_m']], ex.get('goal_seeds', 80))
            if found is not None:
                self.record['low_bend_goal'] = dict(bend_deg=found[0], q=found[1].tolist())
                self._q_goal = found[1]
        # rise clear of the stand: first draw the umbrella back towards the body, then up, then over the mouth
        fb = np.asarray(self.robot.obs['floating_base_pose'], float)
        toward = fb[:2] - tip[:2]
        toward = toward / (np.linalg.norm(toward) + 1e-9)
        back = np.r_[tip[:2] + ex.get('raise_back_m', .08) * toward, tip[2] + .05]
        up = np.r_[back[:2], ex['raise_tip_z_m']]
        # feedforward: the loaded arm lands the tip short and right of the mouth by a steady amount (mean
        # 7.2 cm short, 4.3 cm right in the robot frame), so the raise aims past it and align only trims
        ff = np.asarray(ex.get('raise_bias_robot_m', [0., 0.]), float)
        yaw0 = robot.yaw()
        ffw = np.array([math.cos(yaw0) * ff[0] - math.sin(yaw0) * ff[1], math.sin(yaw0) * ff[0] + math.cos(yaw0) * ff[1]])
        over = np.r_[stand_xy + ffw + np.asarray(ex.get('raise_aim_offset_m', [0., 0.]), float), ex['raise_tip_z_m']]
        self.record['raise_ff_world'] = ffw.tolist()
        path = [tip, back, up, over] if ex.get('raise_back_m', .08) > 0 else [tip, up, over]
        rc = ex.get('raise_clear_r_m', 0.)
        if rc > 0:  # the carried canopy stops touching the stand (0.135 m off its axis, 0.139 m needed); lifting
            # straight up dragged it on the rim and the robot stepped back. Out radially first, then up
            d = tip[:2] - stand_xy
            dist = float(np.linalg.norm(d)) + 1e-9
            out_xy = stand_xy + d / dist * max(dist, rc)
            rim = np.r_[out_xy, max(float(tip[2]) + .03, ex.get('raise_clear_z_m', .60))]
            path = [tip, np.r_[out_xy, float(tip[2]) + .03], rim, over]
        rows = None
        if ex.get('raise_joint_space'):
            # shoulder and elbow make up for the wrist: the Cartesian raise held the umbrella upright at
            # every height and the wrist peaked ~90 deg mid-way; a joint-space blend from the arm now to a low-bend arm
            # over the mouth keeps the wrist between its two ends. Checked against the stand (canopy below the rim)
            found2 = self._low_bend_goal(over, ex.get('goal_seeds', 80))
            mid = None
            if ex.get('raise_js_mid', True):  # via a low-bend arm with the tip outside the stand, above the rim
                d0 = tip[:2] - stand_xy
                d0 = d0 / (float(np.linalg.norm(d0)) + 1e-9)
                mid = self._low_bend_goal(np.r_[stand_xy + d0 * ex.get('raise_js_mid_r_m', .25),
                                                ex.get('raise_js_mid_z_m', .62)], ex.get('goal_seeds', 80))
            if found2 is not None and (mid is not None or not ex.get('raise_js_mid', True)):
                ik = self._ik_from_measured(from_command=True)
                T_wu = self._measured_T_wu()
                q0, q1 = ik.q().copy(), found2[1]
                keys = [q0] + ([mid[1]] if mid is not None else []) + [q1]
                cand = np.concatenate([np.array([a + (b - a) * t for t in np.linspace(0., 1., 25)[(0 if k == 0 else 1):]])
                                       for k, (a, b) in enumerate(zip(keys[:-1], keys[1:]))])
                ok = True
                for q in cand:
                    ik.d.qpos[ik.qadr] = q
                    ik.mj.mj_kinematics(ik.m, ik.d)
                    tp, ax = ik.tip_and_axis(T_wu)
                    for s_ in np.linspace(0., .45, 6):
                        pt = tp + ax * s_
                        if pt[2] < .55 and float(np.hypot(pt[0] - stand_xy[0], pt[1] - stand_xy[1])) <                                 .078 + (.02 if s_ < .1 else .061) + ex.get('raise_js_margin_m', .015):
                            ok = False
                            break
                    if not ok:
                        break
                self.record['raise_joint_space'] = dict(ok=ok, bend_deg=found2[0], mid_bend_deg=None if mid is None else mid[0])
                if ok:
                    rows, worst = cand, 0.
                    self._q_goal = q1
        if rows is None:
            self._axis_late_p = ex.get('raise_axis_late_p')
            rows, worst = self._plan_tip_path(path)
            self._axis_late_p = None
        self.record['raise_plan_err_m'] = worst
        self._stream_arm(rows, ex.get('raise_s', 5.0))
        if ex.get('goal_raise_only'):  # the goal pull held align 5-7 cm short; align/descend anchored instead
            self._q_goal = None
        self.stage = 'align'
        bias = np.zeros(2)  # integral of the measured tip error: the loaded arm sags and SONIC tracks short
        prev_err, step = None, np.zeros(2)
        for k in range(ex.get('align_iters', 8)):
            self._hold(ex.get('align_settle_s', .5))
            tip, axis = self._tip_mean(ex.get('tip_mean_s', .2))  # the umbrella sways a little in the fist
            e = aim_xy - tip[:2]
            err = float(np.linalg.norm(e))
            self.record.setdefault('align', []).append(dict(err_m=err, tip_z=float(tip[2]), tilt_deg=self._tilt(axis),
                                                            e=np.round(e, 4).tolist()))
            if err < ex.get('align_tol_m', .02):
                break
            if prev_err is not None and err > prev_err:  # overshoot: take half of the last correction back
                bias -= .5 * step
            step = ex.get('align_gain', .6) * e
            lim = ex.get('align_bias_max_m', .12)
            new_bias = np.clip(bias + step, -lim, lim)
            step, bias, prev_err = new_bias - bias, new_bias, err
            # keep the tip well above the rim while moving sideways (the loaded arm sags 7-10 cm: tips at 0.50-0.54 m
            # dragged on the rim and the umbrella slipped)
            z_goal = max(float(tip[2]), ex.get('align_tip_z_m', .62))
            rows, _ = self._plan_tip_path([tip, np.r_[tip[:2] + step, z_goal]])
            # duration from the distance (>= 6 cm/s): slow few-cm corrections read as standing still (pause gate)
            self._stream_arm(rows, float(np.clip(np.linalg.norm(step) / ex.get('fix_speed_mps', .06), .35, ex.get('align_move_s', 1.2))))
        tip, axis = self._tip_mean(ex.get('check_mean_s', .2))
        if float(np.linalg.norm(stand_xy - tip[:2])) > ex.get('entry_max_off_m', .03):
            from humanoid_newton.env.task_env import ExpertFailure
            self.record['abort'] = dict(stage='align', off_m=float(np.linalg.norm(stand_xy - tip[:2])))
            if self.out_dir is not None:
                (self.out_dir / 'a30_record.json').write_text(json.dumps(self.record, indent=1, default=float))
            raise ExpertFailure(f'tip not over the stand mouth after aligning: {self.record["abort"]["off_m"]:.3f} m off')
        # insert: push the umbrella straight down into the stand while still holding it (the crook would hang on the
        # open hand if it were let go above the rim), tip stopping just above the stand's floor
        self.stage = 'insert'
        if not ex.get('goal_through_descend'):
            self._q_goal = None  # the raise goal held the tip at ~0.60 m through the whole servoed descent
        tip, axis = self.umbrella_tip_axis()
        self.record['entry'] = dict(tip=tip.round(4).tolist(), off_m=float(np.linalg.norm(tip[:2] - stand_xy)),
                                    tilt_deg=self._tilt(axis))
        # the folded canopy (r 0.061) clears the bore (r 0.069) by 8 mm only: the umbrella goes in upright. First the
        # tip just into the mouth with the axis turned upright, a measured re-centre, then straight down
        vertical = (0., 0., 1.)
        # servoed descent to just above the rim: 5 cm steps, each re-centred on the measured tip (the arm's sag
        # changes as it lowers: one straight descent drifted 5-17 cm)
        drift, prev = np.zeros(2), None  # lateral drift each step brings (the loaded arm's sag changes as it lowers)
        for k in range(ex.get('descend_steps_max', 10)):
            tip, axis = self._tip_mean(ex.get('tip_mean_s', .2))
            e = aim_xy - tip[:2]
            if prev is not None:  # what the last step did beyond the correction it was asked for
                drift = .5 * drift + .5 * ((tip[:2] - prev[0]) - prev[1])
            self.record.setdefault('descend', []).append(dict(off_m=float(np.linalg.norm(e)), tip_z=float(tip[2]),
                                                               e=np.round(e, 4).tolist(), drift=np.round(drift, 4).tolist()))
            if tip[2] <= ex.get('descend_to_z_m', .55):
                break
            z_next = max(ex.get('descend_to_z_m', .55) - .01, float(tip[2]) - ex.get('descend_step_m', .03))
            move = ex.get('descend_gain', .8) * e - ex.get('descend_ff', 1.0) * drift
            rows, _ = self._plan_tip_path([tip, np.r_[tip[:2] + move, z_next]], axis_target=vertical)
            prev = (tip[:2].copy(), move)
            self._stream_arm(rows, float(np.clip(np.hypot(np.linalg.norm(move), float(tip[2]) - z_next) / ex.get('fix_speed_mps', .06),
                                                 .3, ex.get('descend_step_s', .7))))
            self._hold(ex.get('descend_hold_s', .3))
        for k in range(ex.get('descend_recentre_max', 3)):
            tip, axis = self._tip_mean(ex.get('check_mean_s', .2))
            e = aim_xy - tip[:2]
            if float(np.linalg.norm(e)) < ex.get('mouth_tol_m', .02):
                break
            rows, _ = self._plan_tip_path([tip, np.r_[tip[:2] + ex.get('descend_gain', .8) * e, max(float(tip[2]), .55)]],
                                          axis_target=vertical)
            self._stream_arm(rows, ex.get('recentre_s', .8))
            self._hold(ex.get('descend_hold_s', .3))
        tip, axis = self._tip_mean(ex.get('tip_mean_s', .2))
        if float(np.linalg.norm(stand_xy - tip[:2])) > ex.get('mouth_max_off_m', .03):
            from humanoid_newton.env.task_env import ExpertFailure
            self.record['abort'] = dict(stage='descend', off_m=float(np.linalg.norm(stand_xy - tip[:2])), tip_z=float(tip[2]))
            if self.out_dir is not None:
                (self.out_dir / 'a30_record.json').write_text(json.dumps(self.record, indent=1, default=float))
            raise ExpertFailure(f'tip not over the mouth before entering: {self.record["abort"]["off_m"]:.3f} m off')
        self._q_goal = None  # the insertion lowers the hand far below the raise goal: continuity only from here
        # the mouth/insert target a little off the corner (canopy 2.2 cm from the cabinet/wall at the centre)
        mouth_xy = stand_xy + np.asarray(ex.get('mouth_offset_m', [0., 0.]), float)
        mouth = np.r_[mouth_xy, ex.get('insert_mouth_z_m', 0.44)]
        pz = ex.get('premouth_z_m')
        goal_xy = mouth_xy.copy()
        for _k in range(int(ex.get('premouth_iters', 1)) if pz else 0):  # correct the drift above the rim, before
            # the tip can catch it (the tip drifted 8-16 cm off on the way down and missed the bore)
            rows, _ = self._plan_tip_path([tip, np.r_[mouth_xy, pz]], axis_target=vertical)
            self._stream_arm(rows, ex.get('premouth_s', .4))
            tip, axis = self._tip_mean(ex.get('mouth_mean_s', .3))
            # premouth_err_goal: measure against the mouth goal, not the corrected command (with more than
            # one pass the command-relative error integrated the tracking lag and diverged)
            err = (goal_xy if ex.get('premouth_err_goal') else mouth_xy) - tip[:2]
            self.record.setdefault('premouth', []).append(dict(tip=tip.round(4).tolist(), e=np.round(err, 4).tolist()))
            if float(np.linalg.norm(err)) > ex.get('premouth_tol_m', .015):
                mouth_xy = mouth_xy + ex.get('premouth_gain', 1.0) * err
        mouth = np.r_[mouth_xy, ex.get('insert_mouth_z_m', 0.44)]
        rows, _ = self._plan_tip_path([tip, mouth], axis_target=vertical)
        self._stream_arm(rows, ex.get('insert_mouth_s', 1.2))
        tip, axis = self._tip_mean(ex.get('mouth_mean_s', .3))
        self.record['mouth'] = dict(tip=tip.round(4).tolist(), off_m=float(np.linalg.norm(tip[:2] - stand_xy)),
                                    tilt_deg=self._tilt(axis))
        if ex.get('mouth_fix'):  # the tip drifted 6-8 cm away from the robot on the way down and jammed on the rim
            off = mouth_xy - tip[:2]
            if float(np.linalg.norm(tip[:2] - stand_xy)) > ex.get('mouth_fix_tol_m', .03):
                corr = mouth_xy + ex.get('mouth_fix_gain', 1.0) * off
                up = np.r_[tip[:2], max(float(tip[2]), ex.get('mouth_fix_z_m', .56))]
                rows, _ = self._plan_tip_path([tip, up, np.r_[corr, ex.get('insert_mouth_z_m', 0.44)]], axis_target=vertical)
                self._stream_arm(rows, ex.get('mouth_fix_s', .8))
                tip, axis = self._tip_mean(ex.get('mouth_mean_s', .3))
                self.record['mouth_fix'] = dict(tip=tip.round(4).tolist(), off_m=float(np.linalg.norm(tip[:2] - stand_xy)),
                                                tilt_deg=self._tilt(axis))
                mouth_xy = corr
        rows, _ = self._plan_tip_path([tip, np.r_[mouth_xy, ex.get('insert_tip_z_m', 0.06)]], axis_target=vertical)
        self._stream_arm(rows, ex.get('insert_s', 2.6))
        self._hold(ex.get('insert_hold_s', .3))
        tip, axis = self.umbrella_tip_axis()
        self.record['release'] = dict(tip=tip.round(4).tolist(), off_m=float(np.linalg.norm(tip[:2] - stand_xy)),
                                      tilt_deg=self._tilt(axis))
        self.stage = 'release'
        # let go without sweeping the thumb across the shaft: fingers and thumb bend open, the thumb's rotation kept
        n = max(2, int(round(ex.get('release_open_s', .6) / (CONTROL_STEPS * self.scene.dt_s))))
        loose = np.array(ex.get('release_hand', [1., 1., 1., 1., 1., GRIP_CLOSED[5]]), float)
        for k in range(1, n + 1):
            robot.set_hands(None, GRIP_CLOSED + (loose - GRIP_CLOSED) * k / n)
            self.control_period(1)
        self._hold(ex.get('release_hold_s', .5))
        # withdraw: the open hand backs away from the crook (towards the robot, a little up), then the arm lowers
        self.stage = 'retract'
        ik = self._ik_from_measured()
        W0 = ik.wrist_pose()
        fb = np.asarray(self.robot.obs['floating_base_pose'], float)
        back = fb[:2] - W0[:2, 3]
        back = back / (np.linalg.norm(back) + 1e-9)
        T_w = np.eye(4)
        q_rows = [ik.q()]
        R_keep = W0[:3, 2]
        for f in np.linspace(0, 1, 12)[1:]:
            target = W0[:3, 3] + np.r_[back * ex.get('withdraw_m', 0.14) * f, ex.get('withdraw_up_m', 0.03) * f]
            q, _, _ = ik.solve(T_w, target, axis_target=R_keep, iters=40, axis_weight=.2)
            q_rows.append(q)
        self._stream_arm(np.array(q_rows), ex.get('withdraw_s', 1.0))
        robot.set_hands(None, HAND_OPEN)
        down = np.array([STATE['joints'][n] for n in RIGHT_ARM])
        down[:4] = [.2, -.15, 0., 1.0]  # arm lowered beside the body (ARMS_DOWN-like)
        now = self._upper_now()[[UPPER_BODY.index(n) for n in RIGHT_ARM]]
        self._stream_arm(np.array([now, down]), ex.get('lower_s', 2.0))
        robot.command(mode=0, upper_body=None)
        self.stage = 'stand'
        stand(self, ex.get('end_stand_s', 2.0))  # the recording ends right after the arm is down
        if self.out_dir is not None:
            (self.out_dir / 'a30_record.json').write_text(json.dumps(self.record, indent=1, default=float))

    # reward -----------------------------------------------------------------------------------------------------
    def run_reward(self) -> bool:
        su, reward = self.config['success'], self.reward
        tip, axis = self.umbrella_tip_axis()
        sp, sa = self.stand_pose()
        off = float(np.linalg.norm(tip[:2] - sp[:2]))
        inside = off < su['stand_inner_radius_m'] and tip[2] < sp[2] + su['stand_height_m']
        return reward.check([
            reward.custom('umbrella_in_stand', bool(inside), tip_off_m=off, tip_z_m=float(tip[2])),
            reward.custom('umbrella_upright', self._tilt(axis) <= su['umbrella_tilt_max_deg'], tilt_deg=self._tilt(axis)),
            reward.custom('stand_upright', self._tilt(sa) <= su['stand_tilt_max_deg'], stand_tilt_deg=self._tilt(sa)),
            reward.standing()])
