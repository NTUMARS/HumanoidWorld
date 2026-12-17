"""Measured stop prediction for the H2 reference-stream experiment.

Reuse the existing locomotion coast model; no robot gains, position gates or
reference trajectories are authored here. Samples are measured world poses.
"""
from collections import deque

import numpy as np

from humanoid_newton.expert.locomotion import COAST_S


class ApproachStopEstimator:
    def __init__(self, start_xy, target_xy, samples=6, coast_s=None):
        self.start = np.asarray(start_xy, dtype=float)
        self.target = np.asarray(target_xy, dtype=float)
        travel = self.target - self.start
        norm = float(np.linalg.norm(travel))
        self.direction = travel / norm if norm else np.zeros(2)
        self.history = deque(maxlen=samples)
        self.last = None
        self.coast_s = float(COAST_S if coast_s is None else coast_s)
        if not np.isfinite(self.coast_s) or self.coast_s < 0.:
            raise ValueError('Coast time must be a finite nonnegative calibration')
        self.coast_source = 'shared_locomotion_fallback' if coast_s is None else 'experiment_calibration'

    def update(self, timestamp, position_xy):
        timestamp = float(timestamp)
        position = np.asarray(position_xy, dtype=float)
        if not np.isfinite(position).all() or not np.isfinite(timestamp):
            raise ValueError('Stop feedback needs a finite measured pose and simulator timestamp')
        if self.history and timestamp <= self.history[-1][0]:
            return self.last
        self.history.append((timestamp, position.copy()))
        velocity = np.zeros(2)
        if len(self.history) > 1:
            first_time, first_position = self.history[0]
            velocity = (position - first_position) / (timestamp - first_time)
        error = self.target - position
        distance = float(np.linalg.norm(error))
        approach_direction = error / distance if distance else self.direction
        forward_speed = float(velocity @ approach_direction)
        along_remaining = float(error @ self.direction)
        predicted_coast = self.coast_s * max(0., forward_speed)
        reason = None
        if along_remaining <= 0.:
            reason = 'target_crossed'
        elif forward_speed > 0. and distance <= predicted_coast:
            reason = 'predicted_coast'
        self.last = dict(time_s=timestamp, measured_xy_m=position.tolist(), remaining_m=distance,
                         along_remaining_m=along_remaining, forward_speed_m_s=forward_speed,
                         predicted_coast_m=predicted_coast, coast_s=self.coast_s, coast_source=self.coast_source,
                         measured_samples=len(self.history), stop_reason=reason)
        return self.last


def wrap_angle(angle):
    return (np.asarray(angle, dtype=float) + np.pi) % (2 * np.pi) - np.pi


def quat_yaw(quat_wxyz):
    w, x, y, z = np.asarray(quat_wxyz, dtype=float).T
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def rotate_yaw(quat_wxyz, angle):
    """Premultiply world-frame yaw rotations (radians) onto wxyz quaternions."""
    half = np.asarray(angle, dtype=float) / 2
    cw, sw = np.cos(half), np.sin(half)
    w, x, y, z = np.asarray(quat_wxyz, dtype=float).T
    return np.stack([cw * w - sw * z, cw * x - sw * y, cw * y + sw * x, cw * z + sw * w], -1)


class LoopedWalkReference:
    """Loop one gait period of a recorded walking clip, with playback speed and an added world yaw.

    The clip plays from ``start_s`` into the loop ``[a, b)``; the last ``crossfade_s`` of every pass blends joint
    frames into the frames one period earlier, and the loop's net heading drift is removed linearly so the root
    yaw is continuous. Only the reference stream is shaped; robot gains and the policy are untouched.
    """

    def __init__(self, motion, start_s, loop_s, crossfade_s, offsets):
        self.motion = motion
        self.start, (self.a, self.b) = float(start_s), (float(loop_s[0]), float(loop_s[1]))
        self.fade = float(crossfade_s)
        if not (0. <= self.start < self.a < self.b <= motion.duration and 0. <= self.fade < self.b - self.a):
            raise ValueError('Loop needs start < a < b within the clip and a crossfade shorter than the period')
        self.period = self.b - self.a
        self.offsets = np.asarray(offsets, dtype=float)
        self._yaw = np.unwrap(quat_yaw(motion.root))
        self.drift = self._yaw_at(self.b) - self._yaw_at(self.a)
        loop = np.linspace(self.a, self.b, 200, endpoint=False)
        self.mean_yaw = float(np.mean(self._yaw_at(loop) - self.drift * (loop - self.a) / self.period))
        self.start_yaw = float(self._yaw_at(self.start))

    def _yaw_at(self, times):
        return np.interp(times, self.motion.times, self._yaw)

    def local_time(self, virtual):
        virtual = np.asarray(virtual, dtype=float)
        cycles = np.where(virtual < self.b, 0., np.floor((virtual - self.a) / self.period))
        return virtual - cycles * self.period

    def heading_command(self, desired_heading, initial_heading):
        """Added yaw that makes the runtime-aligned mean reference heading equal ``desired_heading``."""
        return float(wrap_angle(desired_heading - initial_heading) - (self.mean_yaw - self.start_yaw))

    def sample(self, virtual, speed, yaw_offset):
        local = self.local_time(virtual + self.offsets * float(speed))
        q = self.motion._interpolate(self.motion.q, local)
        dq = self.motion._interpolate(self.motion.dq, local)
        if self.fade > 0.:
            blend = np.clip((local - (self.b - self.fade)) / self.fade, 0., 1.)[:, None]
            if blend.any():
                earlier = local - self.period
                q = (1. - blend) * q + blend * self.motion._interpolate(self.motion.q, earlier)
                dq = (1. - blend) * dq + blend * self.motion._interpolate(self.motion.dq, earlier)
        detrend = -self.drift * np.clip(local - self.a, 0., None) / self.period
        root = rotate_yaw(self.motion._root_at(local), detrend + float(yaw_offset))
        return q, dq * float(speed), root


class RouteFollower:
    """Pure pursuit along a measured-pose polyline; progress only moves forward (out-and-back routes overlap)."""

    def __init__(self, route_xy, lookahead_m, coast_s, window_m=1.0, samples=6, line_tracking=None, coast_m=None):
        # Optional ``coast_m``: stop when this much route is left, instead of ``coast_s`` times the measured speed (bulb
        # handover: at a natural cadence the 6-sample speed swings 0.3-0.8 m/s within each step, so the
        # speed-based stop came 0.19-0.37 m before the end depending on the gait phase, while the coast after the stop
        # stayed 0.21-0.41 m whatever the speed; realtime 145/146 and gait_probe_realtime_20261108_01).
        self.coast_m = None if coast_m is None else float(coast_m)
        # Optional line tracking instead of pure pursuit: heading = segment direction plus a clipped correction
        # of the mean lateral offset (``gain_rad_per_m``, ``max_correction_deg``, ``average_samples``). Pure pursuit
        # turned the H2 by 34 deg in the last 0.3 m of a 1 m approach, steering on the pelvis step sway
        # (bulb episode); a straight approach that must end square needs the heading more.
        self.line = dict(line_tracking) if line_tracking else None
        self.lateral_history = deque(maxlen=int(self.line.get('average_samples', 12)) if self.line else 1)
        self.points = np.asarray(route_xy, dtype=float)
        if self.points.ndim != 2 or self.points.shape[1] != 2 or len(self.points) < 2:
            raise ValueError('Route needs at least two XY points')
        self.lengths = np.linalg.norm(np.diff(self.points, axis=0), axis=1)
        self.cumulative = np.concatenate([[0.], np.cumsum(self.lengths)])
        self.total = float(self.cumulative[-1])
        self.lookahead, self.coast_s, self.window = float(lookahead_m), float(coast_s), float(window_m)
        self.progress = 0.
        self.history = deque(maxlen=samples)
        self.last = None

    def point_at(self, distance):
        distance = float(np.clip(distance, 0., self.total))
        index = int(np.clip(np.searchsorted(self.cumulative, distance, side='right') - 1, 0, len(self.lengths) - 1))
        fraction = (distance - self.cumulative[index]) / max(self.lengths[index], 1e-9)
        return self.points[index] + fraction * (self.points[index + 1] - self.points[index])

    def _project(self, position):
        best = (np.inf, self.progress)
        for index, length in enumerate(self.lengths):
            start, end = self.cumulative[index], self.cumulative[index + 1]
            if end < self.progress - 0.2 or start > self.progress + self.window:
                continue
            direction = (self.points[index + 1] - self.points[index]) / max(length, 1e-9)
            along = float(np.clip((position - self.points[index]) @ direction, 0., length))
            distance = float(np.linalg.norm(self.points[index] + along * direction - position))
            if distance < best[0] and self.progress - 0.2 <= start + along <= self.progress + self.window:
                best = (distance, start + along)
        return best

    def update(self, timestamp, position_xy):
        position = np.asarray(position_xy, dtype=float)
        if not np.isfinite(position).all() or not np.isfinite(timestamp):
            raise ValueError('Route following needs a finite measured pose and timestamp')
        if self.history and timestamp <= self.history[-1][0]:
            return self.last
        self.history.append((float(timestamp), position.copy()))
        lateral, projected = self._project(position)
        self.progress = max(self.progress, projected)
        if self.line:
            index = int(np.clip(np.searchsorted(self.cumulative, self.progress, side='right') - 1,
                                0, len(self.lengths) - 1))
            direction = (self.points[index + 1] - self.points[index]) / max(self.lengths[index], 1e-9)
            # Signed lateral offset, left of the segment positive; averaged over the step sway.
            relative = position - self.points[index]
            signed = float(direction[0] * relative[1] - direction[1] * relative[0])
            self.lateral_history.append(signed)
            mean = float(np.mean(self.lateral_history))
            limit = np.radians(float(self.line.get('max_correction_deg', 12.)))
            correction = float(np.clip(-float(self.line.get('gain_rad_per_m', .8)) * mean, -limit, limit))
            desired = float(np.arctan2(direction[1], direction[0]) + correction)
        else:
            target = self.point_at(self.progress + self.lookahead)
            offset = target - position
            desired = float(np.arctan2(offset[1], offset[0]))
        speed = 0.
        if len(self.history) > 1:
            (first_time, first), (last_time, last) = self.history[0], self.history[-1]
            speed = float(np.linalg.norm(last - first) / (last_time - first_time))
        remaining = self.total - self.progress
        reason = None
        threshold = self.coast_m if self.coast_m is not None else self.coast_s * speed
        if remaining <= max(0.02, threshold):
            reason = 'route_end_predicted_coast'
        # No route segment within the progress window (the robot stepped back behind its progress): no lateral error
        # (an infinite one made the walk's JSON feedback fail, gait_probe_realtime_20261108_03).
        self.last = dict(time_s=float(timestamp), measured_xy_m=position.tolist(), progress_m=self.progress,
                         remaining_m=remaining, lateral_error_m=float(lateral) if np.isfinite(lateral) else None,
                         desired_heading_rad=desired,
                         speed_m_s=speed, stop_reason=reason)
        return self.last


def min_jerk_unit(u):
    u = np.clip(np.asarray(u, dtype=float), 0., 1.)
    return u ** 3 * (10. - 15. * u + 6. * u * u)


class TurnInPlaceReference:
    """Turn in place: the held standing posture with a smoothly turning reference root yaw.

    H2 has one forward walking clip and no turning clip; the bulb handover task needs the
    robot to turn left to face the table after walking along it. The reference keeps the 31 native joint positions
    the robot already stands with (the skill server's held reference: legs, waist and any held arm) and rotates only
    the root yaw by ``delta_rad`` along a minimum-jerk profile at ``rate_rad_s`` mean speed. The runtime aligns the
    reference heading to the robot at the start of the stream, so the added yaw is relative; SONIC chooses the steps.
    ``march`` (optional) overlays the walking clip's leg motion with the sagittal stride scaled down by
    ``stride_scale`` (stepping in place) when a static leg reference does not make the policy step.
    """

    def __init__(self, q_hold, delta_rad, rate_rad_s, march=None):
        self.q_hold = np.asarray(q_hold, dtype=float)
        if self.q_hold.shape != (31,) or not np.isfinite(self.q_hold).all():
            raise ValueError('The turn reference needs 31 finite native joint positions')
        # Minimum-jerk segments (start time, duration, start yaw, added yaw).
        self.segments = []
        self.delta, self.duration = 0., 0.
        self.extend(delta_rad, rate_rad_s)
        self.march = march

    def yaw_at(self, t):
        t = np.asarray(t, dtype=float)
        yaw = np.zeros_like(t)
        for start, span, base, added in self.segments:
            inside = t >= start
            yaw = np.where(inside, base + added * min_jerk_unit((t - start) / span), yaw)
        return yaw

    def extend(self, extra_rad, rate_rad_s):
        """Add a ramp of ``extra_rad`` after the current one (closed-loop correction of the residual)."""
        span = max(abs(float(extra_rad)) / float(rate_rad_s), 0.5)
        self.segments.append((self.duration, span, self.delta, float(extra_rad)))
        self.delta, self.duration = self.delta + float(extra_rad), self.duration + span

    def sample(self, t, horizon_s=0.1, frames=10):
        """Ten future native frames (q, dq, root wxyz) from time ``t`` of the turn."""
        times = float(t) + horizon_s * np.arange(frames)
        q = np.tile(self.q_hold, (frames, 1))
        dq = np.zeros_like(q)
        if self.march is not None:
            q, dq = self.march(times, q, dq)
        root = rotate_yaw(np.tile([1., 0., 0., 0.], (frames, 1)), self.yaw_at(times))
        return q, dq, root
