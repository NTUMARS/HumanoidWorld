"""Success predicates and staged scores for v2 tasks (the RoboDojo reward manager for one environment).

A task's ``run_reward()`` returns ``self.reward.check([...])`` built from this manager's predicates. Each
predicate measures the simulation when it is called, through ``env.scene`` and ``env.robot`` only, in SI units
(degrees where the argument name says so), and returns a ``bool``. Every call is also logged with its arguments
and the measured quantity, so ``check`` and ``score`` keep per-predicate results (``last``, ``last_score``,
``summary()``) for the episode record without changing the bool contract. Name a task-specific bool with
``custom`` so it is kept too.

``props_unmoved`` compares with the episode's start poses: ``env.episode['start_body_q']`` as ``TaskEnv.reset``
records it after randomization and settling, or the snapshot ``reset()`` takes when called at that point (an env
without that record). Props must not move; the 5 mm default only absorbs solver noise.
"""
from __future__ import annotations

import math

import numpy as np

ROBOT_LABEL = 'pelvis'  # body_within / body_in_box read the robot pelvis from RobotManager.pelvis_pose()


def wrap_deg(angle: float) -> float:
    """Angle in [-180, 180)."""
    return (angle + 180.) % 360. - 180.


def yaw_deg(quat_wxyz) -> float:
    """Heading of a (w, x, y, z) quaternion about the world z axis, in degrees."""
    w, x, y, z = (float(v) for v in quat_wxyz)
    return math.degrees(math.atan2(2. * (w * z + x * y), 1. - 2. * (y * y + z * z)))


def _number(value, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)) or not math.isfinite(value):
        raise ValueError(f'{what} must be a finite number, got {value!r}')
    return float(value)


class RewardManager:
    """Predicate library with per-predicate results; one instance per ``TaskEnv`` (``env.reward``)."""

    def __init__(self, env):
        self.env = env
        self.last: list[dict] = []  # results of the latest check(): name, args, value, measured
        self.last_score: dict | None = None  # stages of the latest score()
        self.success: bool | None = None  # value of the latest check()
        self._log: list[dict] = []
        self._start: dict | None = None

    def reset(self) -> None:
        """Start of an episode: clear the results and snapshot every body's pose (Newton order)."""
        scene = self.env.scene
        self._start = dict(episode=getattr(self.env, 'episode', None), body_q=np.array(scene.body_q(), dtype=float))
        self.last, self.last_score, self.success, self._log = [], None, None, []

    def summary(self) -> dict:
        """JSON-ready record of the latest check() and score() for the episode's checker summary."""
        return dict(success=self.success, predicates=self.last, score=self.last_score)

    def check(self, predicates) -> bool:
        """True when every predicate holds; the named results are kept in ``self.last``."""
        values = [bool(value) for value in predicates]
        if not values:
            raise ValueError('check() needs at least one predicate')
        self.last = self._claim(values)
        self.success = all(values)
        return self.success

    def score(self, stages) -> float:
        """Highest stage score (0-100) whose predicates all hold, 0 when none does (RoboDojo ``get_score``).

        ``stages``: ``[(score, [predicates...]), ...]``; a predicate may serve several stages, for example
        ``near, facing = rm.body_within(...), rm.heading_within(...)`` then ``[(50., [near]), (100., [near,
        facing])]``. ``self.last_score`` keeps each stage's values and the predicates evaluated since the previous
        check()/score() (names, arguments, measurements).
        """
        stages = [(_number(value, 'Stage score'), [bool(item) for item in predicates]) for value, predicates in stages]
        if not stages:
            raise ValueError('score() needs at least one stage')
        for value, predicates in stages:
            if not 0. <= value <= 100.:
                raise ValueError(f'Stage score must lie in [0, 100], got {value}')
            if not predicates:
                raise ValueError(f'Stage {value} needs at least one predicate')
        evaluated, self._log = self._log, []
        best, rows = 0., []
        for value, predicates in stages:
            held = all(predicates)
            rows.append(dict(score=value, held=held, values=predicates))
            if held:
                best = max(best, value)
        self.last_score = dict(score=best, stages=rows, predicates=evaluated)
        return best

    def custom(self, name: str, value, **measured) -> bool:
        """A task-specific bool, logged under ``name`` like the built-in predicates."""
        return self._record(name, {}, value, **measured)

    def body_within(self, label: str, xy, radius_m: float) -> bool:
        """Body (or the robot pelvis, label ``'pelvis'``) within ``radius_m`` of ``xy`` in the floor plane."""
        target = np.asarray(xy, dtype=float)[:2]
        distance = float(np.hypot(*(self._position(label)[:2] - target)))
        return self._record('body_within', dict(label=label, xy=target.tolist(), radius_m=float(radius_m)),
                            distance <= radius_m, distance_m=distance)

    def heading_within(self, yaw_deg: float, tol_deg: float) -> bool:
        """Robot heading (measured pelvis yaw) within ``tol_deg`` of ``yaw_deg``, wrapped at +-180 deg."""
        measured = self._robot_yaw_deg()
        error = wrap_deg(measured - float(yaw_deg))
        return self._record('heading_within', dict(yaw_deg=float(yaw_deg), tol_deg=float(tol_deg)),
                            abs(error) <= tol_deg, yaw_deg=measured, error_deg=error)

    def standing(self, min_pelvis_z_m: float = .6) -> bool:
        """Robot not fallen: measured pelvis height at least ``min_pelvis_z_m`` (standing under SONIC: ~0.785 m)."""
        position, _ = self.env.robot.pelvis_pose()
        height = float(position[2])
        return self._record('standing', dict(min_pelvis_z_m=float(min_pelvis_z_m)), height >= min_pelvis_z_m,
                            pelvis_z_m=height)

    def joint_between(self, name: str, low_deg: float, high_deg: float) -> bool:
        """A revolute joint's position (``SceneManager.joint_q``, radians) within [low_deg, high_deg]."""
        angle = math.degrees(float(self.env.scene.joint_q(name)))
        return self._record('joint_between', dict(name=name, low_deg=float(low_deg), high_deg=float(high_deg)),
                            low_deg <= angle <= high_deg, angle_deg=angle)

    def body_in_box(self, label: str, box_min, box_max) -> bool:
        """Body (or the robot pelvis) origin inside the world axis-aligned box [box_min, box_max] (metres)."""
        position = self._position(label)
        low, high = np.asarray(box_min, dtype=float), np.asarray(box_max, dtype=float)
        if low.shape != (3,) or high.shape != (3,) or np.any(low > high):
            raise ValueError(f'body_in_box needs box_min <= box_max, 3 values each: {box_min}, {box_max}')
        inside = bool(np.all(position >= low) and np.all(position <= high))
        return self._record('body_in_box', dict(label=label, box_min=low.tolist(), box_max=high.tolist()), inside,
                            position_m=position.tolist())

    def props_unmoved(self, labels, tol_m: float = .005) -> bool:
        """No listed body moved more than ``tol_m`` from its pose at the episode start.

        A label is an exact scene body label, a label suffix, or a prim path segment such as a layout instance
        name; a name matching several bodies (an articulated prop) checks all of them.
        """
        labels = [labels] if isinstance(labels, str) else list(labels)
        if not labels:
            raise ValueError('props_unmoved needs at least one label')
        start, now = self._start_body_q(), np.asarray(self.env.scene.body_q(), dtype=float)
        displacement, rotation = {}, {}
        for label in labels:
            rows = self._rows(label)
            displacement[label] = float(np.linalg.norm(now[rows, :3] - start[rows, :3], axis=1).max())
            # Body quaternions share one storage order, so |<q0, q1>| gives the rotation angle in any order.
            dots = np.abs(np.sum(now[rows, 3:7] * start[rows, 3:7], axis=1)).clip(0., 1.)
            rotation[label] = float(np.degrees(2. * np.arccos(dots)).max())
        return self._record('props_unmoved', dict(labels=labels, tol_m=float(tol_m)),
                            max(displacement.values()) <= tol_m, displacement_m=displacement, rotation_deg=rotation)

    def body_raised(self, label: str, min_rise_m: float) -> bool:
        """A body (exact label, suffix or instance name; its lowest body when several) at least ``min_rise_m`` higher
        than at the episode start (a lifted object)."""
        rows = self._rows(label)
        start, now = self._start_body_q(), np.asarray(self.env.scene.body_q(), dtype=float)
        rise = float(np.min(now[rows, 2] - start[rows, 2]))
        return self._record('body_raised', dict(label=label, min_rise_m=float(min_rise_m)), rise >= min_rise_m,
                            rise_m=rise)

    def _position(self, label: str) -> np.ndarray:
        if label == ROBOT_LABEL:
            position, _ = self.env.robot.pelvis_pose()
        else:
            position, _ = self.env.scene.body_pose(label)
        return np.asarray(position, dtype=float)[:3]

    def _robot_yaw_deg(self) -> float:
        _, quat_wxyz = self.env.robot.pelvis_pose()
        return yaw_deg(quat_wxyz)

    def _start_body_q(self) -> np.ndarray:
        episode = getattr(self.env, 'episode', None)
        if self._start is not None and self._start['episode'] is episode:
            return self._start['body_q']  # reset() ran for this episode
        if isinstance(episode, dict) and episode.get('start_body_q') is not None:
            return np.asarray(episode['start_body_q'], dtype=float)
        raise RuntimeError('props_unmoved needs the episode start: TaskEnv.reset records env.episode["start_body_q"], '
                           'or call RewardManager.reset() at the end of the reset')

    def _rows(self, label: str) -> list[int]:
        labels = list(self.env.scene.labels)
        if label in labels:
            return [labels.index(label)]
        rows = [i for i, name in enumerate(labels) if name.endswith('/' + label)]
        rows = rows or [i for i, name in enumerate(labels) if f'/{label}/' in name]
        if not rows:
            raise KeyError(f'No body labelled {label!r}: give a scene body label, a label suffix or an instance name')
        return rows

    def _record(self, name: str, args: dict, value, **measured) -> bool:
        value = bool(value)
        self._log.append(dict(name=name, args=args, value=value, measured=measured))
        return value

    def _claim(self, values: list[bool]) -> list[dict]:
        """Records of the predicates just evaluated, in order; unnamed entries when the log does not line up
        (a raw bool in the list, or predicates evaluated in between)."""
        log, self._log = self._log, []
        tail = log[len(log) - len(values):] if len(log) >= len(values) else []
        if [record['value'] for record in tail] == values:
            return tail
        return [dict(name=f'predicate_{index}', args={}, value=value, measured={})
                for index, value in enumerate(values)]
