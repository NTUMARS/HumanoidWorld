"""Measure parcel slip against the loaded wrist midpoint in torso coordinates."""

from __future__ import annotations

import math

import numpy as np
from scipy.spatial.transform import Rotation


RULE = 'a12_parcel_stability_v1'
MAX_SLIP_M = 0.05
BODY_NAMES = ('parcel', 'torso_link', 'left_wrist_yaw_link', 'right_wrist_yaw_link')


class ParcelStability:
    def __init__(self, labels, parcel_center):
        names = [label.rsplit('/', 1)[-1] for label in labels]
        self.indices = [names.index(name) for name in BODY_NAMES]
        self.parcel_center = parcel_center
        self.start = None
        self.samples = 0
        self.maximum_m = 0.0
        self.maximum_at_s = None

    def observe(self, body_q, time_s):
        parcel, torso, left, right = np.asarray(body_q)[self.indices]
        center = parcel[:3] + Rotation.from_quat(parcel[3:]).apply(self.parcel_center)
        wrists = 0.5 * (left[:3] + right[:3])
        offset = Rotation.from_quat(torso[3:]).apply(center - wrists, inverse=True)
        if self.start is None:
            self.start = offset
        slip = float(np.linalg.norm(offset - self.start))
        if not math.isfinite(slip) or not math.isfinite(time_s):
            raise ValueError('A12 parcel stability requires finite pose and clock measurements')
        if self.maximum_at_s is None or slip > self.maximum_m:
            self.maximum_m, self.maximum_at_s = slip, time_s
        self.samples += 1

    def report(self):
        return dict(
            rule=RULE,
            samples=self.samples,
            max_slip_m=self.maximum_m,
            max_slip_at_s=self.maximum_at_s,
            limit_m=MAX_SLIP_M,
        )


def retained(measured):
    stability = measured['stability']
    return (
        stability['rule'] == RULE
        and stability['samples'] > 1
        and measured['first_drop_s'] is None
        and 0.0 <= stability['max_slip_m'] <= MAX_SLIP_M
    )


def with_stability(rows, stability):
    """Keep the contact audit and update the A12 retention predicate."""
    updated = []
    for row in rows:
        if row['name'] == 'parcel_retained':
            measured = dict(row['measured'], stability=stability)
            row = dict(row, measured=measured, value=retained(measured))
        updated.append(row)
    return updated


def retention_class(base):
    if hasattr(base, 'a12_stability'):
        return base

    class StableParcel(base):
        a12_stability = None

        def prepare_episode_state(self):
            super().prepare_episode_state()
            self.a12_stability = None

        def _emit_frame(self):
            if self._frame_index == -1:
                self.a12_stability = ParcelStability(self.scene.labels, self.parcel_center)
                self.a12_stability.observe(self.scene.body_q(), self.scene.sim_time_s)
            return super()._emit_frame()

        def on_period(self):
            super().on_period()
            if self.a12_stability is not None:
                self.a12_stability.observe(self.scene.body_q(), self.scene.sim_time_s)

        def run_reward(self):
            success = super().run_reward()
            if self.a12_stability is None:
                return success
            self.reward.last = with_stability(self.reward.last, self.a12_stability.report())
            self.reward.success = all(row['value'] for row in self.reward.last)
            return self.reward.success

    return StableParcel
