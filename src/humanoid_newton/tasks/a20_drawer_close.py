"""a20_drawer_close (benchmark A29): push the eai room cabinet's pulled-out top drawer shut.

Configuration: ``configs/tasks/a20_drawer_close.yaml``. A local reconstruction of the collection task's checker for
policy evaluation; the collection code (expert, screening) is on the collection server only, so ``play_expert``
raises. The checker follows the expert dataset's own (HF ``humanoid-benchmark/a29-drawer-close-expert-v1``,
``meta/sim_episodes.jsonl`` ``checker.predicates``):

* ``ordered_drawer_close``: the events hand_on_drawer_front (a hand link touches the top drawer) ->
  drawer_closed (the slide within ``closed_open_m`` for ``closed_hold_s``) -> hand_clear_of_drawer (every hand
  link origin ``hand_clearance_m`` from the drawer's front panel), in that order;
* ``drawer_closed`` now, ``other_drawers_unmoved`` (the two other slides), the cabinet unmoved, standing.

The events are kept per control period by ``on_period`` (it runs while an episode is recorded, as in the policy
evaluation runner). The hand clearance uses link origins, so the finger surfaces can be a few cm closer.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from humanoid_newton.env.task_env import ExpertFailure, TaskEnv

HANDS = ('/g1/left_hand', '/g1/right_hand')


class a20_drawer_close(TaskEnv):  # noqa: N801 (RoboDojo rule: class name == task id)
    read_contacts = True

    def __init__(self, config, run=None):
        super().__init__(config, run)
        self._clear_state()

    def _clear_state(self):
        self.events, self._closed_since, self._start_q, self._sample = [], None, None, {}

    def _joint(self, name):
        return f"{self.config['expert']['cabinet']}/physics/{name}"

    def reset(self, seed, levels=()):
        self._clear_state()
        observation = super().reset(seed, levels)
        expert = self.config['expert']
        scene = self.scene
        self._drawer_body = scene.body_index(f"{expert['cabinet']}/{expert['drawer_body']}")
        self._hand_bodies = [i for i, label in enumerate(scene.labels) if any(h in label for h in HANDS)]
        if not self._hand_bodies:
            raise RuntimeError('a20_drawer_close: no hand links found')
        self._start_q = {name: scene.joint_q(self._joint(name))
                         for name in [expert['drawer_joint'], *expert['other_drawer_joints']]}
        opening = self._start_q[expert['drawer_joint']]
        if abs(opening - self.config['success']['drawer_initial_open_m']) > .005:
            self.notices.append(f'top drawer starts {opening*1000:.1f} mm out, configured '
                                f"{self.config['success']['drawer_initial_open_m']*1000:.0f} mm")
        self.on_period()
        return dict(self.get_obs(), randomization=observation['randomization'])

    # measurement ------------------------------------------------------------------------------------------------

    def _hand_touches_drawer(self):
        contacts = getattr(self, 'contacts', None)
        if contacts is None:
            return False
        hands = set(self._hand_bodies)
        return any((p.body_a in hands and p.body_b == self._drawer_body) or
                   (p.body_b in hands and p.body_a == self._drawer_body) for p in contacts.pairs)

    def _hand_clearance_m(self):
        """Smallest distance from a hand link origin to the drawer's front panel box."""
        expert = self.config['expert']
        body_q = self.scene.body_q()
        position, quat_xyzw = body_q[self._drawer_body, :3], body_q[self._drawer_body, 3:7]
        to_local = Rotation.from_quat(quat_xyzw).inv()
        local = to_local.apply(body_q[self._hand_bodies, :3] - position) - expert['front_panel_centre_local_m']
        outside = np.maximum(np.abs(local) - expert['front_panel_half_size_m'], 0.)
        return float(np.linalg.norm(outside, axis=1).min())

    def on_period(self):
        if self._start_q is None:
            return
        expert, success, now = self.config['expert'], self.config['success'], self.scene.sim_time_s
        opening = self.scene.joint_q(self._joint(expert['drawer_joint']))
        names = [e['event'] for e in self.events]
        touching = self._hand_touches_drawer()
        clearance = self._hand_clearance_m()
        if touching and not names:
            self.events.append(dict(event='hand_on_drawer_front', time_s=now))
        if opening <= success['closed_open_m']:
            self._closed_since = now if self._closed_since is None else self._closed_since
        else:
            self._closed_since = None
        held = 0. if self._closed_since is None else now - self._closed_since
        names = [e['event'] for e in self.events]
        if names == ['hand_on_drawer_front'] and held + 1e-9 >= success['closed_hold_s']:
            self.events.append(dict(event='drawer_closed', time_s=now))
        names = [e['event'] for e in self.events]
        if names == ['hand_on_drawer_front', 'drawer_closed'] and not touching and \
                clearance >= success['hand_clearance_m']:
            self.events.append(dict(event='hand_clear_of_drawer', time_s=now))
        if self._closed_since is None and 'drawer_closed' in names:
            # Re-opened after closing: the closed and clear events no longer stand.
            self.events = self.events[:1]
        other = max(abs(self.scene.joint_q(self._joint(n)) - self._start_q[n]) for n in expert['other_drawer_joints'])
        self._sample = dict(open_m=opening, closed_hold_s=held, hand_touching=touching, hand_clearance_m=clearance,
                            other_drawers_moved_m=other)

    def task_state(self):
        return dict(self._sample, events=list(self.events))

    # expert and checker -----------------------------------------------------------------------------------------

    def play_expert(self):
        raise ExpertFailure('a20_drawer_close: the collection expert is on the collection server only (not ported)')

    def run_reward(self):
        expert, success, reward = self.config['expert'], self.config['success'], self.reward
        sample = self._sample
        clear_now = not sample.get('hand_touching', True) and \
            sample.get('hand_clearance_m', 0.) >= success['hand_clearance_m']
        return reward.check([
            reward.custom('ordered_drawer_close', [e['event'] for e in self.events] ==
                          ['hand_on_drawer_front', 'drawer_closed', 'hand_clear_of_drawer'], events=list(self.events)),
            reward.custom('drawer_closed', sample.get('open_m', 1.) <= success['closed_open_m'] and
                          sample.get('closed_hold_s', 0.) + 1e-9 >= success['closed_hold_s'],
                          open_m=sample.get('open_m'), hold_s=sample.get('closed_hold_s')),
            reward.custom('hand_clear_of_drawer', clear_now, clearance_m=sample.get('hand_clearance_m')),
            reward.custom('other_drawers_unmoved', sample.get('other_drawers_moved_m', 1.) <=
                          success['other_drawers_moved_m'], moved_m=sample.get('other_drawers_moved_m')),
            reward.props_unmoved(f"{expert['cabinet']}/cabinet", success['cabinet_moved_m']),
            reward.standing(),
        ])
