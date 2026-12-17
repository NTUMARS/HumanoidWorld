"""Loopback DDS lockstep: one completed SONIC action per four 5 ms steps."""
import secrets
import time

MAGIC = 0x53494D31


class SimulationClock:
    def __init__(self, timeout_s=15.):
        self.session = secrets.randbelow(2**32 - 1) + 1
        self.timeout_s = timeout_s
        self.pending_since = None
        self.last_ack_step = None
        self.last_requested_policy_step = None
        self.policy_updates = 0
        self.wait_seconds = 0.

    def stamp(self, obs, step):
        if step < 0 or step * 5 >= 2**32:
            raise ValueError('Simulation clock exceeded its DDS tick range; restart')
        obs.update(sim_tick_ms=step * 5, sim_clock_session=self.session)
        if step % 4 == 0:
            self.last_requested_policy_step = step

    def stamp_paused(self, obs):
        """Retain an issued boundary, including an ACK not yet observed by the host.

        SONIC can finish the already-issued policy request before ready() observes
        its ACK. Reverting that request to the previous ACK during a skill-phase
        pause would send SONIC a backward tick and terminate the session.
        """
        issued = [step for step in (self.last_ack_step, self.last_requested_policy_step)
                  if step is not None]
        if issued:
            self.stamp(obs, max(issued))

    def ready(self, command, step):
        """Called with the bridge command lock held; timeout never applies stale actions."""
        expected = (MAGIC, (step // 4) * 20, self.session)
        now = time.monotonic()
        if tuple(command.reserve[:3]) == expected:
            if step % 4 == 0 and self.last_ack_step != step:
                if self.pending_since is not None:
                    self.wait_seconds += now - self.pending_since
                self.policy_updates += 1
                self.last_ack_step = step
            self.pending_since = None
            return True
        if self.pending_since is None:
            self.pending_since = now
        if now - self.pending_since > self.timeout_s:
            raise TimeoutError(f'No matching SONIC action for simulation step {step}; physics stopped')
        return False

    def wait_for_action(self, bridge, step, poll_timeout_s=.005):
        """Bounded wait; wake on matching DDS acknowledgement, not the next tick.

        Caller holds no bridge locks. Predicate and notification use the same
        lock to avoid lost wakeups. Short timeout keeps UI and state heartbeat
        servicing active; the existing overall policy timeout is unchanged.
        """
        with bridge.low_cmd_condition:
            return bridge.low_cmd_condition.wait_for(
                lambda: self.ready(bridge.low_cmd, step), timeout=poll_timeout_s)


class RealtimePacer:
    """Wall-clock pacing for completed fixed steps, never action-wait iterations.

    Bound accumulated lag so a long stall cannot create seconds of catch-up.
    Rebasing changes only the wall deadline, never physics dt or policy time.
    """
    def __init__(self, dt_s, max_lag_s=.05):
        self.dt_s = dt_s
        self.max_lag_s = max_lag_s
        self.deadline = None

    def reset(self, now):
        self.deadline = now

    def completed_step_delay(self, now):
        if self.deadline is None:
            raise RuntimeError('Pacer must be reset before advancing')
        self.deadline += self.dt_s
        if now - self.deadline > self.max_lag_s:
            self.deadline = now
        return max(0., self.deadline - now)
