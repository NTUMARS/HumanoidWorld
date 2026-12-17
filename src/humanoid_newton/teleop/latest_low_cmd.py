"""SONIC's rt/lowcmd without a per-message Python callback.

SONIC republishes its latest LowCmd at about 500 Hz of wall time while it waits for the next
simulation state. The stock bridge subscriber decoded every one of them in a listener thread
(about 280,000 decodes in a 20 s rollout), and that thread competed for the
GIL with the simulation loop. Lockstep only ever uses the newest command, and the DataReader's
default history (KeepLast 1) already keeps only that one, so this reader drops the listener and
decodes the newest sample only while the simulation waits for SONIC's acknowledgement.

HB_LATEST_LOWCMD=0 restores the stock listener (for A/B checks).
"""
import os
import time


def enabled():
    return os.environ.get('HB_LATEST_LOWCMD', '1') != '0'


class LatestLowCmd:
    def __init__(self, bridge, poll_s=2e-4):
        from cyclonedds.internal import InvalidSample
        from cyclonedds.sub import DataReader
        from cyclonedds.topic import Topic
        from unitree_sdk2py.core.channel import ChannelFactory

        bridge.low_cmd_suber.Close()  # stop the per-message listener and its queue thread
        bridge.low_cmd_suber = None
        participant = ChannelFactory()._ChannelFactory__participant
        self._reader = DataReader(participant, Topic(participant, 'rt/lowcmd', type(bridge.low_cmd)))
        self._invalid = InvalidSample
        self.bridge, self.poll_s = bridge, poll_s

    def refresh(self):
        """Apply the newest LowCmd, if one arrived since the last call; same bookkeeping as the listener."""
        samples = self._reader.take(1)
        if samples and not isinstance(samples[-1], self._invalid):
            self.bridge.LowCmdHandler(samples[-1])
            return True
        return False

    def wait_for_action(self, clock, step, timeout_s=.005):
        """Same contract as SimulationClock.wait_for_action: True once SONIC acknowledged `step`."""
        deadline = time.monotonic() + timeout_s
        while True:
            self.refresh()
            with self.bridge.low_cmd_condition:
                if clock.ready(self.bridge.low_cmd, step):
                    return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(self.poll_s)
