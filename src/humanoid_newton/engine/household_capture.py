"""Current-step household evidence using the existing Newton contact reader.

Pinned integration: Newton 1.5.1 SolverMuJoCo.update_contacts(contacts, state).
The physical owner calls this after stepping, never from the RGB worker.
"""
import numpy as np

from .benchmark_snapshot import capture_benchmark_snapshot
from .contacts import ContactSnapshot, NewtonContactReader


class HouseholdSnapshotCapture:
    def __init__(self, manager, solver):
        self.manager, self.solver = manager, solver
        self.reader = NewtonContactReader(manager)

    def initial(self, step, sim_time_s):
        snapshot = capture_benchmark_snapshot(self.manager.get_model(), self.manager.get_state_0(),
            ContactSnapshot(step, ()), step=step, sim_time_s=sim_time_s)
        # No solver contact reading has occurred at this boundary.
        snapshot['contact_overflow'] = None
        snapshot['contact_forces'] = []
        return snapshot

    def capture(self, step, sim_time_s):
        self.solver.update_contacts(self.manager.get_contacts(), self.manager.get_state_0())
        contacts = self.reader.capture(step)
        force = self.manager.get_contacts().force.numpy()[:len(contacts.pairs)].copy()
        snapshot = capture_benchmark_snapshot(self.manager.get_model(), self.manager.get_state_0(),
            contacts, step=step, sim_time_s=sim_time_s)
        if force.shape != (len(contacts.pairs), 6) or not np.isfinite(force).all():
            raise ValueError('Invalid current-step contact force array')
        snapshot['contact_forces'] = force.tolist()
        return snapshot
