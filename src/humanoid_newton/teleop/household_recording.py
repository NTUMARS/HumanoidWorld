"""Episode-boundary hook for both existing operator loops and agent observations."""
from copy import deepcopy
import json

from humanoid_newton.engine.household_capture import HouseholdSnapshotCapture
from humanoid_newton.runtime.household_recording import HouseholdEvidenceWriter
from humanoid_newton.runtime.agent_observation import household_privileged_information, native_contact_feedback


class HouseholdRecording:
    def __init__(self, manager, solver, configuration, scene):
        self.capture = HouseholdSnapshotCapture(manager, solver)
        self.configuration, self.scene = deepcopy(configuration), deepcopy(scene)
        if configuration['scene_id'] != scene['id']:
            raise ValueError('Household recording scene mismatch')
        self.writer = None
        self.last_episode = None
        self.latest = None
        self.result = None
        self.last_feedback = None
        self.latest_snapshot = None

    def sync(self, recorder, step, sim_time_s):
        active = recorder.recording and recorder.pending is not False
        if self.writer is not None and (not active or str(recorder.episode) != self.last_episode):
            self.close()
        if active and self.writer is None:
            if str(recorder.episode) == self.last_episode:
                return
            self.writer = HouseholdEvidenceWriter(recorder.episode, self.configuration,
                self.capture.initial(step, sim_time_s), scene=self.scene)
            self.last_episode = str(recorder.episode)
            self.latest = None
            self.last_feedback = None
            self.latest_snapshot = self.writer.header['initial_snapshot']

    def update(self, step, sim_time_s):
        if self.writer is None:
            return None
        snapshot = self.capture.capture(step, sim_time_s)
        self.latest = self.writer.append(snapshot)
        self.latest_snapshot = snapshot
        feedback = self.writer.checker.feedback()
        # Human operators see compact checker state; agent access is separately configured.
        # Emit only changes; detailed numeric evidence remains in the sidecars.
        if feedback != self.last_feedback:
            print('Household checker: ' + json.dumps(feedback, ensure_ascii=False), flush=True)
            self.last_feedback = feedback
        return feedback

    def feedback(self):
        if self.writer is None:
            return dict(task_id=self.configuration['task']['id'], current_stage=None,
                        reason='recording_not_active', completed_stages=[], current_count=0)
        feedback = self.writer.checker.feedback()
        return feedback

    def privileged_information(self, step: int) -> dict:
        """Reuse evaluator evidence; this does not capture contacts or advance time."""
        if self.writer is None or self.latest_snapshot is None:
            return dict(step=step, available=False, reason='recording_not_active')
        if self.latest_snapshot['step'] != step:
            raise ValueError('Household truth does not match the agent observation step')
        return household_privileged_information(self.writer.configuration, self.scene, self.latest_snapshot)

    def contact_feedback(self, step: int) -> dict:
        if self.writer is None or self.latest_snapshot is None:
            return dict(step=step, available=False, contacts=[], reason='recording_not_active')
        return native_contact_feedback(self.latest_snapshot, step)

    def close(self, error=None):
        if self.writer is not None:
            self.result = self.writer.close(error=error)
            self.writer = None
            self.latest_snapshot = None
        return self.result
