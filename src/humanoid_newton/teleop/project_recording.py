"""Toggleable synchronized RGB/state episodes using the delivered H.264 writer."""
import json
from pathlib import Path
import time
import uuid
from copy import deepcopy


class ProjectEpisode:
    def __init__(self, directory: Path, metadata: dict):
        self.directory, self.metadata = Path(directory), deepcopy(metadata)
        self.path = None
        self.states = None
        self.writers = {}
        self.count = 0

    def start(self, dropped_before=0):
        if self.states is not None:
            raise RuntimeError('Episode already recording')
        self.path = self.directory / (time.strftime('episode_%Y%m%d_%H%M%S_') + uuid.uuid4().hex[:8])
        self.path.mkdir(parents=True, exist_ok=False)
        (self.path / 'metadata.json').write_text(json.dumps(
            dict(self.metadata, episode_id=self.path.name), indent=2))
        self.states = (self.path / 'states.jsonl').open('x')
        self.count = 0
        self.first_dropped = self.last_dropped = dropped_before

    def append(self, images: dict, state: dict):
        from gear_sonic.utils.video import H264Writer
        if self.states is None:
            return
        for name, rgb in images.items():
            if name not in self.writers:
                self.writers[name] = H264Writer(self.path / f'{name}.mp4', self.metadata['nominal_fps'],
                                               rgb.shape[1], rgb.shape[0])
            self.writers[name].write(rgb)
        self.states.write(json.dumps({**state, 'frame': self.count}) + '\n')
        self.states.flush()
        self.last_dropped = state.get('dropped_before', self.last_dropped)
        self.count += 1

    def close(self, error=None, dropped_total=None):
        if self.states is None:
            return
        errors = [str(error)] if error else []
        for writer in self.writers.values():
            try:
                writer.release()
            except Exception as exc:
                errors.append(str(exc))
        self.states.close()
        self.states = None
        self.writers = {}
        drops = max(0, (self.last_dropped if dropped_total is None else dropped_total) - self.first_dropped)
        (self.path / 'summary.json').write_text(json.dumps(dict(frames=self.count,
            closed_cleanly=not errors, snapshot_drops=drops,
            recording_complete=not errors and drops == 0 and self.count > 0,
            error='; '.join(errors) or None), indent=2))
        if errors and error is None:
            raise RuntimeError('; '.join(errors))
