"""Per-launch local UI mailbox; only affects the original virtual elastic band."""
import json
from pathlib import Path
import time


class OperatorLink:
    def __init__(self, directory, env):
        self.directory = Path(directory)
        self.env = env
        self.seen = None
        self.last_status = 0.0
        env.operator_control_ready = False

    def update(self):
        lifecycle = getattr(self.env, 'episode_lifecycle', None)
        request = self.directory / 'request.json'
        try:
            packet = json.loads(request.read_text())
            if (packet.get('id') != self.seen and (lifecycle is None or
                    packet.get('scene_generation') == lifecycle.context['scene_generation'])):
                self.seen = packet.get('id')
                if packet.get('action') == 'control_ready':
                    self.env.operator_control_ready = True
                elif (packet.get('action') == 'release' and self.env.operator_control_ready
                      and getattr(self.env, 'operator_input_ready', True)
                      and (lifecycle is None or lifecycle.status(True)['can_release'])):
                    if self.env.elastic_band:
                        self.env.elastic_band.enable = False
                elif packet.get('action') == 'record_toggle':
                    capture = getattr(self.env, 'capture_controller', None)
                    if lifecycle is not None:
                        lifecycle.toggle_recording(self.env.operator_control_ready and
                                                   getattr(self.env, 'operator_input_ready', True))
                    elif capture is not None:
                        capture.request_recording(not capture.recording)
                elif lifecycle is not None and packet.get('action') in ('restore_scene', 'randomize_scene'):
                    if lifecycle.prepare('restore' if packet['action'] == 'restore_scene' else 'randomize'):
                        self.last_status = 0.  # Publish switching before the runtime leaves its loop.
        except (FileNotFoundError, ValueError):
            pass
        now = time.monotonic()
        if now - self.last_status < 0.1:
            return
        self.last_status = now
        status = dict(monotonic_time=now,
                      input_ready=getattr(self.env, 'operator_input_ready', True),
                      input_error=getattr(self.env, 'operator_input_error', None),
                      pico_stream_mode=getattr(self.env, 'operator_stream_mode', None),
                      control_ready=self.env.operator_control_ready,
                      band_enabled=bool(self.env.elastic_band and self.env.elastic_band.enable),
                      base_height=float(self.env.state_0.joint_q.numpy()[2]))
        capture = getattr(self.env, 'capture_controller', None)
        status.update(camera_ready=capture is not None,
                      recording=bool(capture and capture.recording),
                      episode=capture.episode if capture else None)
        if lifecycle is not None:
            status.update(lifecycle.status(self.env.operator_control_ready and
                                           getattr(self.env, 'operator_input_ready', True)))
        temporary = self.directory / 'status.tmp'
        temporary.write_text(json.dumps(status))
        temporary.replace(self.directory / 'status.json')
