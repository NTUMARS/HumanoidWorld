"""Small, asynchronous agent camera inputs from already rendered RGB frames.

The recording worker encodes one view; the physics owner reads a bounded latest
frame mailbox without waiting. Source steps/times describe the rendered state,
which may precede the agent's current numeric observation.
"""
import base64
from copy import deepcopy
import math
import json

import numpy as np

MAX_EDGE_PX = 320
JPEG_QUALITY = 70
MAX_PAYLOAD_BYTES = 256*1024


def encode_agent_frame(images: dict, packet: dict) -> dict:
    """Encode the head view (otherwise chest/third-person) as a bounded JPEG data URL."""
    import cv2

    if not images:
        raise ValueError('Agent visual feedback requires a rendered camera')
    name = next((name for name in ('head_camera', 'third_person') if name in images), sorted(images)[0])
    rgb = np.asarray(images[name])
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) <= 0:
        raise ValueError('Agent camera frame must be nonempty uint8 RGB [height, width, 3]')
    height, width = rgb.shape[:2]
    scale = min(1., MAX_EDGE_PX/max(height, width))
    if scale < 1.:
        rgb = cv2.resize(rgb, (max(1, round(width*scale)), max(1, round(height*scale))),
                         interpolation=cv2.INTER_AREA)
    ok, encoded = cv2.imencode('.jpg', cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                               [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    if not ok:
        raise RuntimeError('Agent camera JPEG encoding failed')
    return dict(schema_version=1, available=True, camera=name, mime_type='image/jpeg',
                width=rgb.shape[1], height=rgb.shape[0], jpeg_quality=JPEG_QUALITY,
                image_url='data:image/jpeg;base64,' + base64.b64encode(encoded).decode('ascii'),
                source_step=packet['sequence'], source_sim_time_s=packet['sim_time'],
                scene_id=packet.get('scene_id'), scene_generation=packet.get('scene_generation'))


class LatestVisualFrame:
    """One fixed-capacity shared frame with nonblocking writer/reader locks.

    A multiprocessing Queue's get_nowait can wait for the remainder of a large
    pipe message. Shared storage avoids partial-message waits and feeder-thread
    shutdown. A busy lock drops the write/read instead of blocking physics.
    """
    def __init__(self, context):
        self.buffer = context.Array('B', MAX_PAYLOAD_BYTES, lock=True)
        self.size = context.Value('I', 0, lock=False)
        self.revision = context.Value('Q', 0, lock=False)

    def publish(self, frame: dict) -> bool:
        payload = json.dumps(frame, allow_nan=False, separators=(',', ':')).encode('utf-8')
        if len(payload) > MAX_PAYLOAD_BYTES:
            raise ValueError('Agent camera payload exceeds the fixed mailbox capacity')
        lock = self.buffer.get_lock()
        if not lock.acquire(False):
            return False
        try:
            memoryview(self.buffer.get_obj()).cast('B')[:len(payload)] = payload
            self.size.value = len(payload)
            self.revision.value += 1
            return True
        finally:
            lock.release()

    def read_after(self, revision: int) -> tuple[int, dict] | None:
        lock = self.buffer.get_lock()
        if not lock.acquire(False):
            return None
        try:
            if self.revision.value == revision:
                return None
            current = self.revision.value
            payload = bytes(memoryview(self.buffer.get_obj()).cast('B')[:self.size.value])
        finally:
            lock.release()
        return current, json.loads(payload)


def visual_feedback_for_observation(frame: dict | None, *, step: int, sim_time_s: float,
                                    scene_generation: int) -> dict:
    """Describe frame age explicitly; missing/different-generation/future frames are unavailable."""
    unavailable = dict(available=False, step=step, reason='no_completed_frame')
    if frame is None:
        return unavailable
    if frame.get('scene_generation') != scene_generation:
        return dict(unavailable, reason='different_scene_generation')
    source_step, source_time = frame['source_step'], frame['source_sim_time_s']
    if (type(source_step) is not int or source_step < 0 or not math.isfinite(source_time)
            or source_time < 0):
        raise ValueError('Invalid agent camera source step/time')
    if source_step > step or source_time > sim_time_s + 1e-9:
        return dict(unavailable, reason='frame_ahead_of_observation')
    return dict(deepcopy(frame), observation_step=step, age_steps=step-source_step,
                age_sim_time_s=max(0., sim_time_s-source_time), alignment='latest_completed_frame')
