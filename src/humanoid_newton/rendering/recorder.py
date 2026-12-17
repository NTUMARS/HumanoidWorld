"""Stream one RGB frame per camera to bounded ffmpeg pipes; metadata is JSONL."""
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess

from humanoid_newton.engine.rendering import validate_resolution


def validate_videos(output, *, ffprobe='ffprobe'):
    """Decode/count every MP4 on the host (the pinned images lack ffprobe)."""
    output = Path(output)
    manifest = json.loads((output / 'videos.json').read_text())
    if manifest['status'] != 'encoded' or manifest['frame_count'] <= 0:
        raise ValueError('Recording did not complete with positive frame count')
    result = {}
    for key, filename in manifest['files'].items():
        probe = json.loads(subprocess.check_output([ffprobe, '-v', 'error', '-select_streams', 'v:0',
            '-count_frames', '-show_entries', 'stream=codec_name,width,height,nb_read_frames,avg_frame_rate,duration',
            '-of', 'json', str(output / filename)], text=True))['streams']
        if len(probe) != 1:
            raise ValueError(f'Expected one video stream: {key}')
        stream = probe[0]
        if (stream['width'] != manifest['width'] or stream['height'] != manifest['height']
                or int(stream['nb_read_frames']) != manifest['frame_count']
                or Fraction(stream['avg_frame_rate']) != Fraction(str(manifest['fps']))
                or stream['codec_name'] != 'h264'
                or not math.isclose(float(stream['duration']), manifest['frame_count'] / manifest['fps'], abs_tol=.001)):
            raise ValueError(f'Video validation mismatch: {key}: {stream}')
        result[key] = stream
    (output / 'video-probe.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


class EpisodeRecorder:
    """Frame0 is the caller's reset observation; warmup must never call append.

    Memory is bounded by OS pipes and encoder buffers, independent of episode
    length. Dimensions default to the requested 1080p; smaller sizes aid tests.
    ``step_id`` is episode-relative native physics tick, timestamp is relative
    episode seconds. Optional native counters preserve render-generation identity.
    """
    def __init__(self, output, fps, camera_keys, *, width=1920, height=1080, ffmpeg=None, ffprobe=None):
        validate_resolution(width, height)
        keys = tuple(camera_keys)
        if (not keys or len(set(keys)) != len(keys) or any(not re.fullmatch(r'[A-Za-z0-9_-]+', k) for k in keys)
                or not math.isfinite(fps) or fps <= 0):
            raise ValueError('Unique safe camera keys and positive finite fps required')
        if ffmpeg is None:
            import imageio_ffmpeg
            ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.fps, self.width, self.height = fps, width, height
        self.camera_keys, self.ffmpeg, self.ffprobe = keys, ffmpeg, ffprobe
        self.processes, self.logs = {}, {}
        self.frame_count, self.last_step, self.tick_stride = 0, None, None
        self.closed = False
        self.metadata = (self.output / 'frames.jsonl').open('x')

    def __enter__(self):
        return self

    def append(self, observations, *, step_id, timestamp_s, native_frames=None):
        import numpy as np
        if self.closed:
            raise ValueError('Recorder is closed')
        if set(observations) != set(self.camera_keys):
            raise ValueError('Observation camera keys differ from source')
        if (type(step_id) is not int or step_id < 0 or not math.isfinite(timestamp_s)
                or not math.isclose(timestamp_s, self.frame_count / self.fps, abs_tol=1e-9)):
            raise ValueError('Nonsequential frame timestamp or invalid physics tick')
        if (self.last_step is None and step_id != 0) or (self.last_step is not None and
                (step_id <= self.last_step or (self.tick_stride is not None and step_id-self.last_step != self.tick_stride))):
            raise ValueError('Stale or skipped physics step')
        if native_frames is not None and (set(native_frames) != set(self.camera_keys) or
                any(type(x) is not int or x <= 0 for x in native_frames.values())):
            raise ValueError('Invalid native camera counters')
        for key, frame in observations.items():
            if not isinstance(frame, np.ndarray) or frame.shape != (self.height, self.width, 3) or frame.dtype != np.uint8:
                raise ValueError(f'Invalid RGB shape/dtype for {key}')
        hashes = {}
        for key in self.camera_keys:
            if key not in self.processes:
                log = (self.output / f'{key}-encoder.log').open('xb')
                self.logs[key] = log
                self.processes[key] = subprocess.Popen([self.ffmpeg, '-hide_banner', '-loglevel', 'error', '-n',
                    '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{self.width}x{self.height}', '-r', str(self.fps),
                    '-i', '-', '-an', '-c:v', 'libx264', '-threads', '2', '-crf', '18', '-pix_fmt', 'yuv420p',
                    '-movflags', '+faststart',
                    str(self.output / f'{key}.mp4')], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=log)
            data = np.ascontiguousarray(observations[key]).tobytes()
            self.processes[key].stdin.write(data)
            hashes[key] = hashlib.sha256(data).hexdigest()
        self.metadata.write(json.dumps(dict(frame=self.frame_count, step_id=step_id, timestamp_s=timestamp_s,
                                           native_frames=native_frames, rgb_sha256=hashes)) + '\n')
        self.metadata.flush()
        if self.last_step is not None:
            self.tick_stride = step_id - self.last_step
        self.last_step = step_id
        self.frame_count += 1

    def close(self, *, aborted=False):
        if self.closed:
            return
        self.closed = True
        errors = []
        for key, process in self.processes.items():
            try:
                process.stdin.close()
            except BrokenPipeError:
                errors.append(key)
        for key, process in self.processes.items():
            try:
                if process.wait(timeout=60) != 0:
                    errors.append(key)
            except subprocess.TimeoutExpired:
                process.kill(); process.wait()
                errors.append(key)
        for log in self.logs.values():
            log.close()
        self.metadata.close()
        manifest = dict(status='aborted' if aborted else 'encoder_failed' if errors else 'encoded',
            width=self.width, height=self.height, fps=self.fps, frame_count=self.frame_count,
            files={k:f'{k}.mp4' for k in self.camera_keys}, validation='host ffprobe required',
            encoder_errors=errors)
        (self.output / 'videos.json').write_text(json.dumps(manifest, indent=2) + '\n')
        if errors and not aborted:
            raise RuntimeError(f'Encoder failed: {errors}; inspect encoder logs')
        if self.ffprobe and not aborted:
            validate_videos(self.output, ffprobe=self.ffprobe)

    def __exit__(self, exc_type, exc_value, traceback):
        self.close(aborted=exc_type is not None)
