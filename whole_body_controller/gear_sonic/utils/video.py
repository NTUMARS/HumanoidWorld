"""Checked H.264 RGB pipe writer, independent of physics and DDS imports."""
import os
import math
from pathlib import Path
import shutil
import subprocess
import tempfile


def find_ffmpeg():
    explicit = os.environ.get('SONIC_FFMPEG')
    if explicit:
        return explicit
    bundled = sorted((Path(__file__).resolve().parents[2] / 'runtime/ffmpeg/imageio_ffmpeg/binaries').glob('ffmpeg-*'))
    return str(bundled[0]) if bundled else shutil.which('ffmpeg')


class H264Writer:
    def __init__(self, path, fps, width, height):
        if not math.isfinite(fps) or fps <= 0 or any(type(v) is not int or v <= 0 or v % 2 for v in (width, height)):
            raise ValueError('H.264 requires positive FPS and positive even integer dimensions')
        executable = find_ffmpeg()
        if not executable:
            raise RuntimeError('FFmpeg is required for H.264 recording; set SONIC_FFMPEG to its executable')
        self.shape = (height, width, 3)
        self.log = tempfile.TemporaryFile()
        self.closed = False
        command = [
            executable, '-hide_banner', '-loglevel', 'error', '-n',
            '-f', 'rawvideo', '-pixel_format', 'rgb24', '-video_size', f'{width}x{height}',
            '-framerate', str(fps), '-i', 'pipe:0', '-an', '-c:v', 'libx264',
            '-preset', 'veryfast', '-crf', '23', '-threads', '2',
            '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(path)]
        try:
            self.proc = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=self.log)
        except BaseException:
            self.log.close()
            raise

    def write(self, rgb):
        import numpy as np
        if self.closed:
            raise ValueError('Video writer is closed')
        if rgb.shape != self.shape or rgb.dtype != np.uint8:
            raise ValueError(f'Expected uint8 RGB {self.shape}')
        self.proc.stdin.write(np.ascontiguousarray(rgb).tobytes())

    def release(self):
        if self.closed:
            return
        self.closed = True
        try:
            try:
                self.proc.stdin.close()
            except BrokenPipeError:
                pass
            try:
                code = self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
                raise RuntimeError('H.264 encoder did not finish within 30 seconds')
            if code:
                self.log.seek(0)
                raise RuntimeError(f'H.264 encoding failed: {self.log.read().decode(errors="replace")}')
        finally:
            self.log.close()
