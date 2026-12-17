"""XRoboToolkit 1.1.1 TCP video adapter for existing project camera snapshots.

Implements the public Unity CameraRequestSerializer / NetworkDataProtocol wire
layout. The head camera is duplicated to both eyes (monoscopic, not stereo).
Networking and H.264 encoding run in a separate process from physics/rendering.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import json
import os
from pathlib import Path
import select
import signal
import socket
import struct
import subprocess
import sys
import time


VIDEO_CONNECT_TIMEOUT_S = 2.0
VIDEO_SEND_TIMEOUT_S = 2.0


@dataclass(frozen=True)
class CameraRequest:
    width: int
    height: int
    fps: int
    bitrate: int
    port: int


def parse_control(body: bytes) -> tuple[str, bytes]:
    """Decode the little-endian command/data body, rejecting extra/truncated data."""
    if len(body) < 8:
        raise ValueError('Truncated PICO command')
    size = struct.unpack_from('<I', body)[0]
    if size > 64 or len(body) < size + 8:
        raise ValueError('Invalid PICO command length')
    command = body[4:4+size].decode('utf-8').rstrip('\0')
    length = struct.unpack_from('<I', body, 4+size)[0]
    if size + 8 + length != len(body):
        raise ValueError('Invalid PICO data length')
    return command, body[size+8:]


def camera_request(data: bytes) -> CameraRequest:
    if len(data) < 33 or data[:3] != b'\xca\xfe\x01':
        raise ValueError('Unsupported PICO camera protocol')
    width, height, fps, bitrate, hevc, mode, port = struct.unpack_from('<7i', data, 3)
    offset = 31
    for _ in range(2):
        if offset >= len(data):
            raise ValueError('Truncated PICO camera string')
        size = data[offset]
        offset += size + 1
        if offset > len(data):
            raise ValueError('Truncated PICO camera string')
    if offset != len(data):
        raise ValueError('Unexpected PICO camera payload')
    if (not 4 <= width <= 3840 or width % 4 or not 2 <= height <= 1080 or height % 2 or
            not 1 <= fps <= 60 or not 100_000 <= bitrate <= 50_000_000 or
            not 1024 <= port <= 65535 or hevc != 0):
        raise ValueError('Use H.264, width divisible by 4 (<=3840), even height (<=1080), 1-60 FPS')
    return CameraRequest(width, height, fps, bitrate, port)


def framed_command(command: str) -> bytes:
    value = command.encode()
    body = struct.pack('<I', len(value)) + value + struct.pack('<I', 0)
    return struct.pack('>I', len(body)) + body


class HeadEncoder:
    def __init__(self, request: CameraRequest):
        import av
        self.request = request
        self.codec = av.CodecContext.create('libx264', 'w')
        self.codec.width, self.codec.height = request.width, request.height
        self.codec.pix_fmt = 'yuv420p'
        self.codec.time_base = Fraction(1, request.fps)
        self.codec.framerate = Fraction(request.fps)
        self.codec.bit_rate = request.bitrate
        self.codec.options = dict(preset='ultrafast', tune='zerolatency',
                                 **{'x264-params': 'keyint=15:min-keyint=15'})
        self.codec.open()
        self.frame_index = 0

    def encode(self, rgb) -> list[bytes]:
        import av
        import cv2
        import numpy as np
        eye = cv2.resize(rgb, (self.request.width // 2, self.request.height))
        frame = av.VideoFrame.from_ndarray(np.concatenate((eye, eye), axis=1), format='rgb24')
        frame.pts = self.frame_index
        frame.time_base = self.codec.time_base
        self.frame_index += 1
        packets = [bytes(packet) for packet in self.codec.encode(frame)]
        return [struct.pack('>I', len(packet)) + packet for packet in packets]


def serve(port: int, camera_port: int, ready: Path) -> None:
    from gear_sonic.camera.sensor_server import SensorClient, ImageMessageSchema
    diagnostic_counter = os.environ.get('NEWTON_PICO_VIDEO_DIAGNOSTIC_COUNTER') == '1'
    source = SensorClient()
    source.start_client('127.0.0.1', camera_port)
    control = video = encoder = None
    frames_sent = 0
    bytes_sent = 0
    stage = 'waiting'
    buffer = bytearray()
    running = True
    def stop(*_):
        nonlocal running
        running = False
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    def disconnect():
        nonlocal control, video, encoder, frames_sent, bytes_sent
        for connection in (control, video):
            if connection:
                connection.close()
        control = video = encoder = None
        frames_sent = 0
        bytes_sent = 0
        buffer.clear()
    try:
        with socket.socket() as listener:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind(('0.0.0.0', port))
            listener.listen(1)
            ready.write_text(json.dumps(dict(port=port, camera='head_camera', stereo=False)))
            print(f'PICO H.264 video listening on TCP {port}; duplicated head view', flush=True)
            if diagnostic_counter:
                print('PICO video diagnostic counter enabled', flush=True)
            while running:
                readable, _, _ = select.select([listener] + ([control] if control else []), [], [], .005)
                try:
                    if listener in readable:
                        stage = 'control_accept'
                        conn, peer = listener.accept()
                        if control:
                            conn.close()
                        else:
                            control = conn
                            control.settimeout(.3)
                    if control in readable:
                        stage = 'control_receive'
                        chunk = control.recv(8192)
                        if not chunk:
                            disconnect()
                            continue
                        buffer.extend(chunk)
                        while len(buffer) >= 4:
                            length = struct.unpack_from('>I', buffer)[0]
                            if length > 4096:
                                raise ValueError('PICO control frame exceeds 4096 bytes')
                            if len(buffer) < length + 4:
                                break
                            command, data = parse_control(bytes(buffer[4:4+length]))
                            del buffer[:4+length]
                            if command == 'OPEN_CAMERA':
                                stage = 'camera_request'
                                request = camera_request(data)
                                if video:
                                    video.close()
                                # Return images only to the requesting headset, not a supplied third-party IP.
                                stage = 'video_connect'
                                video = socket.create_connection(
                                    (control.getpeername()[0], request.port),
                                    timeout=VIDEO_CONNECT_TIMEOUT_S)
                                # create_connection leaves its timeout on the socket. A short
                                # connect timeout also cuts off a slower H.264 keyframe send.
                                video.settimeout(VIDEO_SEND_TIMEOUT_S)
                                video.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                                encoder = HeadEncoder(request)
                                frames_sent = 0
                                bytes_sent = 0
                                print(f'PICO video connected: {request.width}x{request.height} '
                                      f'fps={request.fps} bitrate={request.bitrate} '
                                      f'peer={control.getpeername()[0]}', flush=True)
                            elif command == 'CLOSE_CAMERA':
                                print(f'PICO video closed after {frames_sent} frames', flush=True)
                                if video:
                                    video.close()
                                video = encoder = None
                            else:
                                raise ValueError(f'Unsupported PICO command: {command}')
                            control.sendall(framed_command(command))
                    packet = source.receive_message_nonblocking()
                    if packet and encoder:
                        stage = 'video_encode_send'
                        message = ImageMessageSchema.deserialize(packet)
                        images = message.images
                        if 'head_camera' not in images:
                            raise ValueError('PICO video requires the head camera')
                        head = images['head_camera']
                        if diagnostic_counter:
                            import cv2
                            head = head.copy()
                            cv2.rectangle(head, (0, 0), (300, 58), (0, 0, 0), -1)
                            cv2.putText(head, f'PICO FRAME {frames_sent + 1:06d}',
                                        (10, 38), cv2.FONT_HERSHEY_SIMPLEX, .8,
                                        (255, 255, 255), 2, cv2.LINE_AA)
                        started_send = time.monotonic()
                        for data in encoder.encode(head):
                            video.sendall(data)
                            bytes_sent += len(data)
                        frames_sent += 1
                        if frames_sent == 1 or frames_sent % 10 == 0:
                            stamp = message.timestamps.get('head_camera')
                            age_s = round(time.time() - stamp, 3) if isinstance(stamp, (int, float)) else None
                            print(f'PICO video sent {frames_sent} frames bytes={bytes_sent} '
                                  f'source_age_s={age_s} '
                                  f'encode_send_s={time.monotonic() - started_send:.3f}', flush=True)
                    stage = 'waiting'
                except (OSError, ValueError) as exc:
                    print(f'PICO video client disconnected during {stage} '
                          f'after {frames_sent} frames and {bytes_sent} bytes: {exc}', flush=True)
                    disconnect()
    finally:
        disconnect()
        source.stop_client()


class PicoVideoProcess:
    def __init__(self, output: Path, camera_port: int):
        self.output, self.camera_port = output, camera_port
        self.process = self.log = None

    def start(self) -> None:
        self.output.mkdir(parents=True, exist_ok=False)
        self.log = (self.output / 'video.log').open('w')
        try:
            self.process = subprocess.Popen([sys.executable, '-u', '-m', __name__,
                '--ready', str(self.output / 'ready.json'), '--camera-port', str(self.camera_port)],
                env=video_environment(), stdout=self.log, stderr=subprocess.STDOUT)
            deadline = time.monotonic() + 10
            while not (self.output / 'ready.json').exists():
                self.check()
                if time.monotonic() > deadline:
                    raise TimeoutError('PICO video server startup timed out')
                time.sleep(.05)
        except BaseException:
            self.close()
            raise

    def check(self) -> None:
        if self.process.poll() is not None:
            raise RuntimeError(f'PICO video server stopped; see {self.output / "video.log"}')

    def close(self) -> None:
        if self.process and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        if self.log:
            self.log.close()


def video_environment() -> dict[str, str]:
    from humanoid_newton.runtime.project_catalog import REPO_ROOT
    env = dict(os.environ)
    env['PYTHONPATH'] = os.pathsep.join(map(str, (
        REPO_ROOT / 'src', REPO_ROOT / 'whole_body_controller')))
    return env


def check_video_runtime() -> None:
    try:
        result = subprocess.run([sys.executable, '-m', __name__, '--check'],
            env=video_environment(), capture_output=True, text=True, timeout=10)
    except subprocess.TimeoutExpired as exc:
        raise ValueError('PICO H.264 encoder check timed out after 10 s') from exc
    if result.returncode:
        raise ValueError(f'PICO video runtime unavailable; see docs/user_guide.md\n{result.stderr}')


if __name__ == '__main__':
    import argparse
    import av
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ready', type=Path)
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--camera-port', type=int, default=5555)
    parser.add_argument('--port', type=int, default=13579)
    args = parser.parse_args()
    if args.check:
        HeadEncoder(CameraRequest(128, 64, 10, 1_000_000, 12345))
        print(f'PyAV {av.__version__}: H.264 encoder ready')
    else:
        if args.ready is None:
            parser.error('--ready is required')
        serve(args.port, args.camera_port, args.ready)
