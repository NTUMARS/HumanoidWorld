"""Owned PICO process for catalog scenes; no SIMPLE teleop imports."""
from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time

from humanoid_newton.runtime.project_catalog import REPO_ROOT


def check_ports(ports: tuple[int, ...]) -> None:
    """Reject existing local sessions before creating a second DDS participant."""
    for port in ports:
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                probe.bind(('127.0.0.1', port))
            except OSError as exc:
                raise ValueError(f'Port {port} is already in use; close the existing simulator/PICO session first') from exc


def pico_environment() -> dict[str, str]:
    """Keep SDK/Pinocchio in their own interpreter, away from Newton libraries."""
    delivery = REPO_ROOT / 'whole_body_controller'
    env = dict(os.environ)
    for key in ('LD_LIBRARY_PATH', 'PYTHONHOME', 'PYTHONPATH', 'VIRTUAL_ENV'):
        env.pop(key, None)
    env.update(PYTHONPATH=os.pathsep.join(map(str, (
        REPO_ROOT / 'src', delivery, delivery / 'external_dependencies/unitree_sdk2_python'))),
        PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1',
        CYCLONEDDS_HOME=str(delivery / 'runtime/cyclonedds'))
    return env


def check_runtime(python: Path, *, device: bool = False) -> dict:
    """Bound native SDK initialization, which can block when the service is incompatible."""
    command = [str(python), '-u', '-m', 'humanoid_newton.teleop.pico_worker',
               '--check-device' if device else '--check']
    try:
        result = subprocess.run(command, env=pico_environment(), cwd=REPO_ROOT / 'whole_body_controller',
                                capture_output=True, text=True, timeout=20)
    except subprocess.TimeoutExpired as exc:
        raise ValueError('PICO check timed out after 20 s; inspect XRoboToolkit PC Service/SDK compatibility') from exc
    if result.returncode:
        raise ValueError(f'PICO check failed:\n{result.stdout}\n{result.stderr}')
    # Native SDK logging can share a line with Python output.
    for index, char in enumerate(result.stdout):
        if char == '{':
            try:
                packet, _ = json.JSONDecoder().raw_decode(result.stdout[index:])
                if isinstance(packet, dict) and 'runtime_ready' in packet:
                    return packet
            except ValueError:
                continue
    raise ValueError(f'PICO check returned no result: {result.stdout}')


class PicoSessionEnded(Exception):
    """The upstream manager's operator stop exits with status zero."""


class PicoProcess:
    """Own the streamer only; an existing system PC Service stays externally owned."""

    def __init__(self, python: Path, output: Path, hand: str, *, controller_ready: Path | None = None,
                 own_process_group: bool = True):
        self.python, self.output, self.hand = python, output, hand
        self.controller_ready = controller_ready or self.output.parent / 'operator/controller_ready'
        self.own_process_group = own_process_group
        self.process = self.log = None
        self.events = None

    def start(self) -> None:
        self.output.mkdir(parents=True, exist_ok=False)
        self.log = (self.output / 'manager.log').open('w')
        try:
            self.events = ManagerEvents()
            self.process = subprocess.Popen([
                str(self.python), '-u', '-m', 'humanoid_newton.teleop.pico_worker',
                '--status', str(self.output / 'tracking.json'), '--hand', self.hand,
                '--controller-ready', str(self.controller_ready),
            ], env=pico_environment(), cwd=REPO_ROOT / 'whole_body_controller', stdout=self.log,
                stderr=subprocess.STDOUT, start_new_session=self.own_process_group)
            deadline = time.monotonic() + 60
            while True:
                status = self.check(require_tracking=False)
                if status['input_ready']:
                    return
                if time.monotonic() > deadline:
                    raise TimeoutError('No PICO full-body input within 60 s; see pico/manager.log')
                time.sleep(.1)
        except BaseException:
            self.close()
            raise

    def check(self, *, require_tracking: bool = True) -> dict:
        if self.process is not None and self.process.poll() == 0:
            raise PicoSessionEnded('PICO operator ended the session')
        if self.process is None or self.process.poll() is not None:
            raise RuntimeError(f'PICO manager stopped; see {self.output / "manager.log"}; restart the session')
        try:
            status = json.loads((self.output / 'tracking.json').read_text())
        except FileNotFoundError:
            status = {}
        self.events.update()
        now = time.monotonic()
        reasons = []
        if not status.get('tracking_ready'):
            reasons.append(status.get('tracking_error') or 'Body tracking unavailable or invalid')
        heartbeat_age = now - status.get('monotonic_time', 0)
        if heartbeat_age > 1.:
            reasons.append(f'Worker heartbeat age {heartbeat_age:.3f} s (limit 1 s)')
        manager_age = now - (self.events.last_received or 0)
        if manager_age > 1.:
            reasons.append(f'Manager message age {manager_age:.3f} s (limit 1 s)')
        status.update(input_ready=not reasons, input_error='; '.join(reasons) or None)
        if require_tracking and reasons:
            raise RuntimeError(f'PICO input unavailable: {status["input_error"]}; physics stopped; restart the session')
        return status

    def close(self) -> None:
        if self.process is not None and self.process.poll() is None:
            if self.own_process_group:
                os.killpg(self.process.pid, signal.SIGTERM)
            else:
                self.process.terminate()
            try:
                self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                if self.own_process_group:
                    os.killpg(self.process.pid, signal.SIGKILL)
                else:
                    self.process.kill()
                self.process.wait()
        if self.log is not None:
            self.log.close()
        if self.events is not None:
            self.events.close()


def decode_manager_state(packet: bytes) -> dict:
    """Read SONIC's packed manager_state event (1280-byte JSON header, LE payload)."""
    import numpy as np
    from gear_sonic.utils.teleop.zmq.zmq_planner_sender import HEADER_SIZE
    topic = b'manager_state'
    if not packet.startswith(topic) or len(packet) < len(topic) + HEADER_SIZE:
        raise ValueError('Invalid SONIC manager_state packet')
    header = json.loads(packet[len(topic):len(topic) + HEADER_SIZE].rstrip(b'\0'))
    if header.get('endian') != 'le':
        raise ValueError('Unsupported SONIC byte order')
    offset = len(topic) + HEADER_SIZE
    result = {}
    types = {'i32': '<i4', 'bool': '?'}
    for field in header['fields']:
        if field['shape'] != [1] or field['dtype'] not in types:
            raise ValueError('Unexpected manager_state field layout')
        dtype = np.dtype(types[field['dtype']])
        if offset + dtype.itemsize > len(packet):
            raise ValueError('Truncated manager_state payload')
        result[field['name']] = np.frombuffer(packet, dtype=dtype, count=1, offset=offset)[0].item()
        offset += dtype.itemsize
    if offset != len(packet):
        raise ValueError('Unexpected manager_state trailing bytes')
    return result


class ManagerEvents:
    """Preserve button edges, and detect a stalled manager independently of tracking."""

    def __init__(self, endpoint: str = 'tcp://127.0.0.1:5556'):
        import zmq
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.SUB)
        self.socket.setsockopt(zmq.SUBSCRIBE, b'manager_state')
        self.socket.setsockopt(zmq.RCVHWM, 256)
        self.socket.connect(endpoint)
        self.last_received = None
        self.record_toggles = 0
        self.stream_mode = 0

    def update(self) -> None:
        import zmq
        for _ in range(256):
            try:
                packet = self.socket.recv(zmq.NOBLOCK)
            except zmq.Again:
                return
            state = decode_manager_state(packet)
            self.last_received = time.monotonic()
            self.stream_mode = state['stream_mode']
            self.record_toggles += int(state.get('toggle_data_collection', False))

    def close(self) -> None:
        self.socket.close(linger=0)
        self.context.term()
