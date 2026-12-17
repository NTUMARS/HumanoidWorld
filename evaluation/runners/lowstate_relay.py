"""Single-writer loopback LowState relay, independent of the simulator's GIL.

The parent sends the canonical SDK's serialized message unchanged. Only the child
publishes DDS; it repeats the latest exact message at the existing 50 ms heartbeat
interval. It never changes the simulation tick/session, state, commands or watchdog.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import select
import socket
import subprocess
import sys
import time


class LowStateRelay:
    def __init__(self, domain, output):
        if not 100 <= int(domain) < 200:
            raise ValueError('Relay requires a dedicated simulation DDS domain')
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        parent, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
        self.socket = parent
        self.socket.settimeout(30.)
        self.log = (self.output/'lowstate_relay.log').open('a')
        command = [sys.executable, '-u', str(Path(__file__).resolve()), '--child-fd',
                   str(child.fileno()), '--domain', str(domain), '--parent-pid', str(os.getpid()),
                   '--metrics', str(self.output/'lowstate_relay_metrics.json')]
        self.child = subprocess.Popen(command, pass_fds=(child.fileno(),),
                                      stdin=subprocess.DEVNULL, stdout=self.log,
                                      stderr=subprocess.STDOUT, start_new_session=True)
        child.close()
        try:
            if self.socket.recv(1024) != b'READY':
                raise RuntimeError('LowState relay did not initialize')
        except BaseException:
            self.close()
            raise
        self.socket.settimeout(2.)
        (self.output/'lowstate_relay_launch.json').write_text(json.dumps(dict(
            pid=self.child.pid, parent_pid=os.getpid(), dds_domain=domain,
            interface='lo', topic='rt/lowstate', sole_dds_writer=True,
            repeat_interval_s=.05, no_state_or_tick_changes=True,
            source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            argv=command), indent=2))

    def write(self, sample, timeout=None):
        if self.child.poll() is not None:
            raise RuntimeError(f'LowState relay exited with {self.child.returncode}')
        payload = sample.serialize()
        self.socket.send(b'S'+payload)
        return True

    def close(self):
        child = getattr(self, 'child', None)
        if child is not None and child.poll() is None:
            try:
                self.socket.send(b'QUIT')
                child.wait(timeout=2.)
            except (OSError, subprocess.TimeoutExpired):
                child.terminate()
                try:
                    child.wait(timeout=2.)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
        if getattr(self, 'socket', None) is not None:
            self.socket.close()
            self.socket = None
        if getattr(self, 'log', None) is not None:
            self.log.close()
            self.log = None


def relay_child(fd, domain, parent_pid, metrics):
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_
    ChannelFactoryInitialize(domain, 'lo')
    publisher = ChannelPublisher('rt/lowstate', LowState_)
    publisher.Init()
    channel = socket.socket(fileno=fd)
    channel.send(b'READY')
    latest = None
    last_send = 0.
    sent = received = 0
    max_gap = 0.
    try:
        while os.getppid() == parent_pid:
            ready, _, _ = select.select([channel], [], [], max(0., .05-(time.monotonic()-last_send)) if latest else .05)
            new = False
            if ready:
                packet = channel.recv(65536)
                if packet == b'QUIT':
                    break
                if not packet.startswith(b'S'):
                    raise ValueError('Unknown relay packet')
                latest = packet[1:]
                received += 1
                new = True
            now = time.monotonic()
            if latest is not None and (new or now-last_send >= .05):
                message = LowState_.deserialize(latest)
                if message.serialize() != latest:
                    raise ValueError('LowState wire payload changed in serialization round trip')
                publisher.Write(message)
                if last_send:
                    max_gap = max(max_gap, time.monotonic()-last_send)
                last_send = time.monotonic()
                sent += 1
    finally:
        # A remote filesystem can block longer than SONIC's watchdog. Keep the
        # live relay free of filesystem I/O and publish one final metrics file.
        try:
            publisher.Close()
        finally:
            channel.close()
            path = Path(metrics)
            temporary = path.with_suffix('.json.incoming')
            temporary.write_text(json.dumps(dict(pid=os.getpid(), received=received, published=sent,
                max_publication_gap_s=max_gap, latest_sha256=hashlib.sha256(latest).hexdigest() if latest else None,
                monotonic=time.monotonic(), only_exact_payload_republication=True), indent=2))
            temporary.replace(path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--child-fd', type=int, required=True)
    parser.add_argument('--domain', type=int, required=True)
    parser.add_argument('--parent-pid', type=int, required=True)
    parser.add_argument('--metrics', required=True)
    args = parser.parse_args()
    if not 100 <= args.domain < 200:
        raise SystemExit('Simulation-only domain required')
    relay_child(args.child_fd, args.domain, args.parent_pid, args.metrics)
