"""Owned loopback-only SONIC process for simulation agent sessions."""
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import tempfile
import time

from humanoid_newton.runtime.project_catalog import REPO_ROOT, asset_file

_GAIN_SPEC = re.compile(r'^\d+(-\d+)?(,\d+(-\d+)?)*=\d+(\.\d+)?$')


def motor_gain_scale_arguments(spec):
    """Controller flags for ``task['sonic_motor_gain_scales']`` ({'kp': spec, 'kd': spec}, each optional; None: none).

    The flags change the LowCmd's kp/kd for the named hardware motors, as the same flags do on the robot. The task
    loader defaults the spec to the policy asset's registered ``motor_gain_scales`` (SONIC v1.1: NVIDIA's ankle-pitch
    1.5 tuning, which the robot runs)."""
    if spec is None:
        return []
    if not isinstance(spec, dict) or not spec or set(spec) - {'kp', 'kd'}:
        raise ValueError('sonic_motor_gain_scales must be {kp: spec, kd: spec} (e.g. "4,10=1.5")')
    arguments = []
    for key in ('kp', 'kd'):
        if key in spec:
            if not isinstance(spec[key], str) or not _GAIN_SPEC.match(spec[key]):
                raise ValueError(f'Invalid sonic_motor_gain_scales {key} spec: {spec[key]!r}')
            arguments += [f'--motor-{key}-scale', spec[key]]
    return arguments


def running_controllers():
    """(pid, DDS domain) of every g1_deploy_onnx_ref process of this user on the host (domain from its
    SONIC_DDS_DOMAIN environment, 0 when unset)."""
    found = []
    for entry in Path('/proc').iterdir():
        if not entry.name.isdigit():
            continue
        try:
            if (entry/'exe').resolve(strict=True).name != 'g1_deploy_onnx_ref':
                continue
            variables = (entry/'environ').read_bytes().split(b'\0')
        except (FileNotFoundError, PermissionError, ProcessLookupError, OSError):
            continue
        domain = next((int(v[17:] or 0) for v in variables if v.startswith(b'SONIC_DDS_DOMAIN=')), 0)
        found.append((int(entry.name), domain))
    return found


def dds_domain_shim(repo_root=REPO_ROOT):
    """The LD_PRELOAD library that maps the executable's DDS domain 0 to SONIC_DDS_DOMAIN, built once from
    infra/newton/sonic_dds_domain_shim.c into cache/ (gcc)."""
    source = Path(repo_root)/'infra/newton/sonic_dds_domain_shim.c'
    library = Path(repo_root)/'cache/sonic_dds_domain/libsonic_dds_domain.so'
    if not library.exists() or library.stat().st_mtime < source.stat().st_mtime:
        library.parent.mkdir(parents=True, exist_ok=True)
        # Concurrent workers may both compile the shim. Publish only a complete shared object.
        with tempfile.TemporaryDirectory(dir=library.parent) as directory:
            staged = Path(directory)/library.name
            subprocess.run(['gcc', '-shared', '-fPIC', '-O2', '-o', str(staged), str(source), '-ldl'], check=True)
            staged.replace(library)
    return library


ENGINE_BUILD_S = 1200.  # extra startup time while TensorRT engines are compiled (first start on a machine)


def _engine_startup_lock(deploy, models):
    """Share warm starts and serialize the first writer across tasks and GPUs in this checkout.

    The native controller writes directly to its final engine filenames. Check for engines only
    under the lock and keep it through planner readiness, even after the filenames appear.
    Blocking flock avoids polling the mounted filesystem while the first worker compiles.
    """
    import fcntl

    def missing():
        result = []
        for key, prefix in (('encoder', 'encoder'), ('decoder', 'policy'), ('planner', 'planner')):
            source = Path(models[key])
            engine = source.with_name(f'{prefix}_{source.stem}.trt')
            try:
                if engine.stat().st_size > 64:  # 64-byte fingerprint followed by the serialized engine
                    continue
            except FileNotFoundError:
                pass
            result.append(source.name)
        return result

    guard = (deploy/'.engine-startup.lock').open('a+')
    try:
        fcntl.flock(guard, fcntl.LOCK_SH)
        unbuilt = missing()
        if unbuilt:
            # Do not upgrade in place. Multiple cold callers can arrive together.
            fcntl.flock(guard, fcntl.LOCK_UN)
            fcntl.flock(guard, fcntl.LOCK_EX)
            unbuilt = missing()
            if not unbuilt:
                fcntl.flock(guard, fcntl.LOCK_SH)
        return guard, unbuilt
    except BaseException:
        guard.close()
        raise


class SonicAgentProcess:
    """Launch the delivered executable; a session separately owns command transport.

    Call poll until initialized, then send the existing ZMQ start command. Ready
    status comes from the delivered log messages, not a fabricated action ACK.
    This does not create simulation or initialize DDS in the Python process.
    """
    def __init__(self, task, directory, *, environment, port=5556, out_port=5557, dds_domain=0, timeout_s=120.,
                 repo_root=REPO_ROOT, reference_dir=None):
        if any(type(p) is not int or not 1024 <= p <= 65535 for p in (port, out_port)) or port == out_port:
            raise ValueError('Two distinct nonprivileged explicit ZMQ ports are required')
        if type(dds_domain) is not int or not 0 <= dds_domain <= 230:
            raise ValueError('The DDS domain must be an integer in [0, 230]')
        if not math.isfinite(timeout_s) or timeout_s <= 0 or timeout_s > 600:
            raise ValueError('Startup timeout must be in (0, 600] seconds')
        if task.get('control_clock') != 'simulation':
            raise ValueError('Agent process requires simulation-clock control')
        # One controller per network namespace and DDS domain: a second one in the same domain would cross-talk.
        network = os.readlink('/proc/self/ns/net')
        for pid, domain in running_controllers():
            if os.readlink(f'/proc/{pid}/ns/net') == network and domain == dds_domain:
                raise RuntimeError(f'Existing SONIC controller in this network namespace and DDS domain {domain}: {pid}')
        self.directory = Path(directory).resolve()
        self.directory.mkdir(parents=True, exist_ok=False)
        deploy = Path(repo_root)/'whole_body_controller/gear_sonic_deploy'
        models = {key: str(asset_file(task['policy_asset'], key, repo_root))
                  for key in ('encoder', 'decoder', 'observations')}
        models['planner'] = str(asset_file(task['planner_asset'], 'planner', repo_root))
        reference = 'reference/example/' if reference_dir is None else str(Path(reference_dir).resolve(strict=True))
        # SONIC_DEPLOY_BINARY (default unset): an alternative build of the same executable, e.g. b7's lockstep2s
        command = [os.environ.get('SONIC_DEPLOY_BINARY') or str(deploy/'target/release/g1_deploy_onnx_ref'), 'lo',
            models['decoder'],
            reference, '--obs-config', models['observations'], '--encoder-file', models['encoder'],
            '--planner-file', models['planner'], '--input-type', 'zmq_manager', '--zmq-host', '127.0.0.1',
            '--zmq-port', str(port), '--zmq-out-port', str(out_port), '--output-type', 'all', '--disable-crc-check',
            '--logs-dir', str(self.directory/'controller_logs')]
        command += motor_gain_scale_arguments(task.get('sonic_motor_gain_scales'))
        environment = dict(environment, SONIC_SIM_LOCKSTEP='1', SONIC_DDS_DOMAIN=str(dds_domain))
        if dds_domain:  # the delivered executable hard-codes domain 0: the shim maps it (infra/newton/sonic_dds_domain_shim.c)
            shim = dds_domain_shim(repo_root)
            environment['LD_PRELOAD'] = f'{shim}:{environment["LD_PRELOAD"]}' if environment.get('LD_PRELOAD') else str(shim)
        self.status = dict(initialized=False, control=False, planner=False)
        self.tail = ''
        self.log = (self.directory/'sonic.log').open('x')
        self.reader = (self.directory/'sonic.log').open()
        self.process = None
        self._startup_guard = None
        try:
            self._startup_guard, unbuilt = _engine_startup_lock(deploy, models)
            self.started = time.monotonic()
            self.timeout_s = timeout_s + (ENGINE_BUILD_S if unbuilt else 0.)
            if unbuilt:
                print(f'SONIC: building the TensorRT engines of {", ".join(unbuilt)} on this machine '
                      f'(first start; startup deadline {self.timeout_s:.0f} s)', flush=True)
            self.process = subprocess.Popen(command, cwd=deploy, env=environment, stdin=subprocess.DEVNULL,
                stdout=self.log, stderr=subprocess.STDOUT, start_new_session=True)
            (self.directory/'launch.json').write_text(json.dumps(dict(command=command,
                network_namespace=network, interface='lo', dds_domain=dds_domain, zmq_out_port=out_port,
                action_acknowledgement=False), indent=2))
        except BaseException:
            self.close()
            raise

    def poll(self):
        if self.process.poll() is not None:
            self._release_startup_lock()
            raise RuntimeError(f'SONIC exited with {self.process.returncode}; see {self.directory}/sonic.log')
        text = self.tail+self.reader.read()
        self.tail = text[-16000:]
        for key, marker in [('initialized', 'Init Done'), ('control', 'transitioning to CONTROL state'),
                            ('planner', 'Planner initialized successfully!')]:
            self.status[key] |= marker in text
        if self.status['control'] and self.status['planner']:
            self._release_startup_lock()
        if not all(self.status.values()) and time.monotonic()-self.started >= self.timeout_s:
            missing = ', '.join(key for key, ready in self.status.items() if not ready)
            raise TimeoutError(f'SONIC agent startup deadline exceeded; missing readiness: {missing}')
        return dict(self.status)

    def _release_startup_lock(self):
        if self._startup_guard is not None:
            import fcntl
            # Some mounted filesystems defer lock release on close. Hand the
            # lock back synchronously as soon as the planner is ready.
            guard, self._startup_guard = self._startup_guard, None
            try:
                fcntl.flock(guard, fcntl.LOCK_UN)
            finally:
                guard.close()

    def close(self):
        if self.process is not None and self.process.poll() is None:
            try:
                os.killpg(self.process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass  # The owned process may exit between poll and signal.
            try:
                self.process.wait(timeout=8)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(self.process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                self.process.wait(timeout=5)
        self._release_startup_lock()
        self.reader.close()
        self.log.close()
