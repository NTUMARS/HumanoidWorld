"""Owned nonblocking file exchange with the registered cuRobo environment."""
from copy import deepcopy
import os
from pathlib import Path
import signal
import subprocess
import time
import uuid

from .arm_request import build_request, validate_response
from .transport import write_atomic
from humanoid_newton.runtime.project_catalog import REPO_ROOT, _read


class CuroboArmClient:
    def __init__(self, config, directory, *, repo_root=REPO_ROOT, environment_overrides=None):
        self.config, self.root = deepcopy(config), Path(repo_root).resolve()
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        self.session_id = uuid.uuid4().hex
        self.request_id = 0
        self.pending = None
        self.process = self.log = None
        self.started = time.monotonic()
        try:
            write_atomic(self.directory/'config.json', self.config)
            self.log = (self.directory/'worker.log').open('x')
            environment = dict(os.environ, CUDA_HOME=self.config['cuda_home'],
                               PYTHONPATH=str(self.root/'src'))
            for key, value in (environment_overrides or {}).items():
                if value is None:
                    environment.pop(key, None)
                else:
                    environment[key] = str(value)
            self.process = subprocess.Popen([str(self.root/self.config['python']), '-m',
                'humanoid_newton.planning.curobo_arm_worker', '--exchange', str(self.directory),
                '--config', str(self.directory/'config.json')], cwd=self.root, env=environment,
                stdout=self.log, stderr=subprocess.STDOUT, start_new_session=True)
            write_atomic(self.directory/'launch.json', dict(pid=self.process.pid,
                session_id=self.session_id, backend='curobo', source_commit=self.config['source_commit']))
        except BaseException:
            self.close()
            raise

    def ready(self):
        if self.process.poll() is not None:
            raise RuntimeError(f'cuRobo worker exited with code {self.process.returncode}; see {self.directory / "worker.log"}')
        path = self.directory/'ready.json'
        if path.exists():
            record = _read(path)
            if record.get('backend') != 'curobo' or record.get('source_commit') != self.config['source_commit']:
                raise ValueError('cuRobo worker readiness differs from the registered backend')
            return True
        timeout = self.config['startup_timeout_s']
        if timeout is not None and time.monotonic()-self.started > timeout:
            raise TimeoutError('cuRobo worker startup deadline exceeded')
        return False

    def submit(self, snapshot, action):
        if self.pending is not None:
            raise RuntimeError('A cuRobo arm request is already pending')
        if not self.ready():
            raise RuntimeError('cuRobo arm worker is not ready')
        number = self.request_id+1
        request = build_request(snapshot, action, self.config, request_id=number,
                                session_id=self.session_id, repo_root=self.root)
        write_atomic(self.directory/f'request-{number:06d}.json', request)
        self.request_id = number
        self.pending = (request, time.monotonic())
        return request

    def poll(self):
        self.ready()
        if self.pending is None:
            return None
        request, started = self.pending
        path = self.directory/f'response-{request["request_id"]:06d}.json'
        if not path.exists():
            timeout = self.config['planning_timeout_s']
            if timeout is not None and time.monotonic()-started > timeout:
                raise TimeoutError('cuRobo arm planning deadline exceeded')
            return None
        response = validate_response(request, _read(path), self.config)
        self.pending = None
        return request, response

    def close(self):
        process, self.process = self.process, None
        try:
            if process is not None and process.poll() is None:
                try:
                    write_atomic(self.directory/'stop.json', dict(stop=True))
                except OSError:
                    # A damaged exchange must not leak the owned CUDA process.
                    pass
                try:
                    process.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    self._signal(process, signal.SIGTERM)
                    try:
                        process.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        self._signal(process, signal.SIGKILL)
                        process.wait(timeout=2)
        finally:
            if self.log is not None:
                self.log.close()
                self.log = None

    @staticmethod
    def _signal(process, signum):
        try:
            os.killpg(process.pid, signum)
        except ProcessLookupError:
            pass  # It may exit between poll/wait and process-group signalling.
