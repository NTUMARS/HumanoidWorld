"""Simulation side of a policy server: resolve a registered policy (evaluation/policy/<name>/deploy.yml), start
evaluation/serve_policy.py in the policy's own environment, then request actions over a Unix socket.

The server is the policy's interpreter with `-I -B` and a sanitized environment (no PYTHONPATH, CONDA, LD_* or
foreign virtualenv; offline Hugging Face). It loads the model before the caller starts SONIC and listens on
`policy.sock` in the run directory; its output goes to `policy_server.log`, its load report to `policy_server.json`.
"""
import json
import os
from pathlib import Path
import secrets
import subprocess
import tempfile
import time

import numpy as np

import policy_wire as wire

REPO = Path(__file__).resolve().parents[1]
POLICY_DIR = REPO/'evaluation/policy'
SERVER = REPO/'evaluation/serve_policy.py'
ACTION_SPACES = {'sonic_dfx6': 76, 'sonic_hand7': 78, 'joint47': 47, 'a26_g1_hybrid78_v1': 78}
LAYOUTS = {'sonic_dfx6': 'feedback76', 'sonic_hand7': 'dfx78', 'joint47': 'joint47', 'a26_g1_hybrid78_v1': 'a26_hybrid78'}
OOM_RETRIES, OOM_WAIT_S = 30, 10.  # a query that finds the shared GPU full waits up to 5 min


def repo_path(path):
    """A deploy.yml path: relative ones are relative to the repository root."""
    return Path(path) if Path(path).is_absolute() else REPO/path


def policy_python(cfg):
    """The policy's interpreter: HB_ENV_<NAME> if set, else .venvs/<name>/bin/python for `env: <name>`
    (evaluation/policy/envs.yaml, installed by `bash install.sh --policy-env <name>`); a `python:` entry is kept."""
    if cfg.get('env'):
        override = os.environ.get(f"HB_ENV_{cfg['env'].upper()}")
        return Path(override) if override else REPO/'.venvs'/cfg['env']/'bin/python'
    return repo_path(cfg['python'])


def resolve_policy(name):
    """deploy.yml of `<policy>/<checkpoint>`, of `<policy>` (its default checkpoint) or of an alias, with the selected
    checkpoint's entries merged (path -> checkpoint_path) and folder, checkpoint_name and the canonical name added."""
    import yaml
    policy, _, checkpoint = name.partition('/')
    folder = POLICY_DIR/policy
    if not (folder/'deploy.yml').exists():
        hits = [(path.parent, aliases[name]) for path in sorted(POLICY_DIR.glob('*/deploy.yml'))
                for aliases in [yaml.safe_load(path.read_text()).get('aliases') or {}] if name in aliases]
        if len(hits) != 1:
            raise KeyError(f'Unknown policy {name!r}: no {folder.relative_to(REPO)}/deploy.yml and no unique alias')
        folder, checkpoint = hits[0]
    cfg = yaml.safe_load((folder/'deploy.yml').read_text())
    checkpoint = checkpoint or str(cfg.get('default_checkpoint') or '')
    if not checkpoint:
        raise KeyError(f'{folder.name}: no default checkpoint; give --policy {folder.name}/<checkpoint>')
    registered = cfg.get('checkpoints') or {}
    if checkpoint in registered:
        entry = registered[checkpoint]
    elif (REPO/'checkpoints'/folder.name/checkpoint).is_dir():  # evaluation/train.py --name, or your own folder there
        entry = f'checkpoints/{folder.name}/{checkpoint}'
    else:
        raise KeyError(f'{folder.name}/{checkpoint}: not in {folder.relative_to(REPO)}/deploy.yml and no '
                       f'checkpoints/{folder.name}/{checkpoint}/')
    entry = dict(entry) if isinstance(entry, dict) else dict(path=entry)
    local = REPO/'cache/collection_install/policies.json'  # A2/A26: machine paths from evaluation.collection_install
    if local.is_file():
        entry.update(json.loads(local.read_text()).get(f'{folder.name}/{checkpoint}', {}))
    cfg.update({k: v for k, v in entry.items() if k != 'path'}, checkpoint_path=str(repo_path(entry['path'])),
               checkpoint_name=checkpoint, folder=str(folder), name=f'{folder.name}/{checkpoint}')
    if 'python_env' in entry:  # an interpreter chosen through an environment variable (A12: HB_BASELINES_PYTHON)
        cfg['python'] = os.environ.get(cfg.pop('python_env'), cfg['python'])
    cfg['checkpoint_path'] = os.path.expandvars(cfg['checkpoint_path'])
    cfg['python'] = str(policy_python(dict(cfg, python=os.path.expandvars(cfg['python'])) if cfg.get('python') else cfg))
    if cfg['action_space'] not in ACTION_SPACES:
        raise ValueError(f"{cfg['name']}: action_space {cfg['action_space']!r} is not one of {sorted(ACTION_SPACES)}")
    return cfg


def server_command(cfg, *, directory, key, task, device, socket_path=None):
    """Server command line and environment for a resolved deploy.yml."""
    config = Path(directory)/'policy_config.json'
    config.write_text(json.dumps(cfg, indent=1))
    command = [cfg['python'], '-I', '-B', str(SERVER), '--config-json', str(config), '--policy', cfg['name'],
               '--socket', str(socket_path or Path(directory)/'policy.sock'), '--authkey-file', str(key), '--task', task,
               '--device', device, '--report', str(Path(directory)/'policy_server.json')]
    env = {k: os.environ[k] for k in ('HOME', 'USER', 'LANG', 'CUDA_VISIBLE_DEVICES') if k in os.environ}
    env.update(PATH='/usr/local/bin:/usr/bin:/bin', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
               NO_ALBUMENTATIONS_UPDATE='1', PYTHONDONTWRITEBYTECODE='1')
    return command, env


def missing_files(cfg):
    """The interpreter and checkpoint paths of a resolved deploy.yml that do not exist."""
    return [p for p in (cfg['python'], cfg['checkpoint_path']) if not Path(p).exists()]


def client_socket_path(directory, *, owner=None):
    """Keep normal paths; long run directories use an owner-only short cache path."""
    path=Path(directory)/'policy.sock'
    if len(os.fsencode(str(path)))<104:return path
    import hashlib
    root=Path(os.environ.get('XDG_CACHE_HOME',str(REPO/'cache')))/'hb_ipc'
    path=root/(hashlib.sha256(str(Path(directory).resolve()).encode()).hexdigest()[:16]+'-'+secrets.token_hex(3)+'.sock')
    if len(os.fsencode(str(path))) >= 104:
        if owner is None:
            raise ValueError('Set XDG_CACHE_HOME to a shorter path for policy IPC')
        # Only the local socket needs a short name. Logs and all caches stay in the checkout.
        parent = os.environ.get('HB_IPC_DIR') or '/tmp'
        owner._ipc_dir = tempfile.TemporaryDirectory(prefix='hb-', dir=parent)
        path = Path(owner._ipc_dir.name).absolute() / 'p.sock'
        if len(os.fsencode(path)) >= 104:
            owner._ipc_dir.cleanup()
            raise ValueError('Set HB_IPC_DIR to a shorter directory for policy IPC')
        return path
    root.mkdir(parents=True,exist_ok=True,mode=0o700)
    return path


def state44(body_q, left_dfx, right_dfx, base_quat_wxyz):
    """Policy state: body 29 (legs 12, waist 3, left arm 7, right arm 7; rad), measured DFX6 left and right (hardware
    order, 1 open), gravity in the pelvis IMU frame (gear_sonic compute_projected_gravity)."""
    from scipy.spatial.transform import Rotation
    w, x, y, z = np.asarray(base_quat_wxyz, float)
    gravity = Rotation.from_quat([x, y, z, w]).inv().apply([0., 0., -1.])
    return np.r_[np.asarray(body_q, float), left_dfx, right_dfx, gravity].astype(np.float32)


class PreviewStop(SystemExit):
    """HB_PREVIEW_FIRST_FRAME=1: the first policy query's camera images are written and the rollout ends (appearance
    review of the evaluation cases without running them; the result of such a run is not an evaluation)."""


def _png(path, image):
    import struct
    import zlib
    image = np.ascontiguousarray(np.asarray(image, np.uint8)[..., :3])
    raw = b''.join(b'\x00' + row.tobytes() for row in image)
    chunk = lambda kind, data: (struct.pack('>I', len(data)) + kind + data
                                + struct.pack('>I', zlib.crc32(kind + data) & 0xffffffff))
    Path(path).write_bytes(b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', image.shape[1], image.shape[0],
                                                                         8, 2, 0, 0, 0))
                           + chunk(b'IDAT', zlib.compress(raw, 6)) + chunk(b'IEND', b''))


def _preview_stop(directory, current):
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    for camera in ('ego_view', 'chest'):
        _png(out/f'preview_{camera}.png', current[camera])
    print(f'HB_PREVIEW_FIRST_FRAME: wrote {out}/preview_*.png, stopping', flush=True)
    raise PreviewStop(0)


class PolicyClient:
    def __init__(self, directory, *, policy, task, device='cuda:0', timeout_s=900., config_overrides=None, policy_config=None):
        from multiprocessing.connection import Client
        directory = Path(directory)
        self.directory = directory
        cfg = resolve_policy(policy) if policy_config is None else dict(policy_config)
        if config_overrides:
            if set(config_overrides)-{'checkpoint_path','python'}:
                raise ValueError('Policy deployment overrides only support checkpoint_path and python')
            # Resolving a venv's python symlink selects the base interpreter and
            # silently drops its installed model dependencies.
            cfg.update({k:str(Path(v).expanduser().absolute() if k=='python' else Path(v).expanduser().resolve())
                        for k,v in config_overrides.items()})
        if missing_files(cfg):
            raise FileNotFoundError(f"{cfg['name']}: missing {missing_files(cfg)}")
        self.layout = LAYOUTS[cfg['action_space']]
        shared = os.environ.get('HB_POLICY_SERVER_DIR')
        if shared:  # a persistent server already holds this model (python evaluation/policy_client.py --serve-dir)
            self._connect_shared(Path(shared), directory, cfg, task)
            return
        key = directory/'policy.key'
        key.write_text(secrets.token_hex(32))
        os.chmod(key, 0o600)
        self.report_path, socket = directory/'policy_server.json', client_socket_path(directory, owner=self)
        self._socket_path=socket
        command, env = server_command(cfg, directory=directory, key=key, task=task, device=device,socket_path=socket)
        self.log = (directory/'policy_server.log').open('x')
        self.process = subprocess.Popen(command, env=env, stdin=subprocess.DEVNULL,
                                        stdout=self.log, stderr=subprocess.STDOUT, start_new_session=True)
        deadline = time.monotonic()+timeout_s
        while not (self.report_path.exists() and socket.exists()):
            if self.process.poll() is not None:
                raise RuntimeError(f'Policy server exited ({self.process.returncode}); see {directory}/policy_server.log')
            if time.monotonic() > deadline:
                self.close()
                raise TimeoutError('Policy server did not load in time')
            time.sleep(1.)
        self.report = json.loads(self.report_path.read_text())
        self.oom_retries = 0
        self.connection = Client(str(socket), family='AF_UNIX', authkey=bytes.fromhex(key.read_text().strip()))

    def _connect_shared(self, server, directory, cfg, task):
        """Use the persistent server in `server` (same policy and task text, checked), instead of starting one. Its
        load report is copied to the run directory with `shared_server` added; its log stays in `server`."""
        from multiprocessing.connection import Client
        self.process = None
        report = json.loads((server/'policy_server.json').read_text())
        if report.get('policy') != cfg['name'] or report.get('task_arg') != task or not report.get('persistent'):
            raise RuntimeError(f"Shared policy server {server} serves {report.get('policy')!r} with task "
                               f"{report.get('task_arg')!r}; this run needs {cfg['name']!r} with {task!r}")
        if Path(report['checkpoint']).resolve()!=Path(cfg['checkpoint_path']).resolve():
            raise RuntimeError('Shared policy server holds a different checkpoint from the requested deployment')
        self.report = dict(report, shared_server=str(server))
        self.report_path = directory/'policy_server.json'
        self.report_path.write_text(json.dumps(self.report, indent=1))
        self.log = (directory/'policy_server.log').open('x')
        self.log.write(f'shared persistent policy server: {server} (its log: {server}/policy_server.log)\n')
        self.oom_retries = 0
        self.connection = Client(str(server/'policy.sock'), family='AF_UNIX',
                                 authkey=bytes.fromhex((server/'policy.key').read_text().strip()))

    def predict(self, *, frame, history_frame, current, history, state, past_actions, history_valid, seed, video=None):
        """current/history: {'ego_view', 'chest'} -> HxWx3 uint8; state (44,); past_actions (40, 76 or 78) physical;
        history_valid (40,); video: {'ego_view', 'chest'} -> TxHxWx3 uint8, frames t-T+1..t. Returns (reply meta,
        arrays: action (40, 76 or 78) physical, router)."""
        if os.environ.get('HB_PREVIEW_FIRST_FRAME'):
            _preview_stop(self.directory, current)
        arrays = {f'current_{c}': current[c] for c in ('ego_view', 'chest')}
        arrays.update({f'history_{c}': history[c] for c in ('ego_view', 'chest')})
        arrays.update({f'video_{c}': video[c] for c in (video or {})})
        arrays.update(state=np.asarray(state, np.float32), past_actions=np.asarray(past_actions, np.float32),
                      history_valid=np.asarray(history_valid, np.float32))
        message = wire.pack(dict(kind='predict', frame=int(frame), history_frame=int(history_frame), seed=int(seed)),
                            arrays, array_aliases=self.report.get('wire_array_aliases') is True)
        for attempt in range(OOM_RETRIES+1):  # other sessions share the GPU: wait out a full card (physics paused)
            self.connection.send_bytes(message)
            meta, out = wire.unpack(self.connection.recv_bytes())
            if meta['kind'] != 'oom' or attempt == OOM_RETRIES:
                break
            self.oom_retries += 1
            print(f'Policy query at frame {frame}: CUDA out of memory, retry in {OOM_WAIT_S:g} s', flush=True)
            time.sleep(OOM_WAIT_S)
        if meta['kind'] != 'action':
            raise RuntimeError(f"Policy server error: {meta.get('error')}\n{meta.get('traceback', '')}")
        return meta, out

    def close(self):
        connection = getattr(self, 'connection', None)
        if connection is not None:
            try:
                connection.send_bytes(wire.pack(dict(kind='close')))
                connection.recv_bytes()
            except (EOFError, OSError):
                pass
            connection.close()
            self.connection = None
        if self.process is None:  # a shared server keeps running for the next client
            self.log.close()
            return
        if self.process.poll() is None:
            try:
                self.process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                self.process.wait(timeout=30)
        self.log.close()
        if getattr(self,'_socket_path',None) is not None:self._socket_path.unlink(missing_ok=True)
        if getattr(self, '_ipc_dir', None) is not None:
            self._ipc_dir.cleanup()


def serve_shared(directory, *, policy, task, device='cuda:0'):
    """Become a persistent policy server in `directory` (policy_server.json, policy.key, policy.sock there): the
    registered server command with --persistent, exec'd in place (sanitized environment, the policy's interpreter).
    Runs then connect with HB_POLICY_SERVER_DIR=<directory>; stop the server with SIGTERM."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    cfg = resolve_policy(policy)
    if missing_files(cfg):
        raise FileNotFoundError(f"{cfg['name']}: missing {missing_files(cfg)}")
    for stale in ('policy_server.json', 'policy.sock'):
        (directory/stale).unlink(missing_ok=True)
    key = directory/'policy.key'
    key.write_text(secrets.token_hex(32))
    os.chmod(key, 0o600)
    command, env = server_command(cfg, directory=directory, key=key, task=task, device=device)
    os.execve(command[0], command+['--persistent'], env)


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(description='Start a persistent policy server shared by evaluation runs.')
    p.add_argument('--serve-dir', type=Path, required=True)
    p.add_argument('--policy', required=True, help='<Policy>/<checkpoint>, e.g. ACT/a20_b512_s4000')
    p.add_argument('--task', required=True, help="the runs' --task-text, verbatim")
    p.add_argument('--device', default='cuda:0')
    a = p.parse_args()
    serve_shared(a.serve_dir, policy=a.policy, task=a.task, device=a.device)
