"""Closed-loop evaluation of the H2 + Sharpa pour-water policies in the registered Ceramic Studio pour task: the
ImageWAM Delta-flow (hf://humanoid-benchmark/g1-basket-transfer-imagewam-deltaflow76, h2-a18-pour-water/epoch-040),
pi0.5, GR00T N1.7 and Psi0 (hf://humanoid-benchmark/{pi05,groot,psi0}, a18-pour-water/epoch-020);
``--task bottle`` (a17; ``--policy groot_b256``: GR00T's 3-camera a17 / a18 re-trains). The cameras rendered are the checkpoint's own
(head + chest, or head + chest + wrist). ``--policy expert --mode replay`` (executor parity) runs LeRobot
training episodes on their own layouts with their recorded actions instead of a model, without views.
``--policy fm_dit|dp|act``: the FM-DiT / DP / ACT baselines (evaluation/baselines), trained from the task's
LeRobot data (BASELINE_RUNS/<model task>/<policy>/checkpoints/final; adapter baseline.py).

    .venv_sim/bin/python evaluation/runners/h2_sharpa_policy_eval.py --mode fixed  --episodes 50 --gpu 1 --out <dir>
    .venv_sim/bin/python evaluation/runners/h2_sharpa_policy_eval.py --policy pi05 --mode random --episodes 50 --gpu 1 --out <dir>

``fixed``: every episode starts from the registered layout (configs/examples/h2_sonic_sharpa_ceramic_studio_pour_water.json);
episodes differ only in the policy's sampling seed. ``random``: each episode draws a layout from the collection
profile h2_pour_water_r1 (the training data's placement ranges) with held-out seeds 1000 + i (the a18 data used 0-102).

Execution (offline PD with the torso support): no SONIC runtime. The CPU Newton/MuJoCo
simulation (500 Hz, the experiment's elastic torso support kept on as in every a18 demonstration) pauses while the
policy's views are rendered and its chunk inferred. Each 30 Hz policy row is body_target31 + hands44 (the a18 actions):
the 31 body joints track the row (linearly interpolated between rows) with the expert's measured LowCmd gains; from
4.23 s (ENGAGE_S, when the expert's skill server took it over) the right arm also gets the expert's feed-forward (the skill server's RNE gravity of the arm and, while the pitcher is
lifted, its payload weight) and the row velocity as dq, as its direct arm override did; the 44 Sharpa targets go to the
hands. Chunks of 16 rows are executed whole, then the policy is queried again (head + chest rendered live,
h2_sharpa_live_cameras.py; observation.state75 + projected gravity; the 16 executed rows as history).

Success: the collection QA of h2_pour_water_r1 at the end state (cup >= 150 mL, spill <= 10 mL, pitcher within 2 cm
of its start and upright cos >= 0.95, released by the right hand, not fallen) and the props unmoved (cup and table
< 5 mm over the whole episode). An episode ends at the policy budget, when the robot falls, or when success has held
for 3 s. Each episode keeps its session (combined_states.npz, experiment.json), the policy log and view video, and a
rendered demo (videos/rollout.mp4: third-person, head, chest), rendered after all rollouts.
"""
from __future__ import annotations

import tempfile
import argparse
from datetime import datetime
import json
import math
import os
from pathlib import Path
import secrets
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _path in (ROOT / 'src', ROOT / 'evaluation/runners'):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

CONFIG = ROOT / 'configs/examples/h2_sonic_sharpa_ceramic_studio_pour_water.json'
PROFILE = 'h2_pour_water_r1'
A18 = ROOT / 'data/h2_pour_water/h2_pour_water_r1'
# Model files, environments and supports live under data/hb_models in this checkout (not distributed yet:
# evaluation/assets/MISSING.md); the HB_MODELS environment variable overrides it.
HB_MODELS = Path(os.environ.get('HB_MODELS') or ROOT / 'data/hb_models')
SUPPORT = HB_MODELS / 'imagewam_h2_pour/support'
CHECKPOINT = HB_MODELS / 'imagewam_h2_pour/h2-a18-pour-water/epoch-040/step_011400.pt'
WEIGHTS = HB_MODELS / 'imagewam_weights'
POLICY_PYTHON = HB_MODELS / 'imagewam_env/.venv/bin/python'
MODELS, STACKS = HB_MODELS / 'hf_new', HB_MODELS / 'stacks'
ADAPTERS = ROOT / 'evaluation/runners/h2_policy_adapters'
# The FM-DiT / DP / ACT baselines (evaluation/baselines): policy name -> label; runs under BASELINE_RUNS.
BASELINES = {'fm_dit': 'H2FMDiT', 'dp': 'H2DP', 'act': 'H2ACT', 'ode_mlp': 'H2ODEMLP', 'flash': 'H2FLASH'}
BASELINE_RUNS = HB_MODELS / 'baselines'
PROMPT = ("Grasp the pitcher's handle with the right hand, lift it, pour water into the glass tumbler, then put the "
          "pitcher back where it stood and let go.")
# Tasks (the bottle cap is evaluated like the pour). Each task names its
# experiment, collection profile (layout sampler, QA), the recorded expert data (gains, feature order, constant
# action dims), the model folders' task name, the policy budget (about 1.5x the mean demonstration: pour 24 s -> 36 s,
# bottle cap 38 s -> 60 s) and when each arm gets the expert's feed-forward (the median time the expert's skill
# server took that arm over: pour right 4.23 s in every episode; bottle cap left 9.0-10.3 s, median 9.22 s, right
# 14.9-16.2 s, median 15.10 s; before it the arm holds on pure PD as SONIC held it). Bottle-cap arms carry no payload
# term (the expert issued no `payload` call).
TASKS = {
    'pour': dict(id='h2_pour_water', config=CONFIG, profile=PROFILE, data=A18, layouts='h2_sharpa_pour_layout',
                 model_task='a18-pour-water', short='a18', budget_s=36., prompt=PROMPT,
                 stats=SUPPORT / 'dataset_stats_issued.json'),
    'bottle': dict(id='h2_unscrew_bottle_cap', config=ROOT / 'configs/examples/h2_sonic_sharpa_ceramic_studio_bottle_cap.json',
                   profile='h2_unscrew_bottle_cap_r1', data=ROOT / 'data/h2_unscrew_bottle_cap/h2_unscrew_bottle_cap_r1',
                   layouts='h2_sharpa_bottle_cap_layout', model_task='a17-unscrew-bottle', short='a17', budget_s=60.,
                   prompt=("Facing the worktable, grasp the glaze bottle with the left hand in a fist and lift it, then "
                           "unscrew the cap with the right hand's five fingers and lift it off."),
                   stats=HB_MODELS / 'a17_support/a17_action_stats.json',
                   engage=(('left', 9.22), ('right', 15.10))),
}


def checkpoint_views(path: Path) -> tuple:
    """The cameras a checkpoint reads (its dataset_meta/modality.json video keys, in order; head + chest if absent)."""
    modality = Path(path) / 'dataset_meta/modality.json'
    return tuple(json.loads(modality.read_text())['video']) if modality.exists() else ('head', 'chest')


def policy_spec(name: str, task: str, checkpoint: Path | None = None) -> dict:
    """Every model gets the same observation (live head + chest 480x640 RGB, state78) and the same execution (the
    first 16 rows of its chunk, then a new query); only the server differs. The HF checkpoints are the task folders
    of hf://humanoid-benchmark/{pi05,groot,psi0} (final epoch 20) and, for the pour only, the ImageWAM epoch 40."""
    t = TASKS[task]
    folder, short, prompt = t['model_task'], t['short'], t['prompt']
    if name == 'imagewam':
        if task != 'pour':
            raise SystemExit('the ImageWAM (Delta-flow) has no checkpoint for this task')
        return dict(label='H2ImageWAM', checkpoint='a18_e40', python=POLICY_PYTHON, path=CHECKPOINT)
    if name == 'pi05':
        return dict(label='H2Pi05', checkpoint=f'{short}_e20', python=STACKS / 'openpi/.venv/bin/python',
                    adapter=ADAPTERS / 'pi05.py', path=MODELS / f'pi05/{folder}/epoch-020',
                    config=dict(openpi=str(STACKS / 'openpi'), code=str(MODELS / 'pi05/code/hb_pi05'),
                                aug=str(MODELS / 'groot/code/hb_groot'), config_name=f'pi05_hb_h2_{short}', prompt=prompt))
    if name in ('groot', 'groot_b256', 'groot_b512_2cam', 'groot_b512_2cam_s2000', 'groot_e10'):
        # groot_b256: the a17 / a18 re-trains (global batch 256, 4000 steps, 3 cameras, the aligned proprio
        # augmentation); the a14 folder has only the steps 2000/4000 of that recipe. The last checkpoint is used.
        # groot_b512_2cam: the b256 recipe with head + chest and global batch 512, 4000 steps (folder b512-2cam).
        # groot_b512_2cam_s2000: the same run's step 2000.
        # groot_e10: epoch 10 of the run whose epoch 20 is `groot` (VLM frozen, batch 696).
        if name in ('groot_b256', 'groot_b512_2cam', 'groot_b512_2cam_s2000') and task not in ('bottle', 'pour'):
            raise SystemExit(f'{name} is an a17 (bottle cap) / a18 (pour) re-train')
        sub, ckpt = (('b256/step-004000', f'{short}_b256_s4000') if name == 'groot_b256' else
                     ('epoch-010', f'{short}_e10') if name == 'groot_e10' else
                     ('b512-2cam/step-004000', f'{short}_b512_2cam_s4000') if name == 'groot_b512_2cam' else
                     ('b512-2cam/step-002000', f'{short}_b512_2cam_s2000') if name == 'groot_b512_2cam_s2000' else
                     ('step-004000', f'{short}_s4000') if task == 'bulb' else ('epoch-020', f'{short}_e20'))
        path = MODELS / f'groot/{folder}/{sub}'
        return dict(label='H2GR00T_N17', checkpoint=ckpt, python=STACKS / 'Isaac-GR00T/.venv/bin/python',
                    adapter=ADAPTERS / 'groot.py', path=path, views=checkpoint_views(path),
                    config=dict(repo=str(STACKS / 'Isaac-GR00T'), code=str(MODELS / 'groot/code/hb_groot'), prompt=prompt))
    if name in ('psi0', 'psi0_b512', 'psi0_b512_2cam'):
        # psi0_b512: the a17 / a18 re-trains (global batch 512, 4000 steps, head + chest + wrist,
        # the GR00T-aligned proprio augmentation); the a14 folder has only that recipe (steps 2000/4000). The last
        # checkpoint is used; the cameras are the image keys of its run_config.json (the ones the adapter feeds).
        # psi0_b512_2cam (a18 only): the same with head + chest and hb_delay_prob 0.15.
        if name == 'psi0_b512' and task not in ('bottle', 'pour'):
            raise SystemExit('psi0_b512 is the a17 (bottle cap) / a18 (pour) re-train')
        if name == 'psi0_b512_2cam' and task != 'pour':
            raise SystemExit('psi0_b512_2cam exists only for a18 (pour) on hf (2026-11-15)')
        sub, ckpt = (('b512/step-004000', f'{short}_b512_s4000') if name == 'psi0_b512' else
                     ('b512-2cam/step-004000', f'{short}_b512_2cam_s4000') if name == 'psi0_b512_2cam' else
                     ('step-004000', f'{short}_s4000') if task == 'bulb' else ('epoch-020', f'{short}_e20'))
        path = MODELS / f'psi0/{folder}/{sub}'
        run_config = path / 'run_config.json'
        views = (tuple(k.rsplit('.', 1)[1] for k in
                       json.loads(run_config.read_text())['data']['transform']['repack']['image_keys'])
                 if run_config.exists() else ('head', 'chest'))
        return dict(label='H2Psi0', checkpoint=ckpt, python=STACKS / 'Psi0/.venv/bin/python',
                    adapter=ADAPTERS / 'psi0.py', path=path, views=views,
                    config=dict(repo=str(STACKS / 'Psi0'), code=str(MODELS / 'psi0/code/hb_psi0'),
                                aug=str(MODELS / 'groot/code/hb_groot'), vlm=str(MODELS / 'Qwen3-VL-2B-Instruct'),
                                run_dir=str(HB_MODELS / f'psi0_run/{ckpt}'), prompt=prompt))
    if name in BASELINES:
        # FM-DiT / DP / ACT (evaluation/baselines): trained from the task's LeRobot data
        # (evaluation/baselines/train.py, run directory BASELINE_RUNS/<model task>/<name>); the run's checkpoints/final.
        # The cameras are the checkpoint's (config.json contract). ``checkpoint`` (--checkpoint): another
        # checkpoint directory of the same baseline, e.g. hf://humanoid-benchmark/fm-dit <task>/b512-cont/step-010000.
        path = Path(checkpoint) if checkpoint is not None else BASELINE_RUNS / folder / name / 'checkpoints/final'
        config = path / 'config.json'
        meta = json.loads(config.read_text()) if config.exists() else {}
        views = tuple(meta.get('contract', {}).get('cameras', ('head', 'chest')))
        return dict(label=BASELINES[name], checkpoint=f"{short}_s{int(meta.get('step') or 0):06d}",
                    python=STACKS / 'baselines/.venv/bin/python', adapter=ADAPTERS / 'baseline.py', path=path,
                    views=views, config=dict(policy=name, prompt=prompt))
    if name == 'expert':
        # Executor parity: no model; the recorded rows of a training episode (--mode replay).
        return dict(label='H2Expert', checkpoint=f'{short}_replay', path=t['data'] / 'lerobot', views=())
    raise KeyError(name)


POLICY_NAMES = ('imagewam', 'pi05', 'groot', 'psi0', 'groot_b256', 'psi0_b512', 'expert', 'groot_b512_2cam',
                'groot_b512_2cam_s2000', 'groot_e10', 'psi0_b512_2cam', *BASELINES)
POLICIES = {name: policy_spec(name, 'pour') for name in POLICY_NAMES[:4]}  # the pour batches
FREQUENCY, RECORD_EVERY, POLICY_HZ, CHUNK = 500, 10, 30, 16


def _load_control_rate():
    import importlib.util
    spec = importlib.util.spec_from_file_location('control_rate', ROOT / 'evaluation/control_rate.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CONTROL_RATE = _load_control_rate()  # evaluation/control_rate.py (FLASH evaluated at the 500 Hz step)
RANDOM_SEED_BASE = 1000
SUSTAIN_S = 3.0
# The expert's skill server took the right arm over (gravity + payload feed-forward, reference dq) at 4.22-4.24 s in
# every a18 episode and kept it to the end; before that SONIC held it with pure PD (dq 0, tau 0) and it sagged. The
# policy reads that sag in its state (a 0.05 rad right-arm difference at frame 16 flipped its chunk), so
# the feed-forward switches on at the same time.
ENGAGE_S = 4.23


# -- policy server ---------------------------------------------------------------------------------------------------
class PolicyClient:
    def __init__(self, directory: Path, gpu: int, stats: Path, spec: dict, timeout_s=1800.):
        from multiprocessing.connection import Client
        import importlib.util
        wire_spec = importlib.util.spec_from_file_location('policy_wire', ROOT / 'evaluation/policy_wire.py')
        self.wire = importlib.util.module_from_spec(wire_spec)
        wire_spec.loader.exec_module(self.wire)
        directory.mkdir(parents=True, exist_ok=True)
        self.socket = Path(tempfile.gettempdir()) / f'h2pol_{os.getpid()}_{secrets.token_hex(4)}.sock'
        key = directory / '.authkey'
        key.write_bytes(secrets.token_bytes(32))
        key.chmod(0o600)
        report = directory / 'policy_server.json'
        report.unlink(missing_ok=True)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), HF_HUB_OFFLINE='1', PYTHONNOUSERSITE='1')
        env.pop('PYTHONPATH', None)
        self.log = (directory / 'policy_server.log').open('w')
        if 'adapter' in spec:
            model_args = ['--adapter', str(spec['adapter']),
                          '--adapter-config', json.dumps(dict(spec['config'], checkpoint=str(spec['path'])))]
        else:
            model_args = ['--support', str(SUPPORT), '--checkpoint', str(CHECKPOINT), '--weights', str(WEIGHTS),
                          '--stats', str(stats), '--text-cache', str(SUPPORT / 'text_cache.pt')]
        self.process = subprocess.Popen(
            [str(spec['python']), '-I', '-B', str(ROOT / 'evaluation/runners/h2_sharpa_policy_server.py'), *model_args,
             '--socket', str(self.socket), '--authkey-file', str(key), '--report', str(report)],
            env=env, stdout=self.log, stderr=subprocess.STDOUT)
        deadline = time.monotonic() + timeout_s
        while not report.exists():
            if self.process.poll() is not None:
                raise RuntimeError(f'policy server exited ({self.process.returncode}); see {directory}/policy_server.log')
            if time.monotonic() > deadline:
                raise TimeoutError('policy server did not load')
            time.sleep(1.)
        self.info = json.loads(report.read_text())
        for _ in range(100):
            try:
                self.connection = Client(str(self.socket), family='AF_UNIX', authkey=key.read_bytes())
                break
            except (FileNotFoundError, ConnectionRefusedError):
                time.sleep(.2)
        else:
            raise RuntimeError('could not connect to the policy server')

    def act(self, images, state, past, valid, seed):
        """images: {view: 480x640x3 uint8} for the checkpoint's views (head, chest[, wrist])."""
        arrays = {view: np.ascontiguousarray(image, np.uint8) for view, image in images.items()}
        self.connection.send_bytes(self.wire.pack(dict(seed=int(seed)), dict(
            arrays, state=np.asarray(state, np.float32), past_actions=np.asarray(past, np.float32),
            history_valid=np.asarray(valid, np.float32))))
        meta, arrays = self.wire.unpack(self.connection.recv_bytes())
        if not meta.get('ok'):
            raise RuntimeError(f"policy error: {meta.get('error')}\n{meta.get('traceback')}")
        # control-rate execution (FLASH, evaluation/control_rate.py): the chunk's polynomial, else None
        self.last_polynomial = CONTROL_RATE.PolynomialChunk.from_reply(meta, arrays)
        return arrays['action'], arrays['raw'], float(meta['infer_s'])

    def close(self):
        try:
            self.connection.send_bytes(self.wire.pack(dict(close=True)))
            self.connection.close()
        except Exception:  # noqa: BLE001
            pass
        try:
            self.process.wait(timeout=60)
        except subprocess.TimeoutExpired:
            self.process.kill()
        self.log.close()
        self.socket.unlink(missing_ok=True)


class ExpertReplay:
    """Executor parity (``--policy expert --mode replay``): instead of a model, the recorded
    action.body_target + action.hands rows of LeRobot training episode `index` (frame 0 = simulation time 0, 30 Hz),
    served in the policies' chunks; past the episode's end the last row repeats. Needs no views and no GPU."""

    def __init__(self, data: Path):
        self.data = Path(data)
        self.info = dict(load_s=0., checkpoint=str(self.data / 'lerobot'))
        self.rows, self.cursor = None, 0

    def start(self, index: int):
        import pyarrow.parquet as pq
        table = pq.read_table(self.data / f'lerobot/data/chunk-000/episode_{index:06d}.parquet',
                              columns=['action.body_target', 'action.hands']).to_pydict()
        self.rows = np.concatenate([np.asarray(table['action.body_target'], np.float32),
                                    np.asarray(table['action.hands'], np.float32)], 1)
        self.cursor = 0

    def act(self, images, state, past, valid, seed):
        rows = self.rows[np.minimum(np.arange(self.cursor, self.cursor + CHUNK), len(self.rows) - 1)]
        self.cursor += CHUNK
        return rows, rows, 0.

    def close(self):
        pass


class NullCameras:
    """No live views (the expert replay reads none)."""

    def render(self, frame):
        return {}

    def close(self):
        pass


def replay_source(data: Path, index: int) -> Path:
    """The collection episode folder (with its layout.json and session) of LeRobot episode `index`."""
    for line in (Path(data) / 'lerobot/meta/sim_episodes.jsonl').read_text().splitlines():
        row = json.loads(line)
        if row['episode_index'] == index:
            return Path(data) / row['source_episode']
    raise KeyError(f'LeRobot episode {index} is not in {data}/lerobot/meta/sim_episodes.jsonl')


def rebase_layout(source: Path, config: Path):
    """The collection episode's layout for a replay on the current registered config. A layout names the sha256 of
    the config it was sampled for; when the config changed after the collection (a17: the sage look,
    bottle 003 / cap 002, geometry and physics identical), the layout is rebased onto the current file and every
    difference between the episode's recorded experiment config and the current config with this layout is listed
    (a notice for the reader, not a refusal). Returns (layout, differences)."""
    import hashlib
    from h2_sonic_sharpa_sim import apply_layout
    layout = json.loads((Path(source) / 'layout.json').read_text())
    data = Path(config).read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    if layout.get('base_config_sha256') == sha:
        return layout, []
    rebased = dict(layout, base_config_sha256=sha, replay_rebased_from_sha256=layout.get('base_config_sha256'))
    recorded = json.loads((Path(source) / 'session/experiment.json').read_text())['config']
    current = apply_layout(json.loads(data), rebased, data)
    differences = []

    def walk(a, b, path):
        if isinstance(a, dict) and isinstance(b, dict):
            for key in sorted(set(a) | set(b)):
                walk(a.get(key, '<absent>'), b.get(key, '<absent>'), f'{path}/{key}')
        elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
            for i, (x, y) in enumerate(zip(a, b)):
                walk(x, y, f'{path}[{i}]')
        elif a != b:
            differences.append(dict(path=path, recorded=json.dumps(a)[:200], current=json.dumps(b)[:200]))

    walk(recorded, current, '')
    rebased['replay_config_differences'] = [d['path'] for d in differences]
    return rebased, differences


# -- helpers ---------------------------------------------------------------------------------------------------------
def expert_gains(data: Path = A18):
    """Per-joint kp/kd of the expert's applied LowCmd (median over the task's episode 000000; constant in time).
    Without the collection session (a copy holding only the LeRobot export), the same
    episode's LeRobot simulation sidecar (lerobot/sim, lowcmd_applied as 31 x 5 rows) and the action.body_target names
    are used: on a18 both sources give identical gains. Without either, SONIC H2's MOTOR_KP / MOTOR_KD, which equal the recorded a17 and a18 gains exactly."""
    session = data / 'episodes/000000/session/combined_states.npz'
    sidecar = data / 'lerobot/sim/chunk-000/episode_000000.parquet'
    if session.exists():
        with np.load(session, allow_pickle=False) as d:
            applied = d['lowcmd_applied']
            names = d['body_joint_names'].astype(str).tolist()
    elif not sidecar.exists():
        import yaml
        names = dataset_names(data)[1]
        config = yaml.safe_load((ROOT / 'upstream/SONIC_unitree_h2/config/sim/h2.yaml').read_text())
        order = [config['MUJOCO_BODY_JOINT_NAMES'].index(n) for n in names]   # SONIC lists the head before the arms
        print(f'[eval] notice: no {session.relative_to(ROOT)} nor LeRobot sim sidecar; expert gains = SONIC H2 '
              f'MOTOR_KP / MOTOR_KD (equal to the recorded a17 / a18 gains)', flush=True)
        return names, np.asarray(config['MOTOR_KP'], float)[order], np.asarray(config['MOTOR_KD'], float)[order]
    else:
        import pyarrow.parquet as pq
        names = dataset_names(data)[1]
        table = pq.read_table(data / 'lerobot/sim/chunk-000/episode_000000.parquet', columns=['lowcmd_applied'])
        applied = np.asarray(table.column('lowcmd_applied').to_pylist(), np.float64).reshape(-1, len(names), 5)
        print(f'[eval] notice: no {session.relative_to(ROOT)}; expert gains from the LeRobot sim sidecar of episode 0',
              flush=True)
    return names, np.nanmedian(applied[:, :, 2], 0), np.nanmedian(applied[:, :, 3], 0)


def dataset_names(data: Path = A18):
    meta = data / 'lerobot/meta/info.json'
    fallback = next((t['names'] for t in TASKS.values() if t['data'] == data and 'names' in t), None)
    if not meta.exists() and fallback is not None and Path(fallback).exists():
        f = json.loads(Path(fallback).read_text())   # reconstructed names (HB_MODELS/<task>_support/README.md)
        return f['observation.state'], f['action.body_target'], f['action.hands']
    info = json.loads(meta.read_text())
    f = info['features']
    return f['observation.state']['names'], f['action.body_target']['names'], f['action.hands']['names']


def write_json(path: Path, data):
    from humanoid_newton.collect.recorder import to_jsonable
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, default=to_jsonable) + '\n')
    tmp.replace(path)


def wait_for_real_robot():
    from humanoid_newton.cli.hb import real_robot_block
    notified = False
    while real_robot_block('h2_policy_eval'):
        if not notified:
            print('[eval] a real-robot controller runs on this machine: GPU work paused', flush=True)
            notified = True
        time.sleep(60.)


# -- one episode -----------------------------------------------------------------------------------------------------
class Episode:
    def __init__(self, ep: Path, mode: str, index: int, args, gains, names, layout: dict | None = None):
        """``layout``: a given layout (e.g. a training episode's layout.json for the expert replay,
        h2_policy_expert_replay.py) instead of the registered (fixed) or sampled (random) one."""
        from scipy.spatial.transform import Rotation
        from h2_sonic_sharpa_sim import CombinedSimulation, load_experiment
        from h2_sharpa_skill_server import SkillServer
        import importlib
        self.Rotation = Rotation
        self.ep, self.mode, self.index, self.args = ep, mode, index, args
        self.task = args.task
        task = TASKS[self.task]
        self.policy_seed = {'fixed': 1, 'train': 3}.get(mode, 2) * 100000 + index
        layout_path = None
        if layout is not None:
            layout_path = ep / 'layout.json'
            layout_path.write_text(json.dumps(layout, indent=2) + '\n')
        elif mode == 'random':
            layouts = importlib.import_module(task['layouts'])
            profile = layouts.load_profile(task['profile'])
            layout = layouts.sample_layout(profile, RANDOM_SEED_BASE + index)
            layout_path = ep / 'layout.json'
            layout_path.write_text(json.dumps(layout, indent=2) + '\n')
        self.config_differences = []
        if mode in ('replay', 'train'):  # the training episode's own layout, on the current registered config
            layout_path = ep / 'layout.json'
            layout, self.config_differences = rebase_layout(replay_source(task['data'], index), task['config'])
            layout_path.write_text(json.dumps(layout, indent=2) + '\n')
        self.layout_path = layout_path
        self.experiment = load_experiment(task['config'], layout_path)
        self.sim = CombinedSimulation(FREQUENCY, 'cpu', experiment=self.experiment)
        self.server = SkillServer(self.sim, self.experiment['config'])  # passive: contacts and right-arm feed-forward
        for _ in range(10):
            self.sim.step(support=True)
        self.sim.reset()
        sim = self.sim
        body_names, kp, kd = gains
        if list(sim.bound.source.body_names) != body_names:
            raise ValueError('DDS body order differs from the expert recording')
        state_names, target_names, hand_names = names
        # --first-history state: observation.state75 columns in action75 order (body 31 | hands 44)
        try:
            self.state_to_action = np.array([list(state_names).index(n) for n in list(target_names) + list(hand_names)])
        except ValueError:
            self.state_to_action = np.arange(75)
        sim_hands = list(sim.bound.source.hand_names)
        if target_names != body_names or state_names[:31] != body_names or sorted(hand_names) != sorted(sim_hands):
            raise ValueError('a18 feature order differs from the simulation')
        self.kp, self.kd = kp.astype(float), kd.astype(float)
        # Action dimensions that never changed in the a18 data (the 22 left-hand targets) are executed and fed back at
        # their recorded constant: the policy's ~0.003 rad noise there moved the idle left fingers, whose measured
        # state spans ~3e-4 rad in training, and the normalized state left the training range.
        stats = json.loads(Path(args.stats).read_text())['action']['action75']
        low, high = np.asarray(stats['global_q01']), np.asarray(stats['global_q99'])
        self.constant_dims = np.flatnonzero(high - low < 1e-4)
        self.constant_values = low[self.constant_dims].astype(np.float32)
        self.hands_to_sim = np.array([hand_names.index(n) for n in sim_hands])        # dataset -> sim order
        self.sim_to_state = np.array([sim_hands.index(n) for n in state_names[31:]])   # sim -> dataset order
        self.right_arm = self.server.arms['right'].dds
        labels = [str(label) for label in sim.body_labels]
        self.labels = labels
        self.pelvis = next(i for i, l in enumerate(labels) if l.rsplit('/', 1)[-1] == 'pelvis')
        poses = sim.state.body_q.numpy()
        if self.task == 'pour':
            item = self.experiment['config']['pour_liquids'][0]
            self.liquid = item['name']
            self.source_row = next(i for i, l in enumerate(labels) if l.rsplit('/', 1)[-1] == item['source'])
            self.target_row = next(i for i, l in enumerate(labels) if l.rsplit('/', 1)[-1] == item['target'])
            pitcher_body = sim.object_bodies['pitcher'][0]
            self.payload = dict(object='pitcher', body=pitcher_body, mass=float(sim.model.body_mass.numpy()[pitcher_body]),
                                com=sim.model.body_com.numpy()[pitcher_body].astype(float).copy(), scale=1.)
            self.pitcher0 = poses[pitcher_body].astype(float).copy()
            self.cup0 = poses[sim.object_bodies['cup'][0]].astype(float).copy()
            # (side, feed-forward start s, payload): the right arm at --engage-s with the pitcher's weight once lifted
            self.engage = (('right', args.engage_s, True),)
        elif self.task == 'bottle':
            self.payload = None
            self.bottle0 = poses[sim.object_bodies['bottle'][0]].astype(float).copy()
            self.cap0 = poses[sim.object_bodies['cap'][0]].astype(float).copy()
            self.engage = tuple((side, at, False) for side, at in task['engage'])
        else:
            self.payload = None
            self.bulb0 = poses[sim.object_bodies['bulb'][0]].astype(float).copy()
            self.socket0 = poses[sim.object_bodies['bulb_socket'][0]].astype(float).copy()
            self.pelvis0 = poses[self.pelvis].astype(float).copy()
            self.engage = tuple((side, at, False) for side, at in task['engage'])
        # Elastic torso support: always on for the tabletop tasks (their configs' torso_support). The walking task:
        # the band as in the expert data for SONIC's initialization (support_s), then with --assist anchor (the
        # robot must be able to walk, not fall at once) the band stays on with its anchor moved by the
        # base velocity that the executed leg/waist targets imply (h2_policy_leg_odometry.py, trained on the a14
        # expert data); --assist none leaves the robot free (every episode then fell at about 4.8 s).
        self.support_s = task.get('support_s')
        self.odometry = self.sonic = self.leg_odometry = None
        self.anchor_velocity = np.zeros(3)
        assist = getattr(args, 'assist', 'none') if self.support_s is not None else 'none'
        if assist == 'anchor':
            from h2_policy_leg_odometry import Odometry
            self.odometry = Odometry(task['odometry'])
            self.anchor_yaw = float(sim.spawn_rotation.as_euler('xyz')[2])
            self.anchor_translation = np.asarray(sim.spawn_translation, float).copy()
        elif assist == 'sonic':
            # --assist sonic: SONIC back in the loop, synchronous in simulation time (h2_sonic_python.py): after
            # SONIC's initialization the support ends; every 20 ms SONIC tracks the current chunk's body targets
            # (an h2 joint reference, as the expert's skill server sent) with an absolute heading reference (the
            # leg-odometry yaw rate integrated from SONIC's start), and its legs and waist are executed; the arms,
            # head and hands keep the policy's targets (the expert's arm overrides).
            from h2_policy_leg_odometry import Odometry
            from h2_sonic_python import SonicH2
            self.leg_odometry = Odometry(task['odometry'])
            self.sonic = SonicH2()
            self.sonic_heading = None
            self.sonic_targets = None
        self.ff_tau = {side: np.zeros(7) for side, _, _ in self.engage}
        self.lifted = False
        self.records, self.queries, self.max_disp = [], [], {}
        session = ep / 'session'
        session.mkdir(parents=True, exist_ok=True)
        write_json(session / 'experiment.json', self.experiment)

    # observation -----------------------------------------------------------------------------------------------------
    def state78(self):
        sim = self.sim
        q, _ = sim.bound.body_state(sim.state.joint_q.numpy(), sim.state.joint_qd.numpy())
        hands = sim.bound.hand_state(sim.state.joint_q.numpy())[self.sim_to_state]
        pelvis = sim.state.body_q.numpy()[self.pelvis]
        gravity = self.Rotation.from_quat(pelvis[3:7]).inv().apply([0., 0., -1.])
        return np.concatenate([q, hands, gravity]).astype(np.float32)

    def frame(self, index):
        if self.task != 'pour':  # no liquids: the body poses (and the screw states for the lamp's lit look)
            return dict(index=int(index), time_s=float(self.sim.elapsed), body_q=self.sim.state.body_q.numpy().copy(),
                        screw=json.loads(json.dumps(self.sim.screw_states(), default=float)))
        times = [r['time'] for r in self.records] or [0.]
        states = [r['pour'] for r in self.records] or [json.dumps(self.sim.pour_states())]
        src = [r['body_q'][self.source_row] for r in self.records] or [self.sim.state.body_q.numpy()[self.source_row]]
        tgt = [r['body_q'][self.target_row] for r in self.records] or [self.sim.state.body_q.numpy()[self.target_row]]
        if len(times) < 2:
            times, states, src, tgt = [times[0], times[0] + .02], states * 2, src * 2, tgt * 2
        return dict(index=int(index), time_s=float(self.sim.elapsed), body_q=self.sim.state.body_q.numpy().copy(),
                    pour_history=dict(time=list(map(float, times)), states=list(states),
                                      source_pose=np.asarray(src).tolist(), target_pose=np.asarray(tgt).tolist()))

    def first_frame(self):
        return dict(body_q=self.sim.state.body_q.numpy().copy(), body_labels=self.labels,
                    robot_body_count=int(self.sim.robot_body_count), pour=self.sim.pour_states())

    # control ---------------------------------------------------------------------------------------------------------
    def arm_tau(self, side, payload):
        """The skill server's arm feed-forward: RNE gravity at the measured pose, plus (pour) the pitcher's weight
        while it is lifted."""
        arm = self.server.arms[side]
        arm.sync()
        tau = arm.bias_torque(arm.measured_q())
        if payload:
            pitcher = self.sim.state.body_q.numpy()[self.payload['body']]
            self.lifted = float(pitcher[2] - self.pitcher0[2]) > .01
            if self.lifted:
                tau = tau + self.server._payload_torque(arm, self.payload)
        return tau

    def supported(self):
        """The elastic band on this step: always for the tabletop tasks; for the walking task during SONIC's
        initialization and, with the moving anchor (--assist anchor), afterwards."""
        return self.support_s is None or self.sim.elapsed < self.support_s or self.odometry is not None

    def sonic_active(self):
        return self.sonic is not None and self.sim.elapsed >= self.support_s

    def sonic_tick(self, chunk, chunk_start, history):
        """One 20 ms SONIC tick: legs + waist targets (DDS 0-14) for the next 20 ms."""
        sim = self.sim
        pose = sim.state.body_q.numpy()[sim.root_body]
        angular = self.Rotation.from_quat(pose[3:7]).inv().apply(sim.state.body_qd.numpy()[sim.root_body, 3:])
        q, dq = sim.bound.body_state(sim.state.joint_q.numpy(), sim.state.joint_qd.numpy())
        positions, velocities = self.sonic.reference(chunk[:, :31], sim.elapsed * POLICY_HZ - chunk_start)
        self.anchor_velocity = self.leg_odometry.velocity(history)
        wz = float(self.anchor_velocity[2])
        if self.sonic_heading is None:
            self.sonic_heading = float(self.Rotation.from_quat(pose[3:7]).as_euler('xyz')[2])
        self.sonic_heading += wz * .02
        roots = np.asarray([np.roll(self.Rotation.from_euler('z', self.sonic_heading + wz * .1 * f).as_quat(), 1)
                            for f in range(10)])
        self.sonic_targets = self.sonic.tick(np.array([pose[6], *pose[3:6]]), angular, q, dq, positions, velocities,
                                             roots)

    def close(self):
        if self.sonic is not None:
            self.sonic.close()
            self.sonic = None

    def anchor_row(self, history):
        """Base velocity (pelvis yaw frame) implied by the executed body targets, newest row last."""
        if self.odometry is not None and self.sim.elapsed >= self.support_s:
            self.anchor_velocity = self.odometry.velocity(history)

    def anchor_step(self, dt):
        """Move the band's frame with the current velocity estimate (after SONIC's initialization)."""
        if self.odometry is None or self.sim.elapsed < self.support_s:
            return
        vx, vy, wz = self.anchor_velocity
        c, s = math.cos(self.anchor_yaw), math.sin(self.anchor_yaw)
        self.anchor_translation[0] += (c * vx - s * vy) * dt
        self.anchor_translation[1] += (s * vx + c * vy) * dt
        self.anchor_yaw += wz * dt
        self.sim.support_frame = (self.Rotation.from_euler('z', self.anchor_yaw), self.anchor_translation)

    def anchor_pose(self):
        if self.odometry is None:
            return None
        return [round(float(self.anchor_translation[0]), 4), round(float(self.anchor_translation[1]), 4),
                round(math.degrees(self.anchor_yaw), 2)]

    def record(self, fields, stage):
        sim = self.sim
        self.records.append(dict(time=float(sim.elapsed), support=self.supported(),
                                 anchor=self.anchor_pose() or [np.nan] * 3, q=sim.state.joint_q.numpy().copy(),
                                 qd=sim.state.joint_qd.numpy().copy(), body_q=sim.state.body_q.numpy().copy(),
                                 hand_target=sim.hand_target.copy(), stage=stage, pour=json.dumps(sim.pour_states()),
                                 screw=json.dumps(sim.screw_states(), default=float),
                                 fields=np.asarray(fields, np.float32).copy()))
        for name, value in sim.object_displacements().items():
            self.max_disp[name] = max(self.max_disp.get(name, 0.), float(value))

    def snapshot(self):
        from h2_sharpa_skill_server import task_snapshot
        return task_snapshot(self.sim, self.server)

    def outcome(self, m):
        return dict(pour=self.outcome_pour, bottle=self.outcome_bottle, bulb=self.outcome_bulb)[self.task](m)

    def sonic_heading_deg(self):
        return None if self.sonic is None or self.sonic_heading is None else round(math.degrees(self.sonic_heading), 2)

    # The bulb-handover goal of the a14 collection QA (historical reference): the lamp lit, peak turns >= 0.30 (lit at 0.32), the robot standing
    # (pelvis up and above 0.6 m) and the fixed props (table, socket, power strip) moved < 5 mm; the bulb is movable.
    # The QA's 1 s final lit window is covered by the 3 s success hold that ends an episode.
    BULB = dict(min_turns=0.30, prop_tolerance_m=0.005, movable=('bulb',))

    def outcome_bulb(self, m):
        c = self.BULB
        thread = (m.get('screw') or {}).get('bulb_thread', {})
        bulb = np.asarray(m['objects']['bulb']['pose'], float)
        pelvis = np.asarray(m['root_pose_world'], float)
        contacts = m.get('hand_contacts', {})
        left = set(contacts.get('left', {}).get('bulb', {}))
        right = set(contacts.get('right', {}).get('bulb', {}))
        props = {k: v for k, v in self.max_disp.items() if k not in c['movable']}
        moved = {k: v for k, v in props.items() if v >= c['prop_tolerance_m']}
        max_turns = float(thread.get('max_turns') or 0.)
        checks = dict(lit=bool(thread.get('lit')), turns=max_turns >= c['min_turns'], standing=not m['fallen'],
                      props_unmoved=not moved)
        success = all(checks.values())
        return dict(success=success, success_no_2cm=success, checks=checks, lit=bool(thread.get('lit')),
                    engaged=bool(thread.get('engaged')), turns=round(float(thread.get('turns') or 0.), 4),
                    max_turns=round(max_turns, 4), left_on_bulb=sorted(left), right_on_bulb=sorted(right),
                    bulb_lift_mm=round(1000 * float(bulb[2] - self.bulb0[2]), 1),
                    bulb_to_socket_m=round(float(np.linalg.norm(bulb[:2] - self.socket0[:2])), 3),
                    walked_m=round(float(np.linalg.norm(pelvis[:2] - self.pelvis0[:2])), 3),
                    pelvis_to_socket_m=round(float(np.linalg.norm(pelvis[:2] - self.socket0[:2])), 3),
                    pelvis_z_m=round(float(pelvis[2]), 3), fallen=bool(m['fallen']),
                    max_prop_displacement_mm={k: round(1000 * v, 2) for k, v in props.items()}, props_moved=sorted(moved))

    # The bottle-cap goal of the task's trusted scorer (CaP-Dex-System-h2-sharpa robots/h2_sharpa_sim/evaluation/
    # bottle.py verify_cap_off, thresholds configs/evaluators/unscrew_bottle_cap.yaml, criteria cap_off_lifted_v4):
    # the thread released the cap, the cap is >= 2 cm above its unscrewed seat with >= 2 right-hand digits on it, the
    # bottle is in the left fist (thumb + >= 2 fingers) off the tabletop (bottom >= 2 cm above it, or the origin
    # >= 4 cm outside the top rectangle); plus, as for the pour, the robot standing and the fixed props (table) moved
    # < 5 mm over the episode (the collection QA tolerance of h2_unscrew_bottle_cap_r1).
    BOTTLE = dict(unscrewed_cap_height_m=0.159025, min_cap_above_mouth_m=0.02, min_cap_pads=2, min_fist_fingers=2,
                  table_top_z_m=1.18, min_bottle_lift_m=0.02, tabletop_xy_m=((-1.54, -0.402), (0.207, 0.468)),
                  min_bottle_edge_clear_m=0.04, prop_tolerance_m=0.005, movable=('bottle', 'cap'))

    def outcome_bottle(self, m):
        c = self.BOTTLE
        screw = (m.get('screw') or {}).get('cap_thread', {})
        bottle = np.asarray(m['objects']['bottle']['pose'], float)
        cap = np.asarray(m['objects']['cap']['pose'], float)
        height = float(self.Rotation.from_quat(bottle[3:7]).inv().apply(cap[:3] - bottle[:3])[2])
        above = height - c['unscrewed_cap_height_m']
        contacts = m.get('hand_contacts', {})
        right = set(contacts.get('right', {}).get('cap', {}))
        left = set(contacts.get('left', {}).get('bottle', {}))
        fingers = ('index', 'middle', 'ring', 'pinky')
        low, high = np.asarray(c['tabletop_xy_m'][0]), np.asarray(c['tabletop_xy_m'][1])
        outside = float(np.linalg.norm(np.maximum(np.maximum(low - bottle[:2], bottle[:2] - high), 0.)))
        bottle_off = bool(bottle[2] - c['table_top_z_m'] >= c['min_bottle_lift_m'] or outside >= c['min_bottle_edge_clear_m'])
        props = {k: v for k, v in self.max_disp.items() if k not in c['movable']}
        moved = {k: v for k, v in props.items() if v >= c['prop_tolerance_m']}
        checks = dict(cap_removed=bool(screw.get('removed')) and not bool(screw.get('engaged')),
                      cap_lifted=above >= c['min_cap_above_mouth_m'],
                      cap_held=sum(d in right for d in ('thumb', *fingers)) >= c['min_cap_pads'],
                      bottle_held='thumb' in left and sum(d in left for d in fingers) >= c['min_fist_fingers'],
                      bottle_lifted=bottle_off, standing=not m['fallen'], props_unmoved=not moved)
        success = all(checks.values())
        return dict(success=success, success_no_2cm=success, checks=checks, cap_above_mouth_mm=round(1000 * above, 1),
                    turns=screw.get('turns'), min_turns=screw.get('min_turns'), removed=bool(screw.get('removed')),
                    right_on_cap=sorted(right), left_on_bottle=sorted(left),
                    bottle_lift_mm=round(1000 * float(bottle[2] - self.bottle0[2]), 1), fallen=bool(m['fallen']),
                    max_prop_displacement_mm={k: round(1000 * v, 2) for k, v in props.items()}, props_moved=sorted(moved))

    def outcome_pour(self, m):
        """The collection QA of h2_pour_water_r1 (h2_sharpa_collect.PourWaterTask.evaluate) on a measured snapshot."""
        pour = m['pour'][self.liquid]
        pitcher = np.asarray(m['objects']['pitcher']['pose'], float)
        right = m.get('hand_contacts', {}).get('right', {})
        cup_ml, spill_ml = float(pour['volume_cup_ml']), float(pour['volume_spill_ml'])
        from_start = float(np.linalg.norm(pitcher[:2] - self.pitcher0[:2]))
        up = float(self.Rotation.from_quat(pitcher[3:7]).apply([0, 0, 1])[2])
        props = {k: v for k, v in self.max_disp.items() if k != 'pitcher'}
        moved = {k: v for k, v in props.items() if v >= .005}
        checks = dict(cup=cup_ml >= 150., spill=spill_ml <= 10., pitcher_back=from_start <= .02, pitcher_up=up >= .95,
                      released=not right.get('pitcher'), standing=not m['fallen'], props_unmoved=not moved)
        # The model comparison does not require the 2 cm put-back; every other check stays.
        # `success` (all checks) still ends the episode.
        no_2cm = all(v for k, v in checks.items() if k != 'pitcher_back')
        return dict(success=all(checks.values()), success_no_2cm=no_2cm, checks=checks, cup_ml=round(cup_ml, 1),
                    spill_ml=round(spill_ml, 2),
                    source_ml=round(float(pour['volume_source_ml']), 1), pitcher_from_start_mm=round(1000 * from_start, 1),
                    pitcher_up=round(up, 4), right_hand_on_pitcher=sorted(right.get('pitcher', {})),
                    fallen=bool(m['fallen']), max_prop_displacement_mm={k: round(1000 * v, 2) for k, v in props.items()},
                    props_moved=sorted(moved))

    def run(self, policy, cameras, video, views=('head', 'chest')):
        sim, args = self.sim, self.args
        budget_frames = int(round(args.budget_s * POLICY_HZ))
        exec_rows = int(getattr(args, 'exec_rows', None) or CHUNK)  # rows executed per query (--exec-rows, default 16)
        executed = np.zeros((0, 75), np.float32)
        chunk, chunk_start = None, 0
        fields = np.zeros((31, 5))
        fields[:, 2], fields[:, 3] = self.kp, self.kd
        steps_per_record, step = RECORD_EVERY, 0
        arms = [(side, self.server.arms[side].dds, at, payload) for side, at, payload in self.engage]
        success_since, end_reason, frame = None, 'budget', 0
        started = time.perf_counter()
        render_s = infer_s = 0.
        control = dict(mode=None, queries=0, control_rate_queries=0, steps=0, polynomial_steps=0, polynomial=None,
                       max_frame_row_error=0.)  # execution record (evaluation/control_rate.py)
        self.record(np.full((31, 5), np.nan), 'policy')
        while frame < budget_frames:
            # query at the chunk boundary
            t0 = time.perf_counter()
            images = cameras.render(self.frame(frame))
            t1 = time.perf_counter()
            past = np.zeros((CHUNK, 75), np.float32)
            valid = np.zeros(CHUNK, np.float32)
            if len(executed):
                rows = executed[-CHUNK:]
                past[-len(rows):], valid[-len(rows):] = rows, 1.
            elif getattr(args, 'first_history', 'zeros') == 'state':  # one valid row, the measured state75
                past[-1], valid[-1] = np.asarray(self.state78(), np.float32)[:75][self.state_to_action], 1.
            chunk, raw, dt_infer = policy.act({v: images[v] for v in views}, self.state78(), past, valid,
                                              seed=self.policy_seed * 1000 + frame)
            chunk = np.array(chunk, np.float32)
            if chunk.shape[0] < CHUNK or chunk.shape[1] != 75:
                raise ValueError(f'policy chunk {chunk.shape}, expected >= {CHUNK} rows of 75')
            chunk = chunk[:CHUNK]  # Psi0 predicts 30 rows; every model executes 16 before the next query
            chunk[:, self.constant_dims] = self.constant_values
            # control-rate execution (FLASH): the polynomial at every physics step (body + hand
            # targets; an engaged arm's dq = its time derivative); the 30 Hz rows stay the executed history. A reply
            # without a polynomial (every other model) runs the per-frame path below unchanged.
            poly = getattr(policy, 'last_polynomial', None)
            control['queries'] += 1
            if poly is not None:
                poly.check_rate(POLICY_HZ)
                control['control_rate_queries'] += 1
                control['polynomial'] = control['polynomial'] or poly.describe()
                rows_poly = poly.frame_rows(CHUNK)
                rows_poly[:, self.constant_dims] = self.constant_values
                control['max_frame_row_error'] = max(control['max_frame_row_error'],
                                                     float(np.abs(rows_poly - chunk).max()))
            render_s += t1 - t0
            infer_s += dt_infer
            chunk_start = frame
            if video is not None:
                tile = np.concatenate([images[v] for v in views], 1)
                for _ in range(exec_rows):
                    video.write(tile)
            m = self.snapshot()
            outcome = self.outcome(m)
            query = dict(frame=frame, time_s=round(sim.elapsed, 3), render_s=round(t1 - t0, 3), infer_s=round(dt_infer, 3))
            if self.task == 'pour':
                query.update(cup_ml=outcome['cup_ml'], spill_ml=outcome['spill_ml'],
                             pitcher_from_start_mm=outcome['pitcher_from_start_mm'], pitcher_up=outcome['pitcher_up'])
            elif self.task == 'bottle':
                query.update({k: outcome[k] for k in ('cap_above_mouth_mm', 'turns', 'removed', 'right_on_cap',
                                                       'left_on_bottle', 'bottle_lift_mm')})
            else:
                query.update({k: outcome[k] for k in ('lit', 'engaged', 'turns', 'max_turns', 'left_on_bulb',
                                                       'right_on_bulb', 'bulb_lift_mm', 'bulb_to_socket_m', 'walked_m',
                                                       'pelvis_to_socket_m', 'pelvis_z_m')}, support=self.supported(),
                             anchor=self.anchor_pose(), anchor_velocity=np.round(self.anchor_velocity, 3).tolist()
                             if self.odometry is not None or self.sonic is not None else None,
                             sonic_heading_deg=self.sonic_heading_deg())
            query.update(success_now=outcome['success'], success_no_2cm_now=outcome['success_no_2cm'],
                         failed_now=[k for k, v in outcome['checks'].items() if not v],
                         payload=self.lifted, chunk=np.round(chunk, 4).tolist())
            self.queries.append(query)
            if m['fallen']:
                end_reason = 'fallen'
                break
            if outcome['success']:
                success_since = sim.elapsed if success_since is None else success_since
                if sim.elapsed - success_since >= SUSTAIN_S:
                    end_reason = 'success_held'
                    break
            else:
                success_since = None
            # execute the chunk
            for k in range(exec_rows):
                row, nxt = chunk[k], chunk[min(k + 1, CHUNK - 1)]
                frame_end = (chunk_start + k + 1) / POLICY_HZ
                if poly is None:
                    hands = row[31:][self.hands_to_sim]
                    sim.set_hand_target(hands)
                self.anchor_row(np.vstack([executed, row[None]]))
                while sim.elapsed < frame_end - 1e-9:
                    if poly is None:
                        u = min(max(sim.elapsed * POLICY_HZ - (chunk_start + k), 0.), 1.)
                        target = row[:31] + u * (nxt[:31] - row[:31])
                    else:  # the polynomial at this step's time from the query frame (row k at k / POLICY_HZ)
                        value, velocity = poly.at(sim.elapsed - chunk_start / POLICY_HZ)
                        value[self.constant_dims], velocity[self.constant_dims] = self.constant_values, 0.
                        target = value[:31]
                        sim.set_hand_target(value[31:][self.hands_to_sim].astype(np.float32))
                        control['polynomial_steps'] += 1
                    control['steps'] += 1
                    fields[:, 0] = target
                    fields[:, 1] = 0.
                    fields[:, 4] = 0.
                    for side, dds, at, payload in arms:
                        if sim.elapsed >= at:
                            if step % steps_per_record == 0:
                                self.ff_tau[side] = self.arm_tau(side, payload)
                            fields[dds, 1] = (nxt[dds] - row[dds]) * POLICY_HZ if poly is None else velocity[dds]
                            fields[dds, 4] = self.ff_tau[side]
                    self.anchor_step(sim.dt)
                    if self.sonic_active():
                        if step % 10 == 0 or self.sonic_targets is None:  # 20 ms ticks; the first at the support's end
                            self.sonic_tick(chunk, chunk_start, np.vstack([executed, row[None]]))
                        fields[:15, 0], fields[:15, 1], fields[:15, 4] = self.sonic_targets[:15], 0., 0.
                    sim.step(fields, support=self.supported())
                    step += 1
                    if step % steps_per_record == 0:
                        self.record(fields, 'policy')
                executed = np.vstack([executed, row[None]])[-64:]
                frame += 1
        final = self.snapshot()
        outcome = self.outcome(final)
        wall = time.perf_counter() - started
        control['mode'] = ('control_rate' if control['control_rate_queries'] == control['queries'] > 0 else
                           'frame_rate' if control['control_rate_queries'] == 0 else 'mixed')
        return dict(outcome=outcome, end_reason=end_reason, sim_time_s=round(sim.elapsed, 3), policy_frames=frame,
                    execution=control['mode'], execution_detail=control,
                    queries=len(self.queries), wall_s=round(wall, 1), render_s=round(render_s, 1),
                    infer_s=round(infer_s, 1), first_success_s=next((q['time_s'] for q in self.queries if q['success_now']), None),
                    **(dict(max_cup_ml=max((q['cup_ml'] for q in self.queries), default=0.)) if self.task == 'pour' else
                       dict(max_cap_above_mouth_mm=max((q['cap_above_mouth_mm'] for q in self.queries), default=None),
                            cap_ever_removed=any(q['removed'] for q in self.queries),
                            max_bottle_lift_mm=max((q['bottle_lift_mm'] for q in self.queries), default=None))
                       if self.task == 'bottle' else
                       dict(ever_lit=any(q['lit'] for q in self.queries), ever_engaged=any(q['engaged'] for q in self.queries),
                            max_turns=max((q['max_turns'] for q in self.queries), default=0.),
                            max_bulb_lift_mm=max((q['bulb_lift_mm'] for q in self.queries), default=None),
                            max_walked_m=max((q['walked_m'] for q in self.queries), default=None),
                            min_pelvis_to_socket_m=min((q['pelvis_to_socket_m'] for q in self.queries), default=None))))

    def save(self):
        sim, r = self.sim, self.records
        from h2_sonic_sharpa_sim import state_layout
        fields = np.asarray([x['fields'] for x in r], np.float32)
        np.savez_compressed(self.ep / 'session/combined_states.npz',
                            time=np.asarray([x['time'] for x in r]), q=np.asarray([x['q'] for x in r]),
                            qd=np.asarray([x['qd'] for x in r]), support=np.asarray([x['support'] for x in r], bool),
                            support_anchor=np.asarray([x['anchor'] for x in r], float),
                            body_q=np.asarray([x['body_q'] for x in r]), body_labels=np.asarray(sim.body_labels),
                            hand_target=np.asarray([x['hand_target'] for x in r]),
                            manipulation_stage=np.asarray([x['stage'] for x in r]),
                            screw_state_json=np.asarray([x['screw'] for x in r]), pour_state_json=np.asarray([x['pour'] for x in r]),
                            lowcmd_received=fields, lowcmd_applied=fields,
                            lowcmd_field_names=np.asarray(['q_rad', 'dq_rad_s', 'kp_nm_per_rad', 'kd_nm_s_per_rad', 'tau_nm']),
                            skill_status_json=np.full(len(r), '{}'), **state_layout(sim))
        with (self.ep / 'policy_queries.jsonl').open('w') as handle:
            for q in self.queries:
                handle.write(json.dumps(q) + '\n')


def render_demo(ep: Path, gpu: int) -> dict:
    """Offline demo of the recorded episode with the shared renderer (splat profile, H.264 yuv420p faststart)."""
    videos = ep / 'videos'
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), HB_OVRTX_CUDA_GPUS='0', PYTHONPATH=str(ROOT / 'src'))
    command = [sys.executable, str(ROOT / 'evaluation/runners/h2_sonic_sharpa_render.py'), '--output', str(ep / 'session'),
               '--photoreal', '--products-dir', str(videos), '--cameras', 'third_person,head,chest', '--fps', '30',
               '--resolution', '640', '480', '--rollout', str(videos / 'rollout.mp4'),
               '--robot-variant', 'bare']  # the robot the policy's live views showed (render_photoreal's default)
    started = time.perf_counter()
    with (ep / 'render.log').open('w') as log:
        code = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
    for leftover in videos.glob('*_render.usdc'):
        leftover.unlink()  # 200 MB derived replay stage
    return dict(exit_code=code, seconds=round(time.perf_counter() - started, 1),
                rollout=str((videos / 'rollout.mp4').relative_to(ep)) if (videos / 'rollout.mp4').exists() else None)


def summarize(out: Path, mode: str, total: int) -> dict:
    rows = [json.loads(line) for line in (out / 'results.jsonl').read_text().splitlines()] if (out / 'results.jsonl').exists() else []
    done = [r for r in rows if r.get('status') == 'done']
    ok = [r for r in done if r['outcome']['success']]
    ok2 = [r for r in done if all(v for k, v in r['outcome']['checks'].items() if k != 'pitcher_back')]
    checks = {}
    for r in done:
        for k, v in r['outcome']['checks'].items():
            checks[k] = checks.get(k, 0) + int(bool(v))
    summary = dict(mode=mode, target_episodes=total, finished=len(done), errors=len(rows) - len(done),
                   successes_no_2cm=len(ok2), success_rate_no_2cm=round(len(ok2) / len(done), 4) if done else None,
                   successful_episodes_no_2cm=[r['episode'] for r in ok2],
                   successes=len(ok), success_rate=round(len(ok) / len(done), 4) if done else None,
                   check_pass_counts=checks,
                   mean_cup_ml=round(float(np.mean([r['outcome']['cup_ml'] for r in done])), 1)
                   if done and 'cup_ml' in done[0]['outcome'] else None,
                   successful_episodes=[r['episode'] for r in ok], updated=datetime.now().isoformat(timespec='seconds'))
    write_json(out / 'summary.json', summary)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--task', choices=tuple(TASKS), default='pour')
    p.add_argument('--mode', choices=('fixed', 'random', 'replay', 'train'), required=True,
                   help='replay (with --policy expert): the episode indices are LeRobot training episodes, each run on '
                        'its own recorded layout with its recorded actions (executor parity); train (with a policy, '
                        '2026-11-15): the policy in closed loop on the layouts of those training episodes')
    p.add_argument('--policy', choices=POLICY_NAMES, default='imagewam')
    p.add_argument('--episodes', type=int, default=50, help='end of the episode index range (exclusive)')
    p.add_argument('--gpu', type=int, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--budget-s', type=float, help='policy budget (default: the task budget, pour 36 s, bottle cap 60 s)')
    p.add_argument('--engage-s', type=float, default=ENGAGE_S,
                   help='pour: time the right arm gets the feed-forward (default: the expert takeover; 0 = from the start)')
    p.add_argument('--start', type=int, default=0, help='first episode index')
    p.add_argument('--assist', choices=('sonic', 'anchor', 'none'), default='sonic',
                   help='walking task (bulb) after the 3.08 s support (the robot must be able to walk, '
                        'not fall at once): sonic = synchronous Python SONIC tracks the policy\'s body targets (legs + '
                        'waist executed, no support); anchor = the torso band stays on and moves with the leg odometry; '
                        'none = free robot on PD (2026-11-13 batches)')
    p.add_argument('--no-demo', action='store_true', help='skip the offline demo render')
    p.add_argument('--stats', type=Path, help='action q01/q99 for the constant-dim pinning (default: the task stats)')
    p.add_argument('--exec-rows', type=int, default=CHUNK,
                   help=f'rows of each predicted chunk executed before the next query (1-{CHUNK}; default {CHUNK})')
    p.add_argument('--checkpoint', type=Path,
                   help='FM-DiT / DP / ACT: checkpoint directory (model.pt, config.json) instead of the default '
                        'BASELINE_RUNS/<model task>/<policy>/checkpoints/final')
    p.add_argument('--adapter-option', action='append', default=[], metavar='KEY=VALUE',
                   help='extra adapter config entry (JSON value), e.g. inference_steps=16 for GR00T; repeatable')
    p.add_argument('--first-history', choices=('zeros', 'state'), default='zeros',
                   help='history at the first query: zeros (default; no valid row, as before 2026-11-28) or state '
                        '(one valid row, the measured state75; for policies that read the executed rows)')
    args = p.parse_args()
    if not 1 <= args.exec_rows <= CHUNK:
        raise SystemExit(f'--exec-rows must be 1-{CHUNK}')
    task = TASKS[args.task]
    args.budget_s = task['budget_s'] if args.budget_s is None else args.budget_s
    args.stats = task['stats'] if args.stats is None else args.stats
    expert = args.policy == 'expert'
    if expert != (args.mode == 'replay'):
        raise SystemExit('--policy expert goes with --mode replay, and --mode replay with --policy expert')
    os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'  # --gpu is the nvidia-smi index (children inherit it)
    # A conda environment's libglvnd points __EGL_VENDOR_LIBRARY_DIRS at
    # its own vendor files (Mesa only): the NVIDIA EGL and Vulkan drivers then fail to initialize and OVRTX finds no
    # GPU ("No device could be created"). The renderer children inherit this environment.
    vendor_dirs = os.environ.get('__EGL_VENDOR_LIBRARY_DIRS')
    if vendor_dirs and not any('nvidia' in p.name for d in vendor_dirs.split(':') for p in Path(d).glob('*.json')):
        os.environ.pop('__EGL_VENDOR_LIBRARY_DIRS')
        print(f'[eval] notice: __EGL_VENDOR_LIBRARY_DIRS={vendor_dirs} has no NVIDIA EGL vendor; unset for the '
              f'renderer', flush=True)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if args.checkpoint is not None and args.policy not in BASELINES:
        raise SystemExit(f'--checkpoint applies to the baselines {sorted(BASELINES)} only')
    spec = policy_spec(args.policy, args.task, args.checkpoint)
    if args.adapter_option:
        if 'config' not in spec:
            raise SystemExit(f'{args.policy} has no adapter config for --adapter-option')
        extra = {}
        for item in args.adapter_option:
            key, _, value = item.partition('=')
            extra[key] = json.loads(value)
        spec['config'] = dict(spec['config'], **extra)
    for key in ('python', 'path', 'adapter'):
        if key in spec and not Path(spec[key]).exists():
            raise SystemExit(f'{args.policy}: {key} {spec[key]} is missing')
    write_json(out / 'run.json', dict(task=task['id'], mode=args.mode, policy=args.policy, policy_label=spec['label'],
                                      policy_checkpoint=spec['checkpoint'], episodes=args.episodes, gpu=args.gpu,
                                      budget_s=args.budget_s, engage_s=args.engage_s,
                                      engage=[list(e) for e in task.get('engage', [('right', args.engage_s)])],
                                      config=str(Path(task['config']).relative_to(ROOT)), profile=task['profile'],
                                      checkpoint=str(spec['path']), start=args.start,
                                      views=list(spec.get('views', ('head', 'chest'))), support_s=task.get('support_s'),
                                      assist=args.assist if task.get('support_s') else None,
                                      stats=str(args.stats), random_seed_base=RANDOM_SEED_BASE, frequency_hz=FREQUENCY,
                                      policy_hz=POLICY_HZ, chunk=CHUNK, exec_rows=args.exec_rows,
                                      adapter_options=args.adapter_option, first_history=args.first_history, started=datetime.now().isoformat(timespec='seconds'),
                                      command=' '.join(sys.argv)))
    gains, names = expert_gains(task['data']), dataset_names(task['data'])
    wait_for_real_robot()
    policy = ExpertReplay(task['data']) if expert else PolicyClient(out / 'policy', args.gpu, args.stats, spec)
    print(f'[eval] policy loaded in {policy.info["load_s"]} s on GPU {args.gpu}: {policy.info["checkpoint"]}', flush=True)
    run_json = json.loads((out / 'run.json').read_text())  # the adapter's execution (FLASH: control_rate by default)
    write_json(out / 'run.json', dict(run_json, execution=policy.info.get('execution', 'frame_rate')))
    from humanoid_newton.rendering.episode_render import VideoWriter
    from h2_sharpa_live_cameras import LiveCameraProcess
    os.environ.update(CUDA_VISIBLE_DEVICES=str(args.gpu), HB_OVRTX_CUDA_GPUS='0')
    try:
        for index in range(args.start, args.episodes):
            ep = out / f'episode_{index:03d}'
            if (ep / 'result.json').exists():
                continue
            wait_for_real_robot()
            ep.mkdir(parents=True, exist_ok=True)
            print(f'[eval] {args.mode} episode {index + 1}/{args.episodes} ...', flush=True)
            row = dict(episode=index, mode=args.mode, first_history=args.first_history, started=datetime.now().isoformat(timespec='seconds'))
            cameras = video = None
            try:
                episode = Episode(ep, args.mode, index, args, gains, names)
                row.update(policy_seed=episode.policy_seed,
                           layout_seed=RANDOM_SEED_BASE + index if args.mode == 'random' else None)
                if args.mode == 'train':
                    row.update(train_source=str(replay_source(task['data'], index).relative_to(ROOT)),
                               config_differences=episode.config_differences)
                    if episode.config_differences:
                        print(f'[eval] notice: the config changed since the collection; layout rebased, differences '
                              f'{[d["path"] for d in episode.config_differences]}', flush=True)
                if expert:
                    policy.start(index)
                    row.update(replay_source=str(replay_source(task['data'], index).relative_to(ROOT)),
                               config_differences=episode.config_differences)
                    if episode.config_differences:
                        print(f'[eval] notice: the config changed since the collection; layout rebased, differences '
                              f'{[d["path"] for d in episode.config_differences]}', flush=True)
                t0 = time.perf_counter()
                # CombinedSimulation(device='cpu') empties CUDA_VISIBLE_DEVICES in this process; the spawned
                # renderer must see its card.
                os.environ.update(CUDA_VISIBLE_DEVICES=str(args.gpu), HB_OVRTX_CUDA_GPUS='0')
                views = tuple(spec.get('views', ('head', 'chest')))
                cameras = NullCameras() if expert else LiveCameraProcess(
                    ep / 'live', dict(experiment=episode.experiment, first=episode.first_frame(), views=views))
                row['renderer_start_s'] = round(time.perf_counter() - t0, 1)
                video = None if expert else VideoWriter(ep / 'policy_view.mp4', (640 * len(views), 480), POLICY_HZ)
                try:
                    row.update(episode.run(policy, cameras, video, views))
                finally:
                    episode.close()
                episode.save()
                row['status'] = 'done'
            except Exception as error:  # noqa: BLE001 - recorded; the batch goes on
                import traceback
                row.update(status='error', error=f'{type(error).__name__}: {error}', traceback=traceback.format_exc())
            finally:
                if video is not None:
                    video.close()
                if cameras is not None:
                    cameras.close()
                for leftover in (ep / 'live').glob('live_stage/*_render.usdc'):
                    leftover.unlink()
            write_json(ep / 'result.json', row)
            with (out / 'results.jsonl').open('a') as handle:
                handle.write(json.dumps(row, default=str) + '\n')
            s = summarize(out, args.mode, args.episodes)
            if row.get('status') == 'done':
                o = row['outcome']
                facts = (f"cup {o['cup_ml']} mL spill {o['spill_ml']} pitcher {o['pitcher_from_start_mm']} mm "
                         f"up {o['pitcher_up']}" if args.task == 'pour' else
                         f"cap {o['cap_above_mouth_mm']} mm above the mouth, turns {o['turns']}, removed {o['removed']}, "
                         f"bottle lift {o['bottle_lift_mm']} mm" if args.task == 'bottle' else
                         f"lit {o['lit']} max turns {o['max_turns']} engaged {o['engaged']}, bulb lift "
                         f"{row.get('max_bulb_lift_mm')} mm max, walked {row.get('max_walked_m')} m max, pelvis "
                         f"{o['pelvis_z_m']} m, left {o['left_on_bulb']}")
                print(f"[eval] episode {index}: {'SUCCESS' if o['success'] else 'fail'} "
                      f"(no-2cm {'SUCCESS' if o['success_no_2cm'] else 'fail'}, {row['end_reason']}, "
                      f"{row['sim_time_s']} s) {facts} failed {[k for k, v in o['checks'].items() if not v]} | "
                      f"wall {row['wall_s']} s | so far {s['successes']}/{s['finished']} "
                      f"(no-2cm {s['successes_no_2cm']}/{s['finished']})", flush=True)
            else:
                print(f"[eval] episode {index}: ERROR {row.get('error')}", flush=True)
    finally:
        policy.close()
    s = summarize(out, args.mode, args.episodes)
    print(f"[eval] DONE {args.policy} {args.mode}: success {s['successes']}/{s['finished']} = {s['success_rate']}, "
          f"no-2cm {s['successes_no_2cm']}/{s['finished']} = {s['success_rate_no_2cm']}", flush=True)
    # Demos after every rollout (the offline render takes 5-20 min per episode on a shared GPU; the rates come first).
    if not args.no_demo:
        pending = [out / f'episode_{i:03d}' for i in range(args.start, args.episodes)
                   if (out / f'episode_{i:03d}/session/combined_states.npz').exists()
                   and not (out / f'episode_{i:03d}/demo.json').exists()]
        for k, ep in enumerate(pending):
            wait_for_real_robot()
            videos = ep / 'videos'
            if videos.exists():  # an interrupted render leaves partial products; render_photoreal preserves them
                for partial in videos.iterdir():
                    partial.unlink()
            demo = render_demo(ep, args.gpu)
            write_json(ep / 'demo.json', demo)
            print(f"[eval] demo {k + 1}/{len(pending)} {ep.name}: exit {demo['exit_code']} {demo['seconds']} s "
                  f"-> {demo['rollout']}", flush=True)
        print(f'[eval] demos DONE {args.mode}', flush=True)


if __name__ == '__main__':
    main()
