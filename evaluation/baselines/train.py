"""Train an FM-DiT, DP (DDPM-DiT), ACT, FLASH, ODE-MLP or ODE-DiT baseline on a task's LeRobot v2.1 expert dataset.

    <baselines env>/bin/python -I evaluation/baselines/train.py --policy fm_dit --contract h2_sharpa \\
        --dataset data/h2_pour_water/h2_pour_water_r1/lerobot --out <run dir> --steps 60000

The recipe is DextraVerse's shared IL recipe (configs/algorithm/il/train.yaml; runners/train_dex_flow_matching.py):
AdamW (lr 1e-4, betas 0.95/0.999, weight decay 1e-6), cosine decay (here after a 500-step linear warm-up, as
Diffusion Policy), whole-policy EMA (Diffusion Policy's warm-up schedule, max decay 0.9999) whose weights are the
saved checkpoint, batch 64, one observation frame and 16-row chunks. Added for the humanoid views: frames resized
to 168x224 (the 480x640 aspect). bf16 autocast on CUDA.

FM-DiT (FLASH) (--policy fm_dit_flash, evaluation/baselines/fm_dit_flash.py) is FLASH-Policy's own FM-DiT:
fm_dit.yaml's networks and the FLASH recipe below (FM_DIT_FLASH_TRAINING), on the plain 16-row chunks of every baseline;
it requires the in-training MSE as FLASH does. `--policy fm_dit` (DextraVerse's) is unchanged.

FLASH (--policy flash, evaluation/baselines/flash.py) keeps its upstream recipe (FLASH-Policy f47e490,
default_train.yaml + flash.yaml) where the defaults differ: seed 42 (upstream's; the protocol keeps each model's
official seed), ResNet18 from scratch with GroupNorm trained at the full learning rate (--backbone-weights none,
--backbone-lr-scale 1), diffusers' cosine schedule with a 500-step warm-up, Diffusion Policy's EMAModel decay as
upstream counts it, and its own items (FlashChunkDataset: the polynomial targets at the sampling stride, the executed
history; at an episode's first frame, the frame-0 row replicated as upstream: first_history 'frame0',
its sources and the G1 start token computed here from the dataset and recorded in the checkpoint's config; an
--init-from continuation keeps its parent's first_history - 'zero' without the key - and reuses a 'frame0' parent's
row, unless --flash first_history=... is given, which its continuation record notes: flash_run_settings).
--flash KEY=VALUE changes a FLASH setting (flash.FLASH_DEFAULTS: stride, n_history, ...). Its augmentation
stream is seeded from the training seed, as every model's (ChunkDataset aug_seed; logged as AUG_SEED=<seed>).

ODE-MLP / ODE-DiT (--policy ode_mlp / ode_dit, policies.ODEPolicy) keep their G1 port's choices
(policies.POLICY_DEFAULTS): 16-row chunks, the ODE head in FP32, their own normalization bounds (q01 / q99 of the
training rows, the DFX6 hands fixed at [0, 1]: stats q01 / q99 / unit_dims), the body part = the contract's first
action group, the encoder from scratch at the full learning rate, seed 42 (ODE Policy's default_train.yaml, whose
optimizer, schedule and EMA are the recipe above). Their items carry the row before t and the rows' validity
(ChunkDataset lead 1).

Data augmentation (docs/augmentation.md, evaluation/augmentation), the
same for every model of the benchmark, is on by default (--augmentation on): per training item one augmentation call
on the cached 168x224 frames of all cameras (colour shared, geometry / light patches / white balance per camera, one
of the 15 effects boosted 1.5 x) and the per-sample joint bias (+-2 deg) + noise (0.25 deg, clipped 3 sigma) on the
body joint angles of the raw state (G1 29, H2 31), before the policy's normalizers; actions untouched. The native
random shift is off (--shift 0; a shift with the augmentation on is refused). Before the first step a preflight reads training items
through the augmented and the plain path and checks the state width (G1 44 / H2 78, no velocity), that only the body
joints move and by at most 2.75 deg, that the action rows (and FLASH's history) are bit-identical, that the images
change, and that the offline-check items are deterministic; it is stored in run.json (--preflight-only stops after it).
--augmentation off is an explicit exception, recorded in run.json and the checkpoints. The ResNet18
starts from torchvision's ImageNet-1k weights (--backbone-weights IMAGENET1K_V1, downloaded once to the torch hub
cache) and is fine-tuned at 0.1 x the learning rate (--backbone-lr-scale, the DETR practice) with its BatchNorm
frozen; --backbone-weights none trains it from scratch (DextraVerse's GroupNorm encoder for FM-DiT and DP).

In-training MSE: --inloop-cache <dir> (the cache that training/train.py writes) evaluates the saved (EMA) weights every HB_INLOOP_EVERY (250)
steps on the protocol's cached episodes (inloop.py) into <out>/logs/inloop-mse.jsonl. FLASH refuses to train without
it unless --allow-no-inloop (an exception to the protocol, recorded in run.json); so do the ODE policies.

Writes into --out: run.json (arguments), train_log.jsonl, checkpoints/step-NNNNNN/ at the save points (runtime.py
format, every small model: 6 checkpoints spread evenly over the run's steps, each rounded to the
in-training MSE's 250-step grid, the last one at the end; save_points()), checkpoints/final -> the last one, and
train_state.pt (optimizer, schedule, EMA, step) that
--resume continues from (an interrupted run: the same schedule, not a continuation). --stop-at TOTAL ends the run early
at that total step (a fixed-step early stop): one extra checkpoint and train_state.pt there,
stopped.json instead of complete.json; the learning-rate curve and the other save points stay those of --steps, so a
later --resume without --stop-at continues the same run. Each save also measures the EMA
policy offline on fixed frames (held-out episodes with --val-episodes, else training frames): normalized-action MSE
overall and per action group.

Protocol and reproducibility: the batch, steps
(long tasks x2), warm-up, workers and seed default to the protocol recipe of the policy (PROTOCOL_RECIPES); another
value, --save-every, a dataset not at 30 Hz or training without the in-training MSE (now required for every model) is
refused unless --protocol-exception / --allow-no-inloop records the decision; uncommitted changes under
evaluation/ are refused unless --allow-dirty-tree. The order is EpochSampler's (epoch e: default_rng([seed, 1, e])),
each item augmented with default_rng([aug_seed, draw]) (its position in the run's stream), so worker count and an
interruption change nothing: train_state.pt keeps the torch / CUDA / numpy / python random states and --resume
continues bit-exactly. config.json and each protocol.json record the task, the dataset id (--dataset-id REPO@COMMIT
or inferred from <name>-<commit>/data), the save points, the environment (Python, torch, torchvision, numpy, Pillow,
CUDA, cuDNN, GPU, driver), the sha256 of the augmentation code and of the in-training MSE code, and the deviations.

Continuation: --init-from <run>/checkpoints/step-NNNNNN into a new --out loads that run's weights only (raw policy
and EMA from its train_state.pt when written at that step, else the saved EMA weights for both), then trains --steps
more steps with a fresh AdamW and schedule: peak --lr = 0.3 x the original peak (a peak equal to or above it is
refused without --continuation-exception; the long FM-DiT continuations to the scaled step
count use the from-scratch peak and warm-up), --warmup = 5 % of --steps, then the policy's cosine. Same policy configuration, data, augmentation and seed
(checked). Checkpoints are named by the total step (e.g. a 12000-step run continued 2000 steps saves step-014000);
train_log, in-training MSE and the EMA decay also count the total steps; config.json training.continuation records
the source checkpoint (path, step, model.pt sha256, code commit) and the continuation's learning rate.
with --continuation-exception a g1_sonic_dfx6 run (measured hands) may be continued as g1_sonic_cmd
(the commanded hands; same state, cameras and 76 values): the weights are loaded, then the state and action normalizers
are re-fit on this run's data (its config.json stats). A source checkpoint written by the collaborator's own
--init-from runs (028df1bb format: training.init_from.step) counts that parent step into the total.

Experimental switches (without them nothing above changes, bit for bit):
- --norm range (every policy; normalization.py): hands normalized by their physical range (G1 INSPIRE [0, 1]; H2 Sharpa the
  registered URDF's joint limits, by name), hand and gravity values with a training span below 0.02 held at their
  training value (input and output; FLASH's history and the ODE start through the same normalizer), the normalized
  state clipped to +-5; body joints and the SONIC token keep the native bounds. Recorded as policy.extra.norm (the
  bounds and the constants) and in protocol.json; the deployment applies it from the checkpoint. The table of constant
  values and the clipped fraction are printed (event normalization) and stored in training.normalization. Each save's offline
  check also reports the MSE in raw units (raw_mse*: normalizer-independent, comparable with default-normalizer runs; the in-training
  MSE of inloop.py is computed on the physical predictions and already logs mse_raw / nmse over the data std).
- --encoder act (FLASH, ODE-MLP, ODE-DiT): ACT's image encoder (policies.ENCODER_ACT): one ResNet18 per camera from
  torchvision IMAGENET1K_V1 with frozen BatchNorm, ImageNet mean / std on the [0, 1] image, the backbone at 0.1 x the
  learning rate (--backbone-lr-scale overrides, recorded). Recorded as policy.extra.encoder; the weights file and its
  sha256 in training.encoder and protocol.json.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import json
import math
import os
import platform
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

from baselines.data import (CONTRACTS, ChunkDataset, FlashChunkDataset, LeRobotDataset,  # noqa: E402
                            augmentation_module, first_history_layout, first_history_start, frame_cache, load_lowdim,
                            parse_episodes, statistics, unit_range_dims)
from baselines.flash import FLASH_DEFAULTS, FLASH_POLICY_FIELDS  # noqa: E402
from baselines.fm_dit_flash import FM_DIT_FLASH_POLICY_FIELDS, UPSTREAM as FM_DIT_FLASH_UPSTREAM  # noqa: E402
from baselines.policies import (ENCODER_ACT, ENCODER_POLICIES, ODE_POLICIES, ODE_EXTENDED, POLICIES, POLICY_DEFAULTS,  # noqa: E402
                                PolicyConfig, build_policy)
from baselines.runtime import save_checkpoint  # noqa: E402

DEFAULTS = dict(lr=1e-4, betas=(0.95, 0.999), weight_decay=1e-6, warmup=500, ema=0.9999, batch_size=64,
                horizon=16, backbone_weights='IMAGENET1K_V1', backbone_lr_scale=0.1, seed=0, amp=True)
# FLASH-Policy f47e490 default_train.yaml / flash.yaml where they differ from DEFAULTS
FLASH_TRAINING = dict(seed=42, backbone_weights=None, backbone_lr_scale=1.0, schedule='diffusers_cosine',
                      ema_schedule='diffusion_policy_emamodel')
# FM-DiT (FLASH) (fm_dit_flash.py): FLASH-Policy's FM-DiT trains with the same default_train.yaml
FM_DIT_FLASH_TRAINING = dict(FLASH_TRAINING)
# The protocol's recipe (the baselines train exactly it; any
# other value is refused unless --protocol-exception records the decision): the global batch (1 GPU), the
# steps of a training from scratch (long tasks x LONG_TASKS), the warm-up and the DataLoader workers. FM-DiT and DP
# have no registered recipe (the collaborator's; FM-DiT is superseded by FM-DiT (FLASH)): only the batch is checked for them.
PROTOCOL_RECIPES = {
    'act': dict(batch_size=512, steps=4000, warmup=200, workers=32),
    'flash': dict(batch_size=512, steps=12000, warmup=500, workers=40),
    'fm_dit_flash': dict(batch_size=512, steps=12000, warmup=500, workers=32),
    'ode_mlp': dict(batch_size=512, steps=5000, warmup=500, workers=32),
    'ode_dit': dict(batch_size=512, steps=5000, warmup=500, workers=32),
    'fm_dit': dict(batch_size=512),
    'dp': dict(batch_size=512),
}
LONG_TASKS = {'c6': 2}  # protocol.yaml interface.long_task_step_factor (A14 is not doubled)
DATASET_FPS = 30  # every dataset, training and evaluation


def training_defaults(policy: str) -> dict:
    """DEFAULTS with the policy's own: FLASH_TRAINING (flash), FM_DIT_FLASH_TRAINING (fm_dit_flash),
    policies.POLICY_DEFAULTS (the ODE policies)."""
    # FM-DiT: seed 42 for every training (one seed per model, kept on every training;
    # FM-DiT uses 42 as fm_dit_flash / FLASH; its published seed-0 folders stay as recorded)
    own = {'flash': FLASH_TRAINING, 'fm_dit_flash': FM_DIT_FLASH_TRAINING, 'fm_dit': dict(seed=42)}.get(policy, {})
    return dict(DEFAULTS, **own, **POLICY_DEFAULTS.get(policy, {}))


def policy_default(policy: str, key: str):
    """The training default of `key` for `policy`."""
    return training_defaults(policy)[key]


FIRST_HISTORY_KEYS = ('first_history', 'first_history_state', 'first_history_value')


def first_history_of(flash: dict | None) -> dict:
    """The episode-start settings of a FLASH config (flash.py): a checkpoint without them (an older one)
    is 'zero'."""
    flash = flash or {}
    return dict(first_history=flash.get('first_history', 'zero'), first_history_state=flash.get('first_history_state'),
                first_history_value=flash.get('first_history_value'))


def flash_run_settings(given: dict, parent: dict | None, frame0_row):
    """(FLASH settings of this run, first_history record of a continuation or None).

    FLASH_DEFAULTS + `given` (--flash KEY=VALUE). first_history: a training from scratch defaults to
    'frame0'; a continuation (`parent` = the --init-from checkpoint's policy.extra.flash) to the parent's ('zero' when
    it has no key), a 'frame0' parent's first_history_state / first_history_value reused as they are (not recomputed).
    Only an explicit --flash first_history=... sets another value; the record says so (changed, note). frame0_row():
    (state, value) from this run's data, for a 'frame0' run that has none (from scratch, or switched explicitly)."""
    settings = dict(FLASH_DEFAULTS, **given)
    record = inherited = None
    if parent is not None:
        inherited = first_history_of(parent)
        if 'first_history' not in given or given['first_history'] == inherited['first_history']:
            settings.update({k: v for k, v in inherited.items() if k not in given})
        record = dict(parent=inherited['first_history'], this=settings['first_history'],
                      source=('--flash first_history (explicit)' if 'first_history' in given else
                              'inherited from the --init-from checkpoint'))
    recomputed = False
    if settings['first_history'] == 'frame0' and settings['first_history_state'] is None:
        state, value = frame0_row()
        settings.update(first_history_state=state, first_history_value=value)
        recomputed = True
    if record is not None:
        changed = first_history_of(settings) != inherited
        record.update(changed=changed, recomputed_from_this_data=recomputed)
        if changed:
            record['note'] = (f"the episode-start history differs from the parent's ({inherited['first_history']} -> "
                              f"{settings['first_history']}{', frame-0 row computed on this run' if recomputed else ''}"
                              "), set explicitly with --flash; the parent was trained with its own")
    return settings, record


def _comparable_policy(policy: dict, drop_first_history: bool) -> dict:
    """A policy configuration with FLASH's episode-start settings normalized (absent = 'zero') or left out."""
    if policy.get('policy') != 'flash':
        return policy
    flash = dict((policy.get('extra') or {}).get('flash') or {})
    normalized = first_history_of(flash)
    for key in FIRST_HISTORY_KEYS:
        flash.pop(key, None)
    if not drop_first_history:
        flash.update(normalized)
    return dict(policy, extra=dict(policy.get('extra') or {}, flash=flash))


def same_policy_config(saved: dict, current: dict, ignore_first_history: bool = False) -> bool:
    """A saved policy configuration matches the current one; a field added to PolicyConfig after the save (absent
    from it) matches when the current value is that field's default (e.g. the ode_* fields for an older FM-DiT run).
    FLASH's first_history settings compare normalized (a config without them is 'zero'); a continuation ignores them
    (ignore_first_history: an explicit change is in its continuation record, flash_run_settings)."""
    from dataclasses import MISSING, fields
    saved = _comparable_policy(saved, ignore_first_history)
    current = _comparable_policy(current, ignore_first_history)
    defaults = {f.name: f.default for f in fields(PolicyConfig) if f.default is not MISSING}
    return all(saved[k] == v if k in saved else (k in defaults and defaults[k] == v) for k, v in current.items()) \
        and set(saved) <= set(current)


def git_commit():
    """The code's commit: git HEAD, or outside a checkout (a tree copied file by file, e.g. onto a cluster without
    access to the repository) the commit in <repo>/HB_CODE_COMMIT that the copier wrote and checked."""
    try:
        return subprocess.run(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:  # noqa: BLE001 - outside a checkout
        import re
        try:
            m = re.search(r'\b[0-9a-f]{7,40}\b', (REPO / 'HB_CODE_COMMIT').read_text())
        except OSError:
            return None
        return m.group(0) if m else None


def git_dirty():
    """The uncommitted changes of the code a run trains with (evaluation/), [] when clean, None outside a checkout:
    the recorded code_commit is that code only when the tree is clean."""
    try:
        out = subprocess.run(['git', '-C', str(REPO), 'status', '--porcelain', '--', 'evaluation'],
                             capture_output=True, text=True, check=True).stdout
    except Exception:  # noqa: BLE001 - outside a checkout
        return None
    return [line[3:] for line in out.splitlines() if line.strip()]


def file_sha256(path):
    import hashlib
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return None


def environment(device):
    """The versions that change the numerics (REPRODUCIBILITY.md principle 5): Python, torch, torchvision, numpy,
    Pillow (the JPEG effect of the augmentation), CUDA, cuDNN, the GPU and its driver."""
    import platform
    import torch
    env = dict(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
               cuda=torch.version.cuda,
               cudnn=torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None)
    for name, module in (('torchvision', 'torchvision'), ('pillow', 'PIL')):
        try:
            env[name] = __import__(module).__version__
        except Exception:  # noqa: BLE001
            env[name] = None
    if device.type == 'cuda':
        env['gpu'] = torch.cuda.get_device_name(device)
        try:
            env['driver'] = subprocess.run(['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader',
                                            '-i', str(device.index or 0)], capture_output=True, text=True,
                                           timeout=20).stdout.strip() or None
        except Exception:  # noqa: BLE001
            env['driver'] = None
    return env


class EpochSampler:
    """The training order: epoch e is the permutation
    numpy default_rng([seed, 1, e]) of the items, cut to whole batches (drop_last); each item comes with its draw
    number (its position in the whole run's stream, e * batches_per_epoch * batch + j), which seeds its augmentation
    (ChunkDataset: default_rng([aug_seed, draw])). Order and augmentations are thus a function of the seed and the
    step only (not of the worker count or of an interruption): start_step skips the batches already trained."""

    def __init__(self, n, batch_size, seed, start_step=0):
        self.n, self.batch, self.seed = int(n), int(batch_size), int(seed)
        self.per_epoch = self.n // self.batch
        if self.per_epoch < 1:
            raise SystemExit(f'{n} training items: fewer than one batch of {batch_size}')
        self.epoch, self.offset = divmod(int(start_step), self.per_epoch)

    def __len__(self):
        return (self.per_epoch - self.offset) * self.batch

    def __iter__(self):
        perm = np.random.default_rng([self.seed, 1, self.epoch]).permutation(self.n)
        base = self.epoch * self.per_epoch * self.batch
        start = self.offset * self.batch
        self.epoch, self.offset = self.epoch + 1, 0
        for j in range(start, self.per_epoch * self.batch):
            yield int(perm[j]), base + j


def rng_state():
    import random
    import torch
    return dict(torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                numpy=np.random.get_state(), python=random.getstate())


def set_rng_state(state):
    import random
    import torch
    torch.set_rng_state(state['torch'])
    if state.get('cuda') is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state['cuda'])
    np.random.set_state(state['numpy'])
    random.setstate(state['python'])


def parse_hw(text):
    h, w = text.lower().split('x')
    return int(h), int(w)


def random_shift(images, pad):
    """DrQ random shift: replicate-pad by `pad` pixels and crop back at a random offset per sample.
    images (B, N, 3, H, W) float."""
    import torch
    import torch.nn.functional as F
    if pad <= 0:
        return images
    B, N, C, H, W = images.shape
    x = F.pad(images.reshape(B * N, C, H, W), (pad,) * 4, mode='replicate')
    oy = torch.randint(0, 2 * pad + 1, (B * N,), device=images.device)
    ox = torch.randint(0, 2 * pad + 1, (B * N,), device=images.device)
    rows = (oy[:, None] + torch.arange(H, device=images.device)[None])[:, None, :, None].expand(-1, C, -1, W + 2 * pad)
    x = x.gather(2, rows)
    cols = (ox[:, None] + torch.arange(W, device=images.device)[None])[:, None, None, :].expand(-1, C, H, -1)
    return x.gather(3, cols).reshape(B, N, C, H, W)


class EMA:
    """Diffusion Policy's EMAModel schedule: decay = min(max_decay, 1 - (1 + step) ** -0.75), parameters averaged,
    buffers (normalizers) copied. schedule 'diffusion_policy_emamodel' counts the steps as upstream's EMAModel does
    (decay 0 for the first two updates, then 1 - (step - 1) ** -0.75; FLASH)."""

    def __init__(self, model, max_decay, schedule='hb'):
        self.model = copy.deepcopy(model).eval().requires_grad_(False)
        self.max_decay = float(max_decay)
        self.schedule = schedule

    def decay(self, step):
        if self.schedule == 'diffusion_policy_emamodel':
            return 0.0 if step <= 2 else min(self.max_decay, max(0.0, 1 - (step - 1) ** -0.75))
        return 0.0 if step <= 0 else min(self.max_decay, max(0.0, 1 - (1 + step) ** -0.75))

    def update(self, model, step):
        import torch
        decay = self.decay(step)
        with torch.no_grad():
            for e, p in zip(self.model.parameters(), model.parameters()):
                e.mul_(decay).add_(p.detach(), alpha=1 - decay)
            for e, b in zip(self.model.buffers(), model.buffers()):
                e.copy_(b)
        return decay


def preflight(train_set, eval_set, contract, samples=64, seed=0) -> dict:
    """Training items of `train_set` (augmented unless its body_dims is 0) against the same frames read without
    augmentation, and two reads of the offline-check items; raises on any violation of docs/augmentation.md.
    Items are (images, state, *labels): every label (action rows; FLASH's polynomial rows and history) must be
    bit-identical to the plain read."""
    import torch
    plain = train_set.plain()  # the same frames without augmentation
    picks = np.random.default_rng(seed).choice(len(plain), size=min(samples, len(plain)), replace=False)
    nb, sd = train_set.body_dims, contract.state_dim
    limit = augmentation_module().max_body_offset_rad() * (1 + 1e-5)
    images_changed = body_moved = 0
    worst = 0.0
    for k in picks:
        (im, st, *lab), (im0, st0, *lab0) = train_set[int(k)], plain[int(k)]
        if st.shape != (sd,) or st0.shape != (sd,) or [x.shape for x in lab] != [x.shape for x in lab0]:
            raise SystemExit(f'preflight: state {tuple(st.shape)} / labels {[tuple(x.shape) for x in lab]}, '
                             f'expected ({sd},)')
        if not all(torch.equal(a, b) for a, b in zip(lab, lab0)):
            raise SystemExit('preflight: an action label differs from the recorded data')
        if not torch.equal(st[nb:], st0[nb:]):
            raise SystemExit(f'preflight: a state value past the {nb} body joints changed')
        delta = (st[:nb].double() - st0[:nb].double()).abs()
        if nb:
            worst = max(worst, float(delta.max()))
            if worst > limit:
                raise SystemExit(f'preflight: a body joint moved {math.degrees(worst):.3f} deg (> 2.75)')
            body_moved += int((delta > 0).sum())
        images_changed += int(not torch.equal(im, im0))
    n = len(picks)
    moved = body_moved / max(1, n * nb)
    if nb and (images_changed < 0.9 * n or moved < 0.95):
        raise SystemExit(f'preflight: augmentation inactive ({images_changed}/{n} images changed, {moved:.3f} of the '
                         'body joint values moved)')
    if not nb and (images_changed or worst):
        raise SystemExit('preflight: items changed with the augmentation off')
    eval_picks = np.random.default_rng(seed + 1).choice(len(eval_set), size=min(8, len(eval_set)), replace=False)
    for k in eval_picks:
        a, b = eval_set[int(k)], eval_set[int(k)]
        if eval_set.body_dims or not all(torch.equal(x, y) for x, y in zip(a, b)):
            raise SystemExit('preflight: the offline-check items are not deterministic')
    return dict(samples=n, state_dim=sd, body_dims=nb, images_changed=images_changed,
                body_values_moved=round(moved, 4),
                max_body_offset_deg=round(math.degrees(worst), 4), actions_bit_identical=True,
                non_body_state_bit_identical=True, eval_items_deterministic=len(eval_picks))


def offline_eval(policy, dataset, samples, device, groups, raw_units=False):
    """Normalized-action MSE of policy.predict on fixed dataset items (seeded), overall and per action group. FLASH:
    its 30 Hz output rows against the recorded rows from the anchor (rows past the episode's end left out). A policy
    with lead rows (ODE) starts from the recorded row before the frame (its BOS at an episode's first frame), as from
    the executed row in closed loop, and is scored on the valid rows. raw_units (--norm range): also the MSE of the
    physical rows (raw_mse*), which does not depend on the normalizer."""
    import torch
    policy.eval()
    errs, masks, raw_errs = [], [], []
    generator = torch.Generator(device=device)
    generator.manual_seed(0)
    lead = int(getattr(policy, 'lead_rows', 0))
    for start in range(0, len(samples), 32):
        batch = [dataset[int(k)] for k in samples[start:start + 32]]
        images = torch.stack([b[0] for b in batch]).to(device).permute(0, 1, 4, 2, 3).float().div_(255.)
        state = torch.stack([b[1] for b in batch]).to(device)
        if policy.name == 'flash':
            hist = torch.stack([b[3] for b in batch]).to(device)
            has = torch.stack([b[4] for b in batch]).to(device)
            target = torch.stack([b[5] for b in batch]).to(device)
            valid = torch.stack([b[6] for b in batch]).numpy()
            pred, _ = policy.predict(images, state, hist, has, generator=generator)
            raw = policy.action_norm.normalize(pred.float())
        elif lead:
            rows = torch.stack([b[2] for b in batch]).to(device)
            row_valid = torch.stack([b[3] for b in batch])
            previous, target = rows[:, lead - 1], rows[:, lead:]
            valid = (row_valid[:, lead:] > 0).numpy()
            pred, raw = policy.predict(images, state, generator=generator, previous=previous,
                                       has_previous=(row_valid[:, lead - 1] > 0).to(device))
        else:
            target = torch.stack([b[2] for b in batch]).to(device)
            valid = np.ones(target.shape[:2], bool)
            pred, raw = policy.predict(images, state, generator=generator)
        errs.append((raw.float() - policy.action_norm.normalize(target)).pow(2).cpu().numpy())
        masks.append(valid)
        if raw_units:
            raw_errs.append((pred.double() - target.double()).pow(2).cpu().numpy())
    err, mask = np.concatenate(errs), np.concatenate(masks)  # (S, horizon, action_dim), (S, horizon)
    rows = err[mask]
    out = dict(mse=float(rows.mean()), mse_row0=float(err[:, 0][mask[:, 0]].mean()))
    offset = 0
    for column, start, end in groups:
        out[f'mse_{column.split(".")[-1]}'] = float(rows[:, offset:offset + end - start].mean())
        offset += end - start
    if raw_units:
        rerr = np.concatenate(raw_errs)
        rrows = rerr[mask]
        out.update(raw_mse=float(rrows.mean()), raw_mse_row0=float(rerr[:, 0][mask[:, 0]].mean()))
        offset = 0
        for column, start, end in groups:
            out[f'raw_mse_{column.split(".")[-1]}'] = float(rrows[:, offset:offset + end - start].mean())
            offset += end - start
    return out


SAVE_COUNT = 6  # small models keep 6 checkpoints per training, spread evenly over its steps
SAVE_GRID = 250  # the in-training MSE's interval: every save point has its nMSE


def save_points(steps: int, every=None) -> list:
    """The run's own steps (1..steps) at which it saves: k * steps / 6 for k = 1..6 rounded to the 250-step grid
    (the last one is always `steps`); with `every` (a recorded deviation) every multiple of it and the end."""
    if every:
        return sorted({*range(every, steps + 1, every), steps})
    if steps < SAVE_COUNT * SAVE_GRID:
        return sorted({max(1, round(k * steps / SAVE_COUNT)) for k in range(1, SAVE_COUNT + 1)})
    return sorted({min(steps, max(SAVE_GRID, SAVE_GRID * round(k * steps / SAVE_COUNT / SAVE_GRID)))
                   for k in range(1, SAVE_COUNT)} | {steps})


def init_continuation(args, policy, ema, pcfg, contract, cameras, hw, augmentation, train_episodes, out, stats):
    """--init-from: load only the weights of a finished run's checkpoint
    into the freshly built policy (and EMA) before training; the optimizer and the schedule start new. The run it
    continues must have the same policy configuration, contract, cameras, image size, augmentation and training
    episodes, and the continuation's peak learning rate must be below the original one (REPRODUCIBILITY.md: a
    continuation never reuses the original peak) unless --continuation-exception records the decision
    (long FM-DiT continuations use the from-scratch peak). Returns (record for config.training.continuation, original steps)."""
    import torch
    from baselines.runtime import sha256 as file_sha256
    src = args.init_from.expanduser().resolve()
    if not (src / 'model.pt').is_file() or not (src / 'config.json').is_file():
        raise SystemExit(f'--init-from {src}: not a checkpoint folder (model.pt, config.json)')
    if src.parent.parent == out:
        raise SystemExit('--init-from: give the continuation its own --out (the original run stays as it is)')
    before = json.loads((src / 'config.json').read_text())
    problems = []
    if not same_policy_config(before['policy'], pcfg.to_dict(), ignore_first_history=True):
        problems.append('policy configuration')  # FLASH first_history: recorded by flash_run_settings
    hands_switch = False  # a measured-hand G1 run continued on the commanded hands
    if before['contract'] != contract.to_dict(cameras):
        saved_c, want_c = before['contract'], contract.to_dict(cameras)
        same_io = all(saved_c.get(k) == want_c.get(k) for k in ('robot', 'cameras', 'state', 'state_dim', 'action_dim',
                                                                 'action_space', 'body_dims'))
        if (saved_c.get('name'), want_c['name']) == ('g1_sonic_dfx6', 'g1_sonic_cmd') and same_io                 and args.continuation_exception:
            hands_switch = True
        else:
            problems.append('contract / cameras')
    if list(before['image_hw']) != list(hw):
        problems.append('image size')
    if (before['training'].get('augmentation') or {}) != augmentation \
            or before['training'].get('shift_px') != args.shift:
        problems.append('augmentation')
    if list(before['dataset']['train_episodes']) != list(train_episodes):
        problems.append('training episodes')
    if problems:
        raise SystemExit(f'--init-from {src}: the run differs in {", ".join(problems)}; a continuation trains the '
                         'same model on the same data')
    original_lr = float(before['training']['lr'])
    if not args.lr < original_lr and not args.continuation_exception:
        raise SystemExit(f'--init-from: --lr {args.lr} must be below the original peak {original_lr} (the protocol: '
                         f'0.3 x, i.e. {0.3 * original_lr:g})')
    step0 = int(before['step'])
    parent = (before['training'].get('init_from') or {}) if not before['training'].get('continuation') else {}
    if isinstance(parent, dict) and parent.get('step') is not None:
        # a checkpoint of the collaborator's own --init-from runs (028df1bb format): its 'step' counts that run only
        step0 += int(parent['step'])
    state_file = src.parent.parent / 'train_state.pt'
    saved = torch.load(state_file, map_location='cpu', weights_only=False) if state_file.is_file() else None
    total_saved = None  # the total step train_state.pt was written at (its 'step' counts the run's own steps)
    if saved is not None:
        c = (saved['config'].get('training') or {}).get('continuation') or {}
        total_saved = int(c.get('init_step', 0)) + int(saved['step'])
    if saved is not None and total_saved == step0:
        policy.load_state_dict(saved['policy'], strict=True)
        if ema is not None:
            if saved.get('ema') is None:
                raise SystemExit(f'--init-from: {state_file} has no EMA weights')
            ema.model.load_state_dict(saved['ema'], strict=True)
        weights = f'raw policy and EMA from {state_file} (written at step {step0})'
    else:
        payload = torch.load(src / 'model.pt', map_location='cpu', weights_only=True)
        policy.load_state_dict(payload['state_dict'], strict=True)
        if ema is not None:
            ema.model.load_state_dict(payload['state_dict'], strict=True)
        weights = (f'the saved {before.get("weights", "ema")} weights of {src.name} for the policy and its EMA '
                   f'(no train_state.pt written at step {step0})')
    if hands_switch:  # the action normalizer follows this run's (commanded-hand) data, as its config.json stats
        policy.fit_normalizers(stats)
        if ema is not None:
            ema.model.fit_normalizers(stats)
    policy.to(next(policy.parameters()).device)
    record = dict(init_from=str(src), init_step=step0, init_weights=weights, init_model_sha256=file_sha256(src / 'model.pt'),
                  init_code_commit=before.get('code_commit'), original_peak_lr=original_lr, peak_lr=args.lr,
                  peak_lr_factor=round(args.lr / original_lr, 6), warmup_steps=args.warmup,
                  warmup_ratio=round(args.warmup / max(1, args.steps), 6), more_steps=args.steps,
                  total_steps=step0 + args.steps, optimizer='fresh AdamW (same groups, betas, weight decay)',
                  schedule='fresh: warm-up then the policy\'s cosine over the continuation steps',
                  ema_decay_steps='total steps (the EMA keeps averaging as in the original run)',
                  init_contract=before['contract'].get('name'),
                  hands_switch=('measured -> commanded hands; state and action normalizers '
                                're-fit on the data of this run') if hands_switch else None)
    print(json.dumps(dict(event='continuation', **record)), flush=True)
    return record, step0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--policy', choices=sorted(POLICIES), required=True)
    p.add_argument('--dataset', type=Path, required=True, help='LeRobot v2.1 dataset directory')
    p.add_argument('--contract', choices=sorted(CONTRACTS), required=True)
    p.add_argument('--cameras', help='comma-separated cameras (default: the contract\'s)')
    p.add_argument('--episodes', help="episodes to use, e.g. '0:100' (default: all)")
    p.add_argument('--val-episodes', type=int, default=0, help='hold out the last N of them for the offline check')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--steps', type=int, default=None,
                   help="training steps (default: the protocol recipe's, long tasks x2; with --init-from 2000)")
    p.add_argument('--batch-size', type=int, default=None, help="batch (default: the protocol recipe's, 512)")
    p.add_argument('--grad-accum', type=int, default=1, metavar='K',
                   help='gradient accumulation: each step sums the gradients of K micro-batches of '
                        '--batch-size / K (one optimizer, schedule and EMA step per K), so the global batch stays '
                        '--batch-size on a GPU that holds only the micro-batch; the items and their augmentation draws '
                        'are those of the unaccumulated run (the sampler orders by the global batch). Exact for models '
                        'without batch statistics (ACT: frozen BatchNorm). Recorded as the layout\'s accumulation')
    p.add_argument('--dataset-id', metavar='REPO@COMMIT',
                   help='the HF dataset and revision the --dataset directory holds (recorded; default: inferred from '
                        'a directory named <name>-<commit>/data)')
    p.add_argument('--allow-dirty-tree', action='store_true',
                   help='train with uncommitted changes under evaluation/ (recorded; otherwise refused)')
    p.add_argument('--lr', type=float, default=None,
                   help=f"peak learning rate (default {DEFAULTS['lr']}; with --init-from 0.3 x the original peak)")
    p.add_argument('--weight-decay', type=float, default=DEFAULTS['weight_decay'])
    p.add_argument('--warmup', type=int, default=None,
                   help=f"warm-up steps (default {DEFAULTS['warmup']}; with --init-from 5 %% of --steps)")
    p.add_argument('--ema', type=float, default=DEFAULTS['ema'], help='max EMA decay; 0 saves the raw weights')
    p.add_argument('--horizon', type=int, default=None,
                   help="action rows per chunk (default: the policy's; 16; FLASH: --flash rows)")
    p.add_argument('--image-size', default='168x224', help='HxW of the policy images')
    p.add_argument('--augmentation', choices=['on', 'off'], default='on',
                   help='training data augmentation (default on; docs/augmentation.md) or off '
                        '(an explicit exception, recorded in run.json)')
    p.add_argument('--shift', type=int, default=0,
                   help='native random-shift augmentation in pixels (default 0: off; only with --augmentation off)')
    p.add_argument('--preflight-only', action='store_true', help='run the data preflight, write run.json and stop')
    p.add_argument('--backbone-weights', default=None,
                   help="torchvision weights the ResNet18 starts from (default IMAGENET1K_V1; FLASH, ODE: none); "
                        "'none': from scratch")
    p.add_argument('--backbone-lr-scale', type=float, default=None,
                   help='learning rate of the image backbone relative to --lr (default 0.1; FLASH, ODE: 1)')
    p.add_argument('--norm', choices=['default', 'range'], default='default',
                   help='normalization: default (unchanged) or range (experimental, normalization.py: hands by physical '
                        'range, near-constant hand / gravity values held constant, state clipped to +-5)')
    p.add_argument('--encoder', choices=['native', 'act'], default='native',
                   help="image encoder of FLASH / ODE: native (default, unchanged) or act (experimental: ACT's "
                        'ResNet18, IMAGENET1K_V1, frozen BatchNorm, ImageNet mean / std, backbone lr x 0.1)')
    p.add_argument('--ode-recipe', choices=['base', 'extended'], default='base',
                   help='ODE-MLP recipe: base (default, unchanged) or extended (policies.ODE_EXTENDED: ODE Policy '
                        'a17ef60 - the state in the condition not the field, the hands in the ODE state, field scale '
                        '0.05, body-only dropout 0.3, start perturbation); needs --norm range')
    p.add_argument('--ode', action='append', default=[], metavar='KEY=VALUE',
                   help='extended ODE recipe setting (JSON value), e.g. perturb_std=0.05; repeatable (policies.ODE_EXTENDED)')
    p.add_argument('--model', action='append', default=[], metavar='KEY=VALUE',
                   help='override a PolicyConfig field (JSON value), e.g. num_layers=6; repeatable')
    p.add_argument('--flash', action='append', default=[], metavar='KEY=VALUE',
                   help='FLASH setting (JSON value), e.g. stride=2; repeatable (flash.FLASH_DEFAULTS)')
    p.add_argument('--cache-dir', type=Path, default=Path('~/hb_models/baselines/cache'))
    p.add_argument('--workers', type=int, default=None,
                   help='DataLoader workers (and frame-cache decoders); the augmentation costs ~17 ms of one CPU '
                        "core per item, so 8 workers feed only ~6 steps/s at batch 64 (default: the protocol "
                        "recipe's)")
    p.add_argument('--prefetch', type=int, default=2, help='batches prefetched per worker')
    p.add_argument('--save-every', type=int, default=None,
                   help="save every N steps instead of the protocol's 6 even save points; a "
                        'deviation: needs --protocol-exception')
    p.add_argument('--log-every', type=int, default=100)
    p.add_argument('--eval-samples', type=int, default=256)
    p.add_argument('--seed', type=int, default=None,
                   help='training seed (default: the model\'s one fixed seed: ACT, DP 0; FM-DiT, FM-DiT (FLASH), FLASH, ODE 42; '
                        'another value needs --protocol-exception)')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--no-amp', action='store_true')
    p.add_argument('--resume', action='store_true', help='continue from <out>/train_state.pt')
    p.add_argument('--stop-at', type=int, metavar='TOTAL_STEP',
                   help='end the run at this TOTAL step (original + continuation steps): save a '
                        'checkpoint and train_state.pt there and write stopped.json. The learning-rate curve and the '
                        "other save points stay those of --steps (an early stop at a fixed step, not a shorter "
                        'schedule); the run can be resumed later with the same arguments')
    p.add_argument('--init-from', type=Path, metavar='CHECKPOINT',
                   help='continuation of a finished run (weights only): its '
                        'checkpoint folder <run>/checkpoints/step-NNNNNN. Loads the raw policy and '
                        'its EMA from <run>/train_state.pt when that was written at the same step (else the saved '
                        'EMA weights for both); a fresh AdamW and schedule run --steps MORE steps with peak --lr '
                        '(the protocol: 0.3 x the original peak) and --warmup (5 %% of --steps). Checkpoints, logs, '
                        'the in-training MSE and the EMA decay count the total steps (original + continuation). '
                        'Use a new --out.')
    p.add_argument('--protocol-exception', metavar='TEXT', action='append', default=[],
                   help="a setting other than the protocol's (e.g. --save-every): a decision, recorded "
                        'verbatim in run.json and config.json (repeatable)')
    p.add_argument('--continuation-exception', metavar='TEXT',
                   help='--init-from with a peak learning rate, warm-up or step count other than the protocol\'s '
                        '(0.3 x, 5 %%, 2000 or, long tasks, 4000 steps): a decision, recorded verbatim')
    p.add_argument('--task', help='task key: sets the long-task step factor and is recorded in run.json')
    p.add_argument('--inloop-cache', type=Path, help='in-training MSE with the code of training/common: a cache written '
                                                     'by training/common/mse_cache.py (training/train.py makes it)')
    p.add_argument('--allow-no-inloop', action='store_true',
                   help='train without the in-training MSE (every model needs it; an exception '
                        'to the protocol, recorded)')
    args = p.parse_args()
    recipe = PROTOCOL_RECIPES.get(args.policy, {})
    factor = LONG_TASKS.get(args.task, 1)
    given = dict(warmup=args.warmup, seed=args.seed)
    args.batch_size = recipe.get('batch_size', DEFAULTS['batch_size']) if args.batch_size is None else args.batch_size
    args.workers = recipe.get('workers', 32) if args.workers is None else args.workers
    if args.steps is None:
        args.steps = (2000 * factor if args.init_from else
                      recipe['steps'] * factor if 'steps' in recipe else 60000)
    if args.warmup is None and not args.init_from and 'warmup' in recipe:
        args.warmup = recipe['warmup']
    want_seed = training_defaults(args.policy)['seed']
    deviations = [f'{k} {v} (protocol {w})' for k, v, w in (
        ('batch_size', args.batch_size, recipe.get('batch_size')),
        ('steps', args.steps, None if args.init_from or 'steps' not in recipe else recipe['steps'] * factor),
        ('warmup', given['warmup'], None if args.init_from else recipe.get('warmup')),
        ('workers', args.workers, recipe.get('workers')),
        ('seed', given['seed'], want_seed)) if w is not None and v is not None and v != w]
    if args.save_every:
        deviations.append(f'save_every {args.save_every} (protocol: 6 even save points)')
    if deviations and not args.protocol_exception:
        raise SystemExit(f"{args.policy}: {', '.join(deviations)} differ from the protocol; "
                         "pass --protocol-exception with the reason")
    continuation_protocol = None
    if args.init_from:  # continuation
        original_lr = float(json.loads((args.init_from.expanduser() / 'config.json').read_text())['training']['lr'])
        want = dict(lr=0.3 * original_lr, warmup=round(0.05 * args.steps), steps=(2000, 4000))
        args.lr = want['lr'] if args.lr is None else args.lr
        args.warmup = want['warmup'] if args.warmup is None else args.warmup
        off = [f'{k} {v}' for k, v, ok in (('lr', args.lr, math.isclose(args.lr, want['lr'], rel_tol=1e-6)),
                                           ('warmup', args.warmup, args.warmup == want['warmup']),
                                           ('steps', args.steps, args.steps in want['steps'])) if not ok]
        if off and not args.continuation_exception:
            raise SystemExit(f"--init-from: {', '.join(off)} differ from the protocol's continuation (lr "
                             f"{want['lr']:g} = 0.3 x {original_lr:g}, warm-up {want['warmup']} = 5 % of --steps, "
                             '2000 steps, long tasks 4000); pass --continuation-exception with the reason')
        continuation_protocol = dict(peak_lr_factor=0.3, warmup_ratio=0.05, steps=list(want['steps']),
                                     deviations=off, exception=args.continuation_exception)
    elif args.continuation_exception:
        raise SystemExit('--continuation-exception goes with --init-from')
    args.lr = DEFAULTS['lr'] if args.lr is None else args.lr
    args.warmup = DEFAULTS['warmup'] if args.warmup is None else args.warmup

    flash = args.policy == 'flash'
    ode = args.policy in ODE_POLICIES
    fm2 = args.policy == 'fm_dit_flash'
    defaults = training_defaults(args.policy)
    horizon = defaults['horizon'] if args.horizon is None else args.horizon
    lead = int(getattr(POLICIES[args.policy], 'lead_rows', 0))  # FlashPolicy has none (no lead rows)
    seed = defaults['seed'] if args.seed is None else args.seed
    backbone_weights = defaults['backbone_weights'] if args.backbone_weights is None else args.backbone_weights
    backbone_lr_scale = defaults['backbone_lr_scale'] if args.backbone_lr_scale is None else args.backbone_lr_scale
    encoder_act = args.encoder == 'act'
    if encoder_act:  # experimental: ACT's encoder for FLASH / ODE (policies.ENCODER_ACT)
        if args.policy not in ENCODER_POLICIES:
            raise SystemExit(f'--encoder act applies to {", ".join(ENCODER_POLICIES)} (ACT, FM-DiT and DP use it '
                             'already)')
        if args.backbone_weights is not None and args.backbone_weights != ENCODER_ACT['backbone_weights']:
            raise SystemExit(f"--encoder act starts from {ENCODER_ACT['backbone_weights']}; drop --backbone-weights")
        backbone_weights = ENCODER_ACT['backbone_weights']
        if args.backbone_lr_scale is None:
            backbone_lr_scale = ENCODER_ACT['backbone_lr_scale']
    if not args.inloop_cache and not args.allow_no_inloop:
        raise SystemExit(f'{args.policy}: the protocol requires the in-training MSE for every model (--inloop-cache), '
                         'or --allow-no-inloop as a recorded exception')
    dirty = git_dirty()
    if dirty and not args.allow_dirty_tree:
        raise SystemExit(f'uncommitted changes under evaluation/ ({", ".join(dirty[:5])}): the recorded code_commit '
                         'would not be the code trained; commit them or pass --allow-dirty-tree (recorded)')

    out = args.out.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    contract = CONTRACTS[args.contract]
    aug = augmentation_module()
    aug.check_state_layout(contract.robot, contract.state_dim, [column for column, _, _ in contract.state])
    use_aug = args.augmentation == 'on'
    if use_aug and args.shift:
        raise SystemExit('--shift is the native random shift, which the augmentation turns off '
                         '(docs/augmentation.md); use it only with --augmentation off')
    if contract.body_dims != aug.BODY_JOINTS[contract.robot]:
        raise SystemExit(f'contract {contract.name}: body_dims {contract.body_dims}, the spec perturbs '
                         f'{aug.BODY_JOINTS[contract.robot]} body joints')
    augmentation = (aug.describe(contract.robot, contract.body_dims) if use_aug else
                    dict(exception='--augmentation off (not the default)'))
    cameras = tuple(args.cameras.split(',')) if args.cameras else contract.cameras
    hw = parse_hw(args.image_size)
    dataset = LeRobotDataset(args.dataset)
    dataset.check_contract(contract, cameras)
    if dataset.fps != DATASET_FPS and not args.protocol_exception:
        raise SystemExit(f'{dataset.root}: {dataset.fps} Hz; every dataset, training and evaluation is {DATASET_FPS} '
                         "Hz; pass --protocol-exception with the reason")
    dataset_id = args.dataset_id
    if dataset_id is None:
        import re
        root = Path(dataset.root)
        m = re.fullmatch(r'(.+)-([0-9a-f]{7,40})', (root.parent if root.name == 'data' else root).name)
        dataset_id = f'{m.group(1)}@{m.group(2)} (inferred from the directory name)' if m else None
    if dataset_id is None:
        raise SystemExit(f'{dataset.root}: give --dataset-id REPO@COMMIT (the HF dataset and revision it holds)')
    episodes = parse_episodes(args.episodes, dataset.lengths)
    if not 0 <= args.val_episodes < len(episodes):
        raise SystemExit('--val-episodes must leave training episodes')
    lowdim = load_lowdim(dataset, contract, episodes)
    if len(lowdim['tasks']) != 1:
        raise SystemExit(f"the baselines take no language: one task per dataset, found {lowdim['tasks']}")
    n_train = len(episodes) - args.val_episodes
    train_pos, val_pos = list(range(n_train)), list(range(n_train, len(episodes)))
    train_rows = np.concatenate([np.arange(s, s + n) for s, n in
                                 zip(lowdim['starts'][:n_train], lowdim['lengths'][:n_train])])
    stats = statistics(lowdim, train_rows, quantiles=ode)
    if ode:  # the G1 port's normalization: the DFX6 values fixed at [0, 1]
        for key, dims in unit_range_dims(contract).items():
            stats[key]['unit_dims'] = dims
    frames = frame_cache(dataset, lowdim, cameras, hw, args.cache_dir, workers=args.workers)

    overrides = {k: json.loads(v) for k, v in (item.split('=', 1) for item in args.model)}
    base = dict(policy=args.policy, n_cameras=len(cameras), state_dim=contract.state_dim,
                action_dim=contract.action_dim, horizon=horizon)
    if ode:  # the body part integrated as the ODE state: the contract's first action group (G1 token 64, H2 body 31)
        _, first, last = contract.action[0]
        overrides.setdefault('ode_body_dim', last - first)
    first_history_record = None
    if flash:
        def frame0_row():
            # the episode-start history row (flash.py): its sources in the state, and the median
            # frame-0 value of what no observation measures (the G1 token) over the training episodes
            try:
                layout = first_history_layout(contract, dataset.info['features'])
            except ValueError as error:
                raise SystemExit(f'FLASH first_history frame0: {error}')
            return layout, first_history_start(lowdim, layout, train_pos)

        parent_flash = None
        if args.init_from:  # a continuation keeps its parent's episode start unless --flash first_history says so
            parent_cfg = json.loads((args.init_from.expanduser() / 'config.json').read_text())['policy']
            parent_flash = (parent_cfg.get('extra') or {}).get('flash') or {}
        settings, first_history_record = flash_run_settings(
            {k: json.loads(v) for k, v in (i.split('=', 1) for i in args.flash)}, parent_flash, frame0_row)
        if args.horizon is not None and args.horizon != settings['rows']:
            raise SystemExit('FLASH: the output rows are --flash rows=N, not --horizon')
        base.update(FLASH_POLICY_FIELDS, horizon=int(settings['rows']), extra=dict(flash=settings))
    elif args.flash:
        raise SystemExit('--flash applies to --policy flash only')
    if fm2:
        base.update(FM_DIT_FLASH_POLICY_FIELDS)
    norm_record = None
    if args.norm == 'range':  # experimental (normalization.py): the bounds and constants of this run's training rows
        from baselines import normalization
        spec = normalization.build_spec(contract, dataset.info['features'], stats,
                                  dict(state=lowdim['state'][train_rows], action=lowdim['action'][train_rows]),
                                  bounds='quantile' if ode else 'minmax')
        norm_record = normalization.report(spec, rows=dict(state=lowdim['state'][train_rows]),
                                     ranges={k: (stats[k]['min'], stats[k]['max']) for k in ('state', 'action')})
        print(json.dumps(dict(event='normalization', **norm_record)), flush=True)
        base['extra'] = dict(base.get('extra') or {}, norm=spec)
    if args.ode_recipe == 'extended':  # ODE Policy's latest recipe (policies.ODE_EXTENDED), recorded as extra.ode
        if args.policy != 'ode_mlp' or args.norm != 'range':
            raise SystemExit('--ode-recipe extended applies to --policy ode_mlp with --norm range')
        ode_spec = dict(ODE_EXTENDED, **{k: json.loads(v) for k, v in (i.split('=', 1) for i in args.ode)})
        unknown = set(ode_spec) - set(ODE_EXTENDED)
        if unknown:
            raise SystemExit(f'--ode: unknown settings {sorted(unknown)} (policies.ODE_EXTENDED)')
        base['extra'] = dict(base.get('extra') or {}, ode=ode_spec)
        print(json.dumps(dict(event='ode_recipe', **ode_spec)), flush=True)
    elif args.ode:
        raise SystemExit('--ode applies to --ode-recipe extended only')
    if encoder_act:
        base.update(backbone_norm=ENCODER_ACT['backbone_norm'])
        base['extra'] = dict(base.get('extra') or {}, encoder={k: v for k, v in ENCODER_ACT.items()
                                                               if k != 'backbone_lr_scale'})
    weights = None if str(backbone_weights).lower() in ('none', '') else backbone_weights
    pcfg = PolicyConfig.from_dict({**base, 'backbone_weights': weights, **overrides})
    aug_seed = seed if use_aug else None  # every model: the seeded augmentation stream
    if flash:
        from baselines.flash import FlashPolicy, first_history_source, flash_settings
        fs = flash_settings(pcfg)
        H_ext = fs['poly_prefix'] + fs['n_action'] + fs['poly_suffix'] + 2 * fs['fit_pad']
        offsets = (np.arange(H_ext) - (fs['fit_pad'] + fs['poly_prefix'])) * fs['stride']
        kw = dict(offsets=offsets, stride=fs['stride'], n_history=fs['n_history'], rows=fs['rows'],
                  first=first_history_source(fs))
        train_set = FlashChunkDataset(lowdim, frames, cameras, hw, train_pos,
                                      body_dims=contract.body_dims if use_aug else 0, aug_seed=aug_seed, **kw)
        eval_set = FlashChunkDataset(lowdim, frames, cameras, hw, val_pos or train_pos, with_dense=True, **kw)
        assert FlashPolicy.name == 'flash'
    else:
        train_set = ChunkDataset(lowdim, frames, cameras, hw, horizon, train_pos,
                                 body_dims=contract.body_dims if use_aug else 0, lead=lead, aug_seed=aug_seed)
        eval_set = ChunkDataset(lowdim, frames, cameras, hw, horizon, val_pos or train_pos,
                                lead=lead)  # never augmented
    print(f'AUG_SEED={aug_seed}', file=sys.stderr, flush=True)
    checks = preflight(train_set, eval_set, contract, seed=seed)
    print(json.dumps(dict(event='preflight', augmentation=augmentation.get('spec'), **checks)), flush=True)
    if args.save_every and not args.protocol_exception:
        raise SystemExit('--save-every: the protocol saves 6 checkpoints spread evenly over the steps; '
                         "pass --protocol-exception with the reason to save otherwise")
    save_at = set(save_points(args.steps, args.save_every))
    print(json.dumps(dict(event='save_points', steps=sorted(save_at))), flush=True)
    if args.grad_accum < 1 or args.batch_size % args.grad_accum:
        raise SystemExit(f'--grad-accum {args.grad_accum} must divide --batch-size {args.batch_size}')
    micro = args.batch_size // args.grad_accum
    layout = dict(nodes=1, gpus=1, per_gpu_batch=micro, global_batch=args.batch_size,
                  gradient_accumulation=args.grad_accum, num_workers=args.workers, prefetch=args.prefetch)
    if args.preflight_only:
        (out / 'run.json').write_text(json.dumps(dict(
            argv=sys.argv, started=datetime.now().isoformat(timespec='seconds'), host=platform.node(),
            contract=contract.to_dict(cameras), image_hw=list(hw), augmentation=augmentation, preflight=checks,
            shift_px=args.shift, seed=seed, aug_seed=aug_seed, layout=layout, policy=pcfg.to_dict(),
            code_commit=git_commit()), indent=1, default=str))
        return

    import torch
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device(args.device)
    policy = build_policy(pcfg)
    policy.fit_normalizers(stats)
    policy.to(device)
    encoder_record = None
    if encoder_act:  # the pretrained file the ResNets were initialized from (downloaded by build_policy)
        import torchvision
        url = torchvision.models.get_model_weights(pcfg.backbone)[pcfg.backbone_weights].url
        weights_file = Path(torch.hub.get_dir()) / 'checkpoints' / Path(url).name
        encoder_record = dict(pcfg.extra['encoder'], backbone=pcfg.backbone, backbone_lr_scale=backbone_lr_scale,
                              weights_url=url, weights_file=weights_file.name,
                              weights_sha256=file_sha256(weights_file), cameras=len(cameras),
                              structure='one ResNet per camera (FLASH / ODE structure kept)')
        if encoder_record['weights_sha256'] is None:
            raise SystemExit(f'--encoder act: {weights_file} not found after building the policy')
        print(json.dumps(dict(event='encoder', **encoder_record)), flush=True)
    ema = EMA(policy, args.ema, defaults.get('ema_schedule', 'hb')) if args.ema > 0 else None
    named = list(policy.named_parameters())
    backbone = [p for n, p in named if n.startswith(policy.backbone_prefix)]
    rest = [p for n, p in named if not n.startswith(policy.backbone_prefix)]
    if not backbone:
        raise SystemExit(f'no backbone parameters under {policy.backbone_prefix!r}')
    optimizer = torch.optim.AdamW([dict(params=rest), dict(params=backbone, lr=args.lr * backbone_lr_scale)],
                                  lr=args.lr, betas=DEFAULTS['betas'], weight_decay=args.weight_decay)
    schedule = defaults.get('schedule', 'hb')

    def lr_lambda(step):
        if schedule == 'diffusers_cosine':  # diffusers get_cosine_schedule_with_warmup (FLASH's lr_scheduler)
            if step < args.warmup:
                return step / max(1, args.warmup)
            progress = (step - args.warmup) / max(1, args.steps - args.warmup)
            return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))
        if step < args.warmup:
            return (step + 1) / max(1, args.warmup)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - args.warmup) / max(1, args.steps - args.warmup))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    step = 0
    step0 = 0  # continuation: the steps of the run it starts from (0 for a training from scratch)
    continuation = None
    state_path = out / 'train_state.pt'
    resuming = args.resume and state_path.exists()
    resume_rng = None
    if args.init_from and not resuming:
        continuation, step0 = init_continuation(args, policy, ema, pcfg, contract, cameras, hw, augmentation,
                                                episodes[:n_train], out, stats)
        continuation['protocol'] = continuation_protocol
        if first_history_record is not None:  # FLASH: the episode start inherited or explicitly changed
            continuation['first_history'] = first_history_record
    if resuming:
        saved = torch.load(state_path, map_location='cpu', weights_only=False)
        if not same_policy_config(saved['config']['policy'], pcfg.to_dict()):
            raise SystemExit('train_state.pt was written for another policy configuration')
        before = saved['config'].get('training', {})
        if (before.get('augmentation') or {}) != augmentation \
                or before.get('shift_px') != args.shift:
            raise SystemExit('train_state.pt was trained with another augmentation (--augmentation / --shift); resuming '
                             'would change it mid-run')
        policy.load_state_dict(saved['policy'])
        optimizer.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler'])
        if ema is not None:
            ema.model.load_state_dict(saved['ema'])
        step = int(saved['step'])
        continuation = before.get('continuation')
        if bool(continuation) != bool(args.init_from) or (
                continuation and Path(continuation['init_from']) != args.init_from.expanduser().resolve()):
            raise SystemExit('--resume: give the same --init-from as the interrupted run (none for a run from '
                             'scratch)')
        step0 = int(continuation['init_step']) if continuation else 0
        resume_rng = saved.get('rng')
        if resume_rng is None:
            print('HB_RESUME no random state in train_state.pt (written by an earlier version): the streams restart',
                  flush=True)
        print(json.dumps(dict(event='resumed', step=step0 + step, local_step=step)), flush=True)
    stop_local = None
    if args.stop_at is not None:  # a fixed-step early stop; the schedule stays that of --steps
        stop_local = args.stop_at - step0
        if not step < stop_local <= args.steps:
            raise SystemExit(f'--stop-at {args.stop_at}: must lie after the current total step {step0 + step} and at or '
                             f'before the end of the schedule {step0 + args.steps}')
        save_at.add(stop_local)
        print(json.dumps(dict(event='stop_at', step=args.stop_at, local_step=stop_local)), flush=True)
    end = stop_local or args.steps

    inloop = None
    if args.inloop_cache:
        # one GPU: the in-training MSE shards by RANK / WORLD_SIZE, which a cluster node sets for its own launcher
        for key, value in (('RANK', '0'), ('WORLD_SIZE', '1'), ('LOCAL_RANK', '0')):
            if os.environ.get(key, value) != value:
                print(f'HB_INLOOP {key}={os.environ[key]} -> {value} (one-GPU training)', flush=True)
            os.environ[key] = value
        from baselines import inloop as inloop_mod
        common = (out, lambda: ema.model if ema is not None else policy, contract, cameras, hw, lowdim, args.policy,
                  lambda eps: load_lowdim(dataset, contract, eps))
        inloop = inloop_mod.install_cache(args.inloop_cache, *common)
    else:
        print(f'HB_INLOOP {args.policy} disabled: no --inloop-cache', flush=True)

    samples = np.random.default_rng(1).choice(len(eval_set), size=min(args.eval_samples, len(eval_set)), replace=False)
    training = dict(steps=args.steps, batch_size=args.batch_size, lr=args.lr, betas=list(DEFAULTS['betas']),
                    weight_decay=args.weight_decay, warmup=args.warmup,
                    schedule='linear warm-up + cosine' if schedule == 'hb' else schedule,
                    backbone_lr_scale=backbone_lr_scale,
                    ema=args.ema, shift_px=args.shift, amp=(not args.no_amp) and bool(defaults['amp']), seed=seed,
                    augmentation=augmentation, preflight=checks, aug_seed=aug_seed, layout=layout,
                    continuation=continuation, total_steps=step0 + args.steps,
                    save_steps=[step0 + k for k in sorted(save_at)],
                    save_rule=(f'every {args.save_every} steps (exception)' if args.save_every else
                               f'{SAVE_COUNT} checkpoints spread evenly over the steps on the {SAVE_GRID}-step grid'),
                    protocol_exceptions=args.protocol_exception, stop_at=args.stop_at)
    training.update(ema_schedule=defaults.get('ema_schedule', 'hb'),
                    inloop=dict(task=args.task,
                                cache=str(args.inloop_cache) if args.inloop_cache else None,
                                every=int(os.environ.get('HB_INLOOP_EVERY', '250')) if inloop is not None else 0,
                                exception=None if inloop is not None else '--allow-no-inloop'))
    training.update(protocol_recipe=dict(recipe, long_task_factor=factor), protocol_deviations=deviations,
                    environment=environment(device), code_dirty=dirty, allow_dirty_tree=args.allow_dirty_tree,
                    augmentation_sha256=file_sha256(HERE.parent / 'augmentation' / 'transforms.py'),
                    order='EpochSampler: default_rng([seed, 1, epoch]) permutation; augmentation default_rng([aug_seed, '
                          'draw])')
    if norm_record is not None:  # experimental switches: recorded only when given (the default config is unchanged)
        training.update(normalization=dict(norm_record, switch='--norm range'))
    if encoder_record is not None:
        training.update(encoder=dict(encoder_record, switch='--encoder act'))
    if flash:
        training.update(upstream='NTUMARS/FLASH-Policy@f47e490')
    if fm2:
        training.update(upstream=FM_DIT_FLASH_UPSTREAM)
    if ode:
        training.update(upstream='NTUMARS/ODE-POLICY real-g1@fd8bec47 (G1 port) + '
                                 'main@cea26d94 (encoder, ode_dit field, default_train.yaml)')
        if args.ode_recipe == 'extended':
            training.update(ode_recipe=dict(pcfg.extra['ode'], switch='--ode-recipe extended',
                                            upstream='github.com/JIAjindou/ODE_Policy a17ef60 (RESULTS.md 31-35, '
                                                     'neural_ode/pbs/toolhang.pbs newcfg)'))
    config = dict(
        policy=pcfg.to_dict(), contract=contract.to_dict(cameras), image_hw=list(hw), task_text=lowdim['tasks'][0],
        dataset=dict(name=dataset.name,
                     root=str(dataset.root), robot_type=dataset.info.get('robot_type'), fps=dataset.fps,
                     episodes=episodes, train_episodes=episodes[:n_train], val_episodes=episodes[n_train:],
                     train_frames=int(len(train_set)),
                     git_commit=dataset.info.get('script_config', {}).get('git_commit')),
        training=training, stats=stats, code_commit=git_commit(), task=args.task, dataset_id=dataset_id)
    run = dict(argv=sys.argv, started=datetime.now().isoformat(timespec='seconds'), host=platform.node(),
               torch=torch.__version__, **config)
    (out / 'run.json').write_text(json.dumps(run, indent=1, default=str))
    sampler = EpochSampler(len(train_set), args.batch_size, seed, start_step=step)
    # its own generator: creating the iterator (here and after a --resume) must not draw from the global stream that
    # the model's noise and dropout use, or a resumed run would be one draw off
    loader = torch.utils.data.DataLoader(train_set, batch_size=micro, sampler=sampler, drop_last=True,
                                         generator=torch.Generator().manual_seed(seed),
                                         num_workers=args.workers, pin_memory=True, persistent_workers=True,
                                         prefetch_factor=args.prefetch)
    params = sum(x.numel() for x in policy.parameters())
    print(json.dumps(dict(event='start', policy=args.policy, params=params,
                          backbone_params=sum(x.numel() for x in backbone), backbone_weights=pcfg.backbone_weights,
                          backbone_norm=pcfg.backbone_norm, train_frames=len(train_set), steps=args.steps,
                          from_step=step0 + step, total_steps=step0 + args.steps, cameras=list(cameras), hw=list(hw),
                          seed=seed)), flush=True)
    log = (out / 'train_log.jsonl').open('a')
    amp = (not args.no_amp) and device.type == 'cuda' and bool(defaults['amp'])

    def save(step):  # step: this run's own steps; checkpoints are named and stamped with the total
        total = step0 + step
        folder = out / f'checkpoints/step-{total:06d}'
        model = ema.model if ema is not None else policy
        metrics = offline_eval(model, eval_set, samples, device, contract.action, raw_units=norm_record is not None)
        save_checkpoint(folder, model, dict(config, step=total, weights='ema' if ema is not None else 'raw',
                                            offline_eval=dict(metrics, samples=len(samples),
                                                              frames='val' if val_pos else 'train')))
        final = out / 'checkpoints/final'
        if final.is_symlink() or final.exists():
            final.unlink()
        final.symlink_to(folder.name)
        torch.save(dict(policy=policy.state_dict(), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                        ema=None if ema is None else ema.model.state_dict(), step=step, config=config,
                        rng=rng_state()),
                   out / 'train_state.pt.tmp')
        (out / 'train_state.pt.tmp').replace(state_path)
        record = dict(event='save', step=total, checkpoint=str(folder), **metrics)
        print(json.dumps(record), flush=True)
        log.write(json.dumps(record) + '\n')
        log.flush()
        policy.train()

    if resume_rng is not None:  # the interrupted run's random streams (model noise, dropout) at its last save
        set_rng_state(resume_rng)
    policy.train()
    t0, data_s, acc = time.monotonic(), 0.0, {}
    micro_i = 0  # micro-batches of the current step (--grad-accum)
    while step < end:
        tick = time.monotonic()
        for images, *labels in loader:
            data_s += time.monotonic() - tick
            images = images.to(device, non_blocking=True).permute(0, 1, 4, 2, 3).float().div_(255.)
            images = random_shift(images, args.shift)
            labels = [x.to(device, non_blocking=True) for x in labels]
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                loss, metrics = policy.compute_loss(images, *labels)
            if micro_i == 0:
                optimizer.zero_grad(set_to_none=True)
            (loss / args.grad_accum).backward()  # the mean over the global batch
            for k, v in dict(metrics, loss=float(loss.detach())).items():
                acc[k] = acc.get(k, 0.0) + v / args.grad_accum
            micro_i += 1
            if micro_i < args.grad_accum:
                tick = time.monotonic()
                continue
            micro_i = 0
            optimizer.step()
            scheduler.step()
            step += 1
            decay = ema.update(policy, step0 + step) if ema is not None else 0.0
            if step % args.log_every == 0:
                elapsed = time.monotonic() - t0
                record = dict(event='train', step=step0 + step, lr=scheduler.get_last_lr()[0],
                              backbone_lr=scheduler.get_last_lr()[1], ema_decay=round(decay, 6),
                              it_s=round(args.log_every / elapsed, 2), data_frac=round(data_s / elapsed, 3),
                              **{k: v / args.log_every for k, v in acc.items()})
                print(json.dumps(record), flush=True)
                log.write(json.dumps(record) + '\n')
                log.flush()
                t0, data_s, acc = time.monotonic(), 0.0, {}
            if inloop is not None and inloop.every > 0 and (step0 + step) % inloop.every == 0:
                inloop.evaluate(step0 + step, ema.model if ema is not None else policy)
                policy.train()
            if step in save_at:
                save(step)
            if step >= end:
                break
            tick = time.monotonic()
    log.close()
    if stop_local is not None and step >= stop_local and step < args.steps:
        (out / 'stopped.json').write_text(json.dumps(dict(
            run=out.name, policy=args.policy, stopped_at=step0 + step, local_step=step, schedule_steps=args.steps,
            schedule_total_steps=step0 + args.steps, reason='--stop-at (a fixed-step early stop; the '
            'learning-rate curve is that of --steps, not rescheduled)', checkpoint=f'checkpoints/step-{step0 + step:06d}',
            resumable='train_state.pt at this step: --resume with the same arguments (without --stop-at) continues',
            code_commit=config['code_commit'], stopped_utc=datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')),
            indent=1))
        print(json.dumps(dict(event='stopped', step=step0 + step, checkpoint=str(out / 'checkpoints/final'))),
              flush=True)
    if step >= args.steps:  # what the finished run is
        c = continuation or {}
        (out / 'complete.json').write_text(json.dumps(dict(
            run=out.name, policy=args.policy, contract=contract.name, steps=args.steps, total_steps_after=step0 + step,
            per_gpu_batch=micro, global_batch=args.batch_size, gradient_accumulation_steps=args.grad_accum,
            save_steps=[step0 + k for k in sorted(save_at)], seed=seed, aug_seed=aug_seed, peak_lr=args.lr, warmup=args.warmup,
            continued_from=c.get('init_from'), continued_from_step=c.get('init_step'),
            continuation=continuation, code_commit=config['code_commit'],
            finished_utc=datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')), indent=1))
    print(json.dumps(dict(event='done', step=step0 + step, checkpoint=str(out / 'checkpoints/final'))), flush=True)


if __name__ == '__main__':
    main()
