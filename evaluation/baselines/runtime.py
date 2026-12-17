"""Checkpoints and inference of the baselines.

A checkpoint is a directory written by train.py (`<run>/checkpoints/step-NNNNNN/`, `final` links the last one):

- `model.pt`: torch.save of {format, config (the config.json text), state_dict}: the EMA weights (or the raw ones when
  EMA is off) with the policy's state and action normalizers, loaded strictly with `weights_only=True`;
- `config.json`: the policy configuration, the contract (robot, cameras, state and action columns), the image size,
  the training task text, dataset, episodes, recipe and statistics;
- `protocol.json`: model.pt's size and SHA-256.

`BaselinePolicy.predict` takes the live frames of the checkpoint's cameras (any size; resized with data.resize_frame,
as the training cache), the physical state of the contract, a seed and, for a policy that starts from it (the ODE
policies, `uses_previous`), the action row executed at the frame before; it returns the physical (horizon,
action_dim) chunk with its normalized form; row 0 is the action of the observation's frame.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

FORMAT = 'hb_baselines/1'


def sha256(path) -> str:
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(16 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def save_checkpoint(folder, policy, config: dict):
    """Write model.pt, config.json and protocol.json of `policy` (an nn.Module) into `folder`."""
    import torch
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    text = json.dumps(dict(config, format=FORMAT), indent=1)
    state = {k: v.detach().cpu().contiguous() for k, v in policy.state_dict().items()}
    torch.save(dict(format=FORMAT, config=text, state_dict=state), folder / 'model.pt.tmp')
    (folder / 'model.pt.tmp').replace(folder / 'model.pt')
    (folder / 'config.json').write_text(text)
    tr, ds = config.get('training') or {}, config.get('dataset') or {}
    # What the checkpoint is, beside config.json
    summary = dict(task=config.get('task'), dataset_id=config.get('dataset_id'),
                   episodes=len(ds.get('train_episodes') or []), frames=ds.get('train_frames'), fps=ds.get('fps'),
                   steps=tr.get('steps'), total_steps=tr.get('total_steps'), save_steps=tr.get('save_steps'),
                   global_batch=tr.get('batch_size'),
                   per_gpu_batch=(tr.get('layout') or {}).get('per_gpu_batch', tr.get('batch_size')), num_gpus=1,
                   gradient_accumulation_steps=(tr.get('layout') or {}).get('gradient_accumulation', 1),
                   lr=tr.get('lr'), warmup=tr.get('warmup'),
                   schedule=tr.get('schedule'), seed=tr.get('seed'), aug_seed=tr.get('aug_seed'),
                   code_commit=config.get('code_commit'), code_dirty=tr.get('code_dirty'),
                   environment=tr.get('environment'), continuation=tr.get('continuation'),
                   protocol_deviations=tr.get('protocol_deviations'), protocol_exceptions=tr.get('protocol_exceptions'))
    # experimental switches (train.py --norm range / --encoder act): recorded only when used
    norm = (config['policy'].get('extra') or {}).get('norm')
    if norm is not None:
        summary['normalization'] = dict(
            kind=norm['kind'], switch='--norm range', const_span=norm['const_span'], state_clip=norm['state_clip'],
            bounds=norm['bounds'], hand_ranges=norm['hand_ranges'],
            state_const_dims=norm['state']['const_dims'], state_const_values=norm['state']['const_values'],
            action_const_dims=norm['action']['const_dims'], action_const_values=norm['action']['const_values'])
    if tr.get('encoder') is not None:
        summary['encoder'] = tr['encoder']
    if tr.get('ode_recipe') is not None:
        summary['ode_recipe'] = tr['ode_recipe']
    (folder / 'protocol.json').write_text(json.dumps(dict(
        format=FORMAT, step=config.get('step'), policy=config['policy']['policy'], **summary,
        files={'model.pt': dict(bytes=(folder / 'model.pt').stat().st_size, sha256=sha256(folder / 'model.pt'))}),
        indent=1, default=str))


def load_checkpoint(folder, device='cpu', verify=True):
    """(policy in eval mode on `device`, config dict) of a checkpoint directory."""
    import torch
    from .policies import build_policy
    folder = Path(folder)
    if verify:
        protocol = json.loads((folder / 'protocol.json').read_text())
        entry = protocol['files']['model.pt']
        if (folder / 'model.pt').stat().st_size != entry['bytes']:
            raise ValueError(f'{folder}/model.pt differs from protocol.json')
    payload = torch.load(folder / 'model.pt', map_location='cpu', weights_only=True)
    if payload.get('format') != FORMAT:
        raise ValueError(f"{folder}: format {payload.get('format')!r}, expected {FORMAT}")
    config = json.loads(payload['config'])
    if json.loads((folder / 'config.json').read_text()) != config:
        raise ValueError(f'{folder}: config.json differs from the one inside model.pt')
    policy = build_policy(config['policy'], pretrained=False)  # every weight comes from model.pt
    policy.load_state_dict(payload['state_dict'], strict=True)
    return policy.to(device).eval(), config


class BaselinePolicy:
    """A loaded checkpoint for closed-loop inference (one request at a time)."""

    def __init__(self, checkpoint, device='cuda:0', policy: str | None = None, robot: str | None = None):
        import torch
        self.torch = torch
        self.device = torch.device(device)
        self.model, self.config = load_checkpoint(checkpoint, device=self.device)
        self.checkpoint = str(Path(checkpoint).resolve())
        name, contract = self.config['policy']['policy'], self.config['contract']
        if policy is not None and name != policy:
            raise ValueError(f'{checkpoint} is a {name!r} checkpoint, not {policy!r}')
        if robot is not None and contract['robot'] != robot:
            raise ValueError(f"{checkpoint} was trained for {contract['robot']!r} ({contract['name']}), not {robot!r}")
        self.name, self.contract = name, contract
        self.cameras = tuple(contract['cameras'])
        self.image_hw = tuple(self.config['image_hw'])
        self.horizon = int(self.config['policy']['horizon'])
        self.state_dim, self.action_dim = int(contract['state_dim']), int(contract['action_dim'])
        self.sampling_steps = int(self.model.sampling_steps)
        self.task_text = self.config.get('task_text')
        self.uses_previous = bool(getattr(self.model, 'lead_rows', 0))

    def info(self) -> dict:
        out = dict(model=self.name, checkpoint=self.checkpoint, step=self.config.get('step'),
                   contract=self.contract['name'], views=list(self.cameras), image_hw=list(self.image_hw),
                   action_chunk=self.horizon, action_dim=self.action_dim, state_dim=self.state_dim,
                   sampling_steps=self.sampling_steps, task_text=self.task_text,
                   training_data=self.config.get('dataset', {}).get('name'))
        if self.name == 'flash':
            out['flash'] = dict(self.model.flash, history_rows=self.model.history_span)
            out['first_history'] = ('no executed row: the frame-0 row from the query state, replicated (has_history '
                                    'True)' if self.model.first_history == 'frame0' else
                                    'no executed row: has_history False, the zero start')
        if self.uses_previous:
            out['starts_from'] = 'the body part of the row executed at t-1, else the normalized-zero BOS'
        extra = self.config['policy'].get('extra') or {}
        if extra.get('norm') is not None:  # experimental (train.py --norm range): applied inside the policy's normalizers
            norm = extra['norm']
            out['normalization'] = dict(
                kind=norm['kind'], state_clip=norm['state_clip'], const_span=norm['const_span'],
                state_const_dims=norm['state']['const_dims'], action_const_dims=norm['action']['const_dims'],
                rule='hands by physical range; state const dims fed their training value, action const dims '
                     'returned as their training value (from the checkpoint, no deployment config)')
        if extra.get('encoder') is not None:
            out['encoder'] = dict(extra['encoder'])
        if extra.get('ode') is not None:  # extended ODE recipe (train.py --ode-recipe extended): the hands are carried too
            out['ode_recipe'] = dict(extra['ode'])
            out['starts_from'] = 'the whole row executed at t-1 (body and hands), else the normalized-zero BOS'
        return out

    @property
    def norm_kind(self) -> str:
        """'range' for a checkpoint trained with --norm range (policy.extra.norm), else 'default'."""
        return ((self.config['policy'].get('extra') or {}).get('norm') or {}).get('kind', 'default')

    def state_mask(self, threshold: float):
        """The deployment-side state mask of a default-normalizer checkpoint (adapters `state_mask_span`): (dims, fill
        (float32), info) for the state dims whose training range (config.json stats max - min) is below `threshold`;
        `fill` is the value the policy's state normalizer maps to 0 (-offset / scale). A range-normalized checkpoint (--norm range)
        holds its constant dims by itself and refuses the mask."""
        if self.norm_kind != 'default':
            raise ValueError(f'state_mask_span: {self.checkpoint} uses normalization {self.norm_kind}, which holds '
                             'its near-constant dimensions at their training value by itself; drop state_mask_span')
        stats = self.config['stats']['state']
        lo, hi = np.asarray(stats['min'], np.float64), np.asarray(stats['max'], np.float64)
        dims = np.flatnonzero(hi - lo < threshold)
        norm = getattr(self.model, 'state_norm', None)
        if norm is None or not hasattr(norm, 'scale') or not hasattr(norm, 'offset'):
            raise ValueError(f'state_mask_span: {self.name} has no affine state normalizer')
        scale = norm.scale.detach().float().cpu().numpy().astype(np.float64)
        offset = norm.offset.detach().float().cpu().numpy().astype(np.float64)
        fill = (-offset / scale)[dims].astype(np.float32)
        check = fill.astype(np.float64) * scale[dims] + offset[dims]
        if not np.all(np.abs(check) < 1e-3):
            raise ValueError(f'state_mask_span: fill values do not normalize to 0 ({check})')
        info = dict(
            switch='state_mask_span', span_threshold=threshold, dims=[int(d) for d in dims],
            train_min=[float(lo[d]) for d in dims], train_max=[float(hi[d]) for d in dims],
            fill=[float(f) for f in fill], normalized_fill=[float(c) for c in check],
            rule='state dims with training max - min < span_threshold are fed the value their state normalizer '
                 'maps to 0, whatever the live value (deployment-side exception)')
        return dims, fill, info

    def start_history(self, state, past_actions, history_valid):
        """(past_actions, history_valid) of a query, with the episode-start row of a 'frame0' FLASH (flash.py) when
        no row is valid: one valid row, first_history_row of the query's physical state (history_rows replicates it,
        as training does at an episode's first frame). Unchanged otherwise ('zero' FLASH, other policies, a query
        that has an executed row, e.g. the H2 runner's --first-history state row)."""
        if self.name != 'flash' or self.model.first_history_source is None:
            return past_actions, history_valid
        if past_actions is not None and history_valid is not None and                 (np.asarray(history_valid, np.float32).reshape(-1) > 0.5).any():
            return past_actions, history_valid
        row = self.model.first_history_row(np.asarray(state, np.float32).reshape(-1))
        return row[None].astype(np.float32), np.ones(1, np.float32)

    @property
    def has_polynomial(self) -> bool:
        """True for a policy whose chunk is a polynomial in time (FLASH): control-rate execution is available."""
        return hasattr(self.model, 'physical_polynomial')

    def polynomial(self, raw):
        """(coeff (C, action_dim) float64, spec dict) of the chunk predict() returned with normalized form `raw`
        (FLASH: its coefficients), for control-rate execution (evaluation/control_rate.PolynomialChunk); the spec's
        frame_hz is the training dataset's rate (row k of the chunk is k / frame_hz after the query)."""
        torch = self.torch
        coeff, spec = self.model.physical_polynomial(torch.from_numpy(np.asarray(raw, np.float32))[None].to(self.device))
        frame_hz = float((self.config.get('dataset') or {}).get('fps') or 30)
        return (np.ascontiguousarray(coeff[0].cpu().numpy(), np.float64),
                dict(spec, frame_hz=frame_hz))

    def history(self, past_actions, history_valid):
        """FLASH: (history (1, n_history, Da), has_history (1,)) tensors from the executed rows before the query
        (past_actions (N, Da) oldest first, row N-1 = frame t-1; history_valid (N,) a contiguous valid suffix)."""
        from .flash import history_rows
        torch, span = self.torch, self.model.history_span
        rows = np.asarray(past_actions, np.float32)
        valid = np.asarray(history_valid, np.float32).reshape(-1) > 0.5
        if rows.ndim != 2 or rows.shape[1] != self.action_dim or len(valid) != len(rows):
            raise ValueError(f'past_actions {rows.shape} / history_valid {valid.shape}: '
                             f'expected (N, {self.action_dim})')
        if len(rows) < span:  # fewer rows than the history reaches back: the missing older rows are invalid
            pad = span - len(rows)
            rows = np.concatenate([np.zeros((pad, rows.shape[1]), np.float32), rows])
            valid = np.concatenate([np.zeros(pad, bool), valid])
        hist, has = history_rows(rows[-span:], valid[-span:], self.model.stride, self.model.n_history)
        return (torch.from_numpy(hist)[None].to(self.device),
                torch.tensor([bool(has)], device=self.device))

    def images_tensor(self, images: dict):
        from .data import resize_frame
        missing = [c for c in self.cameras if c not in images]
        if missing:
            raise KeyError(f'missing cameras {missing}; the checkpoint reads {list(self.cameras)}')
        frames = np.stack([resize_frame(np.asarray(images[c]), self.image_hw) for c in self.cameras])
        x = self.torch.from_numpy(frames).to(self.device).permute(0, 3, 1, 2).float().div_(255.)
        return x.unsqueeze(0)  # (1, n_cameras, 3, h, w)

    def predict(self, images: dict, state, seed: int = 0, previous=None, past_actions=None, history_valid=None):
        """(action (horizon, action_dim) float32 physical, normalized form (FLASH: the polynomial coefficients)).
        The ODE policies (`uses_previous`) start from `previous`, the physical action row executed at the frame before
        (else the last row of past_actions when history_valid marks it; with neither, their BOS). FLASH needs
        past_actions / history_valid (the interface's executed rows before the query; a 'frame0' FLASH builds its
        episode-start row from `state` when none is valid, start_history). The others ignore all three."""
        torch = self.torch
        state = np.asarray(state, np.float32).reshape(-1)
        if state.shape != (self.state_dim,) or not np.isfinite(state).all():
            raise ValueError(f'expected a finite state of {self.state_dim} values, got {state.shape}')
        args, kwargs = (), {}
        if self.uses_previous:
            if previous is None and past_actions is not None and history_valid is not None:
                valid = np.asarray(history_valid, np.float32).reshape(-1)
                if len(valid) and valid[-1] > 0.5:
                    previous = np.asarray(past_actions, np.float32)[-1]
            if previous is not None:
                previous = np.asarray(previous, np.float32).reshape(-1)
                if previous.shape != (self.action_dim,) or not np.isfinite(previous).all():
                    raise ValueError(f'expected a finite previous action row of {self.action_dim} values, '
                                     f'got {previous.shape}')
                kwargs['previous'] = torch.from_numpy(previous)[None].to(self.device)
        if self.name == 'flash':
            if past_actions is None or history_valid is None:
                raise ValueError('FLASH needs past_actions and history_valid (the executed rows before the query)')
            # a 'frame0' FLASH without a valid row: h0 from this state (the adapters pass it from the unmasked state)
            past_actions, history_valid = self.start_history(state, past_actions, history_valid)
            args = self.history(past_actions, history_valid)
        generator = torch.Generator(device=self.device)
        generator.manual_seed(int(seed) % (2 ** 63 - 1))
        with torch.inference_mode():
            action, raw = self.model.predict(self.images_tensor(images),
                                             torch.from_numpy(state)[None].to(self.device), *args,
                                             generator=generator, **kwargs)
        action = action[0].float().cpu().numpy()
        if action.shape != (self.horizon, self.action_dim) or not np.isfinite(action).all():
            raise ValueError(f'invalid prediction {action.shape}')
        return np.ascontiguousarray(action, np.float32), raw[0].float().cpu().numpy().astype(np.float32)
