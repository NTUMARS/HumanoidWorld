"""Range normalization of the baselines (experimental, opt-in: `train.py --norm range`).

Why: the default normalizer (policies.Normalizer, DextraVerse 'limits') maps every dimension's training min / max to
[-1, 1]. In a one-hand task the idle hand's measured INSPIRE openings span only 1e-4 .. 1e-3, so they are scaled up
by 1e3 .. 1e4; with the commanded hands (contract g1_sonic_cmd) the idle hand's command spans 0 and the model's output
noise there reaches the robot. At deployment a slight move of the idle hand puts the input far out of distribution and
feeds back. H2 has the same pattern (A18: 18 of the 22 left-hand values
span <= 0.0018).

The range rules (every policy with a policies.Normalizer: ACT, FM-DiT, FM-DiT (FLASH), DP, FLASH, ODE-MLP / ODE-DiT):

1. **Hands by their physical range**, not by the data's min / max: G1 INSPIRE DFX6 openings and commands are [0, 1];
   H2 Sharpa joints (22 per hand, rad) use each joint's lower / upper limit in the registered H2 model
   (robot:h2_sharpa, `H2_SHARPA_URDF`, sha256 `H2_SHARPA_URDF_SHA256`; table `SHARPA_JOINT_LIMITS`, matched by joint
   name through the dataset's meta/info.json `names`, so the order of the state and the action columns does not
   matter).
2. **Near-constant hand and gravity values are constants**: a hand or gravity dimension whose training span
   (max - min, raw units) is below `CONST_SPAN` (0.02) is not scaled up: its normalized value is 0 whatever the input
   (training and deployment alike, i.e. it is fixed to its training value), and an action dimension of that kind is
   always returned as its training value (the median of the training rows), never the model's output. FLASH's
   executed-action history and the ODE start row go through the same action normalizer, so their constant
   dimensions are that same constant. Body joints, the G1 SONIC motion token and any other value (e.g. the H2 planner
   command) never take part in this rule; they keep the policy's native bounds (min / max; the ODE policies q01 / q99).
3. **The normalized state is clipped to +-`STATE_CLIP` (5)** (ODE already clipped it; now every policy).

Everything lives in the policy's normalizer modules (policies.RangeNormalizer: scale / offset as before plus the
`const_mask` / `const_value` buffers), whose buffers are saved in model.pt and whose settings are in config.json
(`policy.extra.norm`). The deployment (runtime.BaselinePolicy and the G1 / H2 adapters, the in-training MSE) thus
applies the rules from the checkpoint alone; a checkpoint without `extra.norm` uses the default normalizer and behaves exactly as before.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

NORM_KIND = 'range'
CONST_SPAN = 0.02  # raw units (G1 DFX6: opening fraction; H2 Sharpa: rad; gravity: unit vector components)
STATE_CLIP = 5.0

# G1 + INSPIRE: measured openings and commands, physical [0, 1] (same columns as data.UNIT_RANGE_COLUMNS)
G1_HAND_COLUMNS = ('observation.inspire_left_hand_state', 'observation.inspire_right_hand_state',
                   'teleop.inspire_left_hand_cmd', 'teleop.inspire_right_hand_cmd')
G1_HAND_RANGE = (0.0, 1.0)

# H2 + Sharpa: the registered model (assets/robots/h2_sharpa/asset.json files.urdf; delivered by
# assets/h2_sharpa_distribution.json, bundle h2-robot-and-materials-409c2949fc407895). Its 44 revolute hand joints
# have these <limit lower upper> (rad), identical for the left_ and right_ hand (check_sharpa_limits re-reads them).
H2_SHARPA_URDF = 'cache/i4h/assets/h2_with_sharpa/urdf/H2_with_sharpa_hands.urdf'
H2_SHARPA_URDF_SHA256 = '9b00c1df01079b317bb89cccb4a6ea76cb2f31e999383c71587bf04d693acae1'
SHARPA_JOINT_LIMITS = {
    'thumb_CMC_FE': (-0.1745, 1.9199),
    'thumb_CMC_AA': (-0.3491, 0.3491),
    'thumb_MCP_FE': (-0.5236, 1.3963),
    'thumb_MCP_AA': (-0.3491, 0.3491),
    'thumb_IP': (0.0, 1.7453),
    'index_MCP_FE': (-0.17453293, 1.5708),
    'index_MCP_AA': (-0.3491, 0.3491),
    'index_PIP': (0.0, 1.7453),
    'index_DIP': (0.0, 1.3963),
    'middle_MCP_FE': (-0.17453293, 1.5708),
    'middle_MCP_AA': (-0.3491, 0.3491),
    'middle_PIP': (0.0, 1.7453),
    'middle_DIP': (0.0, 1.3963),
    'ring_MCP_FE': (-0.17453293, 1.5708),
    'ring_MCP_AA': (-0.3491, 0.3491),
    'ring_PIP': (0.0, 1.7453),
    'ring_DIP': (0.0, 1.3963),
    'pinky_CMC': (0.0, 0.2618),
    'pinky_MCP_FE': (-0.17453293, 1.5708),
    'pinky_MCP_AA': (-0.3491, 0.3491),
    'pinky_PIP': (0.0, 1.7453),
    'pinky_DIP': (0.0, 1.3963),
}
H2_HAND_COLUMNS = ('action.hands',)  # plus observation.state past the contract's body_dims (the Sharpa joints)
GRAVITY_COLUMNS = ('observation.projected_gravity',)
TOKEN_COLUMNS = ('action.motion_token',)
BODY_COLUMNS = ('action.body_target',)  # plus observation.state up to the contract's body_dims
CONST_KINDS = dict(state=('hand', 'gravity'), action=('hand',))


def sharpa_limit(name: str):
    """(lower, upper) rad of a Sharpa joint `left_<finger joint>` / `right_<finger joint>`."""
    for side in ('left_', 'right_'):
        if name.startswith(side) and name[len(side):] in SHARPA_JOINT_LIMITS:
            return SHARPA_JOINT_LIMITS[name[len(side):]]
    raise KeyError(f'{name!r} is not a Sharpa hand joint of {H2_SHARPA_URDF}')


def urdf_hand_limits(path) -> dict:
    """{joint: (lower, upper)} of the revolute finger joints of a URDF (the registered H2 + Sharpa model)."""
    import xml.etree.ElementTree as ET
    out = {}
    for joint in ET.parse(str(path)).getroot().findall('joint'):
        name, limit = joint.get('name'), joint.find('limit')
        if joint.get('type') == 'revolute' and limit is not None and any(
                f'_{finger}_' in name for finger in ('thumb', 'index', 'middle', 'ring', 'pinky')):
            out[name] = (float(limit.get('lower')), float(limit.get('upper')))
    return out


def check_sharpa_limits(path) -> dict:
    """Compare SHARPA_JOINT_LIMITS with the URDF at `path` (raises on any difference); returns its sha256."""
    data = Path(path).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    limits = urdf_hand_limits(path)
    want = {f'{side}{j}': v for side in ('left_', 'right_') for j, v in SHARPA_JOINT_LIMITS.items()}
    if set(limits) != set(want):
        raise ValueError(f'{path}: finger joints {sorted(set(limits) ^ set(want))} differ from SHARPA_JOINT_LIMITS')
    bad = {k: (limits[k], want[k]) for k in want if not np.allclose(limits[k], want[k], rtol=0, atol=1e-9)}
    if bad:
        raise ValueError(f'{path}: limits differ from SHARPA_JOINT_LIMITS: {bad}')
    return dict(path=str(path), sha256=digest, registered_sha256=H2_SHARPA_URDF_SHA256,
                registered=digest == H2_SHARPA_URDF_SHA256, joints=len(limits))


def _names(features: dict, column: str, width: int):
    names = (features.get(column) or {}).get('names')
    return list(names) if isinstance(names, (list, tuple)) and len(names) == width else None


def dim_layout(contract, features: dict) -> dict:
    """{'state': [...], 'action': [...]}: per value of the contract's layouts a dict(kind, column, index, name,
    range): kind 'body' | 'hand' | 'gravity' | 'token' | 'other', range the physical (lower, upper) of a hand value.
    G1: observation.state[:body_dims] body, the INSPIRE columns hand [0, 1]; H2: observation.state[:body_dims] and
    action.body_target body, observation.state[body_dims:] and action.hands hand (URDF limits by joint name)."""
    out = {}
    for key, spec in (('state', contract.state), ('action', contract.action)):
        rows = []
        for column, start, end in spec:
            width = int(np.prod((features.get(column) or {}).get('shape', [end])))
            names = _names(features, column, width)
            for j in range(start, end):
                name = names[j] if names is not None else f'{column}[{j}]'
                kind, rng = 'other', None
                if column == 'observation.state':
                    if j < contract.body_dims:
                        kind = 'body'
                    elif contract.robot == 'h2_sharpa':
                        kind = 'hand'
                elif column in BODY_COLUMNS:
                    kind = 'body'
                elif column in G1_HAND_COLUMNS:
                    kind, rng = 'hand', G1_HAND_RANGE
                elif column in H2_HAND_COLUMNS:
                    kind = 'hand'
                elif column in GRAVITY_COLUMNS:
                    kind = 'gravity'
                elif column in TOKEN_COLUMNS:
                    kind = 'token'
                if kind == 'hand' and rng is None:
                    if contract.robot != 'h2_sharpa':
                        raise ValueError(f'{column}[{j}]: no physical range for robot {contract.robot}')
                    if names is None:
                        raise ValueError(f'{column}: meta/info.json has no joint names; the Sharpa limits are matched '
                                         'by name')
                    rng = sharpa_limit(name)
                rows.append(dict(kind=kind, column=column, index=j, name=name,
                                 range=None if rng is None else [float(rng[0]), float(rng[1])]))
        out[key] = rows
    return out


def build_spec(contract, features: dict, stats: dict, rows: dict, bounds: str = 'minmax',
               const_span: float = CONST_SPAN, state_clip: float = STATE_CLIP) -> dict:
    """The `policy.extra.norm` record of a range-normalized run: per layout the bounds each value is normalized with, the constant
    values and their training values.

    stats: data.statistics of the training rows (min / max, and q01 / q99 when bounds is 'quantile', the ODE
    policies' native bounds); rows: {'state': (N, state_dim), 'action': (N, action_dim)} the training rows (for the
    constants' values, the median), or None for a report from statistics only (stats' mean as the value)."""
    if bounds not in ('minmax', 'quantile'):
        raise ValueError(f'bounds {bounds!r}')
    layout = dim_layout(contract, features)
    out = dict(version=NORM_KIND, const_span=float(const_span), state_clip=float(state_clip), bounds=bounds,
               hand_ranges=dict(g1='INSPIRE DFX6 openings and commands: [0, 1]',
                                h2_sharpa=dict(source=H2_SHARPA_URDF, sha256=H2_SHARPA_URDF_SHA256,
                                               rule='each joint\'s URDF <limit lower upper> (rad), by name')),
               const_kinds={k: list(v) for k, v in CONST_KINDS.items()})
    for key in ('state', 'action'):
        entry, dims = stats[key], layout[key]
        mn, mx = np.asarray(entry['min'], np.float64), np.asarray(entry['max'], np.float64)
        lo = np.asarray(entry['q01'] if bounds == 'quantile' else entry['min'], np.float64).copy()
        hi = np.asarray(entry['q99'] if bounds == 'quantile' else entry['max'], np.float64).copy()
        if not len(mn) == len(lo) == len(dims):
            raise ValueError(f'{key}: stats of {len(mn)} values, the contract has {len(dims)}')
        span = mx - mn
        kinds = [d['kind'] for d in dims]
        for i, d in enumerate(dims):
            if d['range'] is not None:
                lo[i], hi[i] = d['range']
        const = [i for i, k in enumerate(kinds) if k in CONST_KINDS[key] and span[i] < const_span]
        if rows is not None:
            x = np.asarray(rows[key], np.float64)
            values = np.median(x[:, const], axis=0) if const else np.zeros(0)
        else:  # a report from the dataset's statistics only (check_normalization.py): the mean stands in for the median
            values = np.asarray(entry['mean'], np.float64)[const]
        out[key] = dict(lo=lo.tolist(), hi=hi.tolist(), kind=kinds, names=[d['name'] for d in dims],
                        const_dims=const, const_values=[float(v) for v in values],
                        const_spans=[float(span[i]) for i in const])
    return out


def normalize_numpy(spec: dict, key: str, x, clip: bool = True):
    """The range normalization of physical values x (..., dim) as policies.RangeNormalizer computes it (float64; offline
    reports). The state is clipped to +-state_clip unless clip is False."""
    s = spec[key]
    lo, hi = np.asarray(s['lo'], np.float64), np.asarray(s['hi'], np.float64)
    span = hi - lo
    ignore = span < 1e-4
    span = np.where(ignore, 2.0, span)
    scale = 2.0 / span
    offset = np.where(ignore, -lo, -1.0 - scale * lo)
    y = np.asarray(x, np.float64) * scale + offset
    if key == 'state' and clip:
        y = np.clip(y, -spec['state_clip'], spec['state_clip'])
    y[..., s['const_dims']] = 0.0
    return y


def report(spec: dict, rows: dict | None = None, ranges: dict | None = None) -> dict:
    """What range normalization does on a dataset: the constant values (name, span, value), and with `rows` (physical training rows)
    the fraction of state values the +-state_clip clip changes (overall and the worst dims); with `ranges`
    ({'state': (min, max), 'action': (min, max)} of the rows) the spans of the body joints and the token values,
    which the constant rule never touches (the smallest ones, flagged when below const_span)."""
    out = {}
    for key in ('state', 'action'):
        s = spec[key]
        out[f'{key}_const'] = [dict(dim=d, name=s['names'][d], kind=s['kind'][d], span=round(sp, 6),
                                    value=round(v, 6))
                               for d, sp, v in zip(s['const_dims'], s['const_spans'], s['const_values'])]
    if rows is not None:
        y = normalize_numpy(spec, 'state', rows['state'], clip=False)
        over = np.abs(y) > spec['state_clip']
        per = over.mean(0)
        worst = np.argsort(-per)[:5]
        out['state_clip'] = dict(threshold=spec['state_clip'], fraction=float(over.mean()), rows=int(len(y)),
                                 worst=[dict(dim=int(d), name=spec['state']['names'][d], fraction=float(per[d]),
                                             absmax=float(np.abs(y[:, d]).max())) for d in worst if per[d] > 0])
    if ranges is not None:
        for key in ('state', 'action'):
            mn, mx = (np.asarray(v, np.float64) for v in ranges[key])
            span = mx - mn
            for kind in ('body', 'token'):
                dims = [i for i, k in enumerate(spec[key]['kind']) if k == kind]
                if not dims:
                    continue
                order = sorted(dims, key=lambda i: span[i])
                out[f'{key}_{kind}_spans'] = dict(
                    count=len(dims), min=float(span[order[0]]), below_const_span=[
                        dict(dim=i, name=spec[key]['names'][i], span=float(span[i])) for i in order
                        if span[i] < spec['const_span']],
                    smallest=[dict(dim=i, name=spec[key]['names'][i], span=round(float(span[i]), 6))
                              for i in order[:3]])
    return out
