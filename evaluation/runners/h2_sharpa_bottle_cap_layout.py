"""Per-seed layouts for the H2 + Sharpa bottle-cap data collection.

Each seed draws a small offset of the capped bottle (bottle and cap move together, no yaw: both are axisymmetric)
and of the robot spawn (lateral position and yaw) around the registered placement of ``configs/examples/
h2_sonic_sharpa_ceramic_studio_bottle_cap.json`` from the collection profile (``configs/collect/
h2_unscrew_bottle_cap_r1.yaml``). The CaP skills (``unscrew_bottle_cap`` 0.9) plan from the measured poses; the right
claw works near its reach limit, so the bottle stays inside the validated band ahead and left of the start pelvis.

    PYTHONPATH=src .venv_sim/bin/python evaluation/runners/h2_sharpa_bottle_cap_layout.py --seeds 0:20
    PYTHONPATH=src .venv_sim/bin/python evaluation/runners/h2_sharpa_bottle_cap_layout.py --seed 3 --output layout.json

Prototype code: production must not import it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PROFILE_DIR = ROOT / 'configs/collect'
KIND = 'h2_sharpa_bottle_cap_collection'


def load_profile(name_or_path) -> dict:
    import yaml
    path = Path(name_or_path)
    if path.suffix not in ('.yaml', '.yml'):
        path = PROFILE_DIR / f'{name_or_path}.yaml'
    raw = path.read_bytes()
    profile = yaml.safe_load(raw)
    if profile.get('kind') != KIND or profile.get('name') != path.stem:
        raise ValueError(f'{path}: not an H2 + Sharpa bottle-cap collection profile named after its file')
    profile['path'] = str(path.resolve().relative_to(ROOT)) if path.resolve().is_relative_to(ROOT) else str(path)
    profile['sha256'] = hashlib.sha256(raw).hexdigest()
    return profile


def seed_stream(profile_name: str, seed: int) -> np.random.Generator:
    digest = hashlib.sha256(f'h2_unscrew_bottle_cap:{profile_name}:{int(seed)}'.encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], 'little'))


def relative_to_robot(point_xy, spawn_xy, yaw_deg) -> list[float]:
    """[forward, left] of a world point in the start pelvis frame."""
    psi = np.radians(yaw_deg)
    forward = np.array([np.cos(psi), np.sin(psi)])
    left = np.array([-forward[1], forward[0]])
    d = np.asarray(point_xy, float) - np.asarray(spawn_xy, float)
    return [round(float(d @ forward), 4), round(float(d @ left), 4)]


def build_layout(profile: dict, config: dict, config_bytes: bytes, sampled: dict, seed, *, draws=1, rejected=None) -> dict:
    instances = {item['name']: item for item in config['layout_overrides']['add_instances']}
    bottle0 = np.asarray(instances['bottle']['position_m'], float)
    cap0 = np.asarray(instances['cap']['position_m'], float)
    spawn0 = np.asarray(config['robot_spawn']['position_xy_m'], float)
    yaw0 = float(config['robot_spawn']['yaw_deg'])
    shift = np.asarray(sampled['bottle_dxy_m'], float)
    spawn = spawn0 + [sampled['robot_dx_m'], 0.]
    yaw = yaw0 + sampled['robot_dyaw_deg']
    bottle = bottle0[:2] + shift
    rel = relative_to_robot(bottle, spawn, yaw)
    return dict(
        schema_version=1, kind='h2_sharpa_layout', task=profile['task'], profile=profile['name'],
        profile_sha256=profile['sha256'], seed=seed, base_config=profile['experiment_config'],
        base_config_sha256=hashlib.sha256(config_bytes).hexdigest(),
        objects=dict(bottle=dict(position_m=[round(float(v), 5) for v in (*bottle, bottle0[2])],
                                 rotation_deg=list(instances['bottle']['rotation_deg'])),
                     cap=dict(position_m=[round(float(v), 5) for v in (*(cap0[:2] + shift), cap0[2])],
                              rotation_deg=list(instances['cap']['rotation_deg']))),
        robot_spawn=dict(position_xy_m=[round(float(v), 5) for v in spawn], yaw_deg=round(yaw, 4)),
        render={},
        derived=dict(bottle_in_start_frame_m=rel, cap_above_bottle_m=round(float(cap0[2] - bottle0[2]), 5)),
        sampled={key: (np.round(value, 5).tolist() if isinstance(value, list) else round(value, 5))
                 for key, value in sampled.items()},
        draws=int(draws), rejected=rejected or {})


def sample_layout(profile: dict, seed: int) -> dict:
    config_path = ROOT / profile['experiment_config']
    config_bytes = config_path.read_bytes()
    config = json.loads(config_bytes)
    ranges = profile['layout']
    rng = seed_stream(profile['name'], seed)
    uniform = lambda pair: float(rng.uniform(*pair))  # noqa: E731
    rejected = {}
    for draw in range(int(ranges['max_draws'])):
        sampled = dict(bottle_dxy_m=[uniform(ranges['bottle']['dx_m']), uniform(ranges['bottle']['dy_m'])],
                       robot_dx_m=uniform(ranges['robot']['dx_m']), robot_dyaw_deg=uniform(ranges['robot']['dyaw_deg']))
        layout = build_layout(profile, config, config_bytes, sampled, int(seed), draws=draw + 1, rejected=rejected)
        forward, left = layout['derived']['bottle_in_start_frame_m']
        reach = ranges['robot']
        reason = None
        if not (reach['bottle_forward_m'][0] <= forward <= reach['bottle_forward_m'][1]):
            reason = 'bottle_forward'
        elif not (reach['bottle_left_m'][0] <= left <= reach['bottle_left_m'][1]):
            reason = 'bottle_left'
        if reason:
            rejected[reason] = rejected.get(reason, 0) + 1
            continue
        return layout
    raise ValueError(f'No valid layout for seed {seed} in {ranges["max_draws"]} draws: {rejected}')


def corner_offsets(profile: dict, corner: int) -> dict:
    ranges = profile['layout']
    bits = [(corner >> k) & 1 for k in range(4)]
    return dict(bottle_dxy_m=[ranges['bottle']['dx_m'][bits[0]], ranges['bottle']['dy_m'][bits[1]]],
                robot_dx_m=ranges['robot']['dx_m'][bits[2]], robot_dyaw_deg=ranges['robot']['dyaw_deg'][bits[3]])


def write_layout(path: Path, layout: dict) -> None:
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(layout, indent=2) + '\n')
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--profile', default='h2_unscrew_bottle_cap_r1')
    parser.add_argument('--seed', type=int)
    parser.add_argument('--seeds', help='Range start:stop for a summary table')
    parser.add_argument('--corner', type=int, help='Write the layout of this range corner (0-15) instead of a seed')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    profile = load_profile(args.profile)
    if args.seeds:
        start, stop = map(int, args.seeds.split(':'))
        for seed in range(start, stop):
            layout = sample_layout(profile, seed)
            print(json.dumps(dict(seed=seed, bottle=layout['objects']['bottle']['position_m'][:2], spawn=layout['robot_spawn'],
                                  **layout['derived'], draws=layout['draws'])))
        return
    if args.corner is not None:
        raw = (ROOT / profile['experiment_config']).read_bytes()
        layout = build_layout(profile, json.loads(raw), raw, corner_offsets(profile, args.corner), f'corner{args.corner}')
    elif args.seed is None:
        parser.error('give --seed, --seeds or --corner')
    else:
        layout = sample_layout(profile, args.seed)
    if args.output:
        write_layout(args.output, layout)
    print(json.dumps(layout, indent=2))


if __name__ == '__main__':
    main()
