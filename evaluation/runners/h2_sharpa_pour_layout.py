"""Per-seed layouts for the H2 + Sharpa pour-water data collection.

Each seed draws small offsets of the pitcher (position and yaw), the glass tumbler (position) and the robot spawn
(lateral position and yaw) around the registered placement of ``configs/examples/
h2_sonic_sharpa_ceramic_studio_pour_water.json`` from the collection profile (``configs/collect/h2_pour_water_r1.yaml``).
The expert (``h2_sharpa_pour_probe.py``) plans every move from the measured pitcher and cup poses, so the layout
only has to keep the pitcher within the right hand's validated reach band and the two containers apart. A draw is
redrawn from the seed's own stream when the centre distance or the reach band leaves the profile's limits.

The layout file holds only the sampled values and the sha256 of the registered experiment config;
``h2_sonic_sharpa_sim.apply_layout`` merges it at load time (objects, robot spawn; the review cameras stay).

    PYTHONPATH=src .venv_sim/bin/python evaluation/runners/h2_sharpa_pour_layout.py --seeds 0:20
    PYTHONPATH=src .venv_sim/bin/python evaluation/runners/h2_sharpa_pour_layout.py --seed 3 --output layout.json

Prototype code: production must not import it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PROFILE_DIR = ROOT / 'configs/collect'
KIND = 'h2_sharpa_pour_collection'


def load_profile(name_or_path) -> dict:
    """The collection profile (``configs/collect/<name>.yaml``) with its path and file sha256."""
    import yaml
    path = Path(name_or_path)
    if path.suffix not in ('.yaml', '.yml'):
        path = PROFILE_DIR / f'{name_or_path}.yaml'
    raw = path.read_bytes()
    profile = yaml.safe_load(raw)
    if profile.get('kind') != KIND or profile.get('name') != path.stem:
        raise ValueError(f'{path}: not an H2 + Sharpa pour collection profile named after its file')
    profile['path'] = str(path.resolve().relative_to(ROOT)) if path.resolve().is_relative_to(ROOT) else str(path)
    profile['sha256'] = hashlib.sha256(raw).hexdigest()
    return profile


def seed_stream(profile_name: str, seed: int) -> np.random.Generator:
    """One independent stream per (profile, seed): resampling a seed always gives the same layout."""
    digest = hashlib.sha256(f'h2_pour_water:{profile_name}:{int(seed)}'.encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], 'little'))


def _pelvis_frame(spawn_xy, yaw_deg):
    psi = math.radians(yaw_deg)
    forward = np.array([math.cos(psi), math.sin(psi)])
    right = np.array([forward[1], -forward[0]])
    return np.asarray(spawn_xy, float), forward, right


def relative_to_robot(point_xy, spawn_xy, yaw_deg) -> list[float]:
    """[forward, right] of a world point in the start pelvis frame."""
    origin, forward, right = _pelvis_frame(spawn_xy, yaw_deg)
    d = np.asarray(point_xy, float) - origin
    return [round(float(d @ forward), 4), round(float(d @ right), 4)]


def sample_layout(profile: dict, seed: int) -> dict:
    """Draw the seed's layout; raises ValueError when ``max_draws`` draws all violate the limits."""
    config_path = ROOT / profile['experiment_config']
    config_bytes = config_path.read_bytes()
    config = json.loads(config_bytes)
    ranges = profile['layout']
    instances = {item['name']: item for item in config['layout_overrides']['add_instances']}
    pitcher0 = np.asarray(instances['pitcher']['position_m'], float)
    cup0 = np.asarray(instances['cup']['position_m'], float)
    pitcher_yaw0 = float(instances['pitcher']['rotation_deg'][2])
    spawn0 = np.asarray(config['robot_spawn']['position_xy_m'], float)
    yaw0 = float(config['robot_spawn']['yaw_deg'])
    rng = seed_stream(profile['name'], seed)
    uniform = lambda pair: float(rng.uniform(*pair))  # noqa: E731
    rejected = {}
    for draw in range(int(ranges['max_draws'])):
        sampled = dict(pitcher_dxy_m=[uniform(ranges['pitcher']['dx_m']), uniform(ranges['pitcher']['dy_m'])],
                       pitcher_dyaw_deg=uniform(ranges['pitcher']['dyaw_deg']),
                       cup_dxy_m=[uniform(ranges['cup']['dx_m']), uniform(ranges['cup']['dy_m'])],
                       robot_dx_m=uniform(ranges['robot']['dx_m']), robot_dyaw_deg=uniform(ranges['robot']['dyaw_deg']))
        pitcher = pitcher0[:2] + sampled['pitcher_dxy_m']
        cup = cup0[:2] + sampled['cup_dxy_m']
        spawn = spawn0 + [sampled['robot_dx_m'], 0.]
        yaw = yaw0 + sampled['robot_dyaw_deg']
        pitcher_rel = relative_to_robot(pitcher, spawn, yaw)
        cup_rel = relative_to_robot(cup, spawn, yaw)
        distance = float(np.linalg.norm(pitcher - cup))
        reach = ranges['robot']
        reason = None
        if distance < ranges['min_centre_distance_m']:
            reason = 'containers_too_close'
        elif not (reach['pitcher_forward_m'][0] <= pitcher_rel[0] <= reach['pitcher_forward_m'][1]):
            reason = 'pitcher_forward'
        elif not (reach['pitcher_right_m'][0] <= pitcher_rel[1] <= reach['pitcher_right_m'][1]):
            reason = 'pitcher_right'
        elif not (reach['cup_forward_m'][0] <= cup_rel[0] <= reach['cup_forward_m'][1]):
            reason = 'cup_forward'
        if reason:
            rejected[reason] = rejected.get(reason, 0) + 1
            continue
        break
    else:
        raise ValueError(f'No valid layout for seed {seed} in {ranges["max_draws"]} draws: {rejected}')
    return build_layout(profile, config, config_bytes, sampled, seed, draws=draw + 1, rejected=rejected)


def corner_offsets(profile: dict, corner: int) -> dict:
    """The ``corner``-th extreme of the profile ranges (8 corners of the containers' offsets, 2 of the yaws)."""
    ranges = profile['layout']
    bits = [(corner >> k) & 1 for k in range(7)]
    return dict(pitcher_dxy_m=[ranges['pitcher']['dx_m'][bits[0]], ranges['pitcher']['dy_m'][bits[1]]],
                pitcher_dyaw_deg=ranges['pitcher']['dyaw_deg'][bits[2]],
                cup_dxy_m=[ranges['cup']['dx_m'][bits[3]], ranges['cup']['dy_m'][bits[4]]],
                robot_dx_m=ranges['robot']['dx_m'][bits[5]], robot_dyaw_deg=ranges['robot']['dyaw_deg'][bits[6]])


def build_layout(profile: dict, config: dict, config_bytes: bytes, sampled: dict, seed, *, draws=1, rejected=None) -> dict:
    instances = {item['name']: item for item in config['layout_overrides']['add_instances']}
    pitcher0 = np.asarray(instances['pitcher']['position_m'], float)
    cup0 = np.asarray(instances['cup']['position_m'], float)
    pitcher_yaw0 = float(instances['pitcher']['rotation_deg'][2])
    spawn0 = np.asarray(config['robot_spawn']['position_xy_m'], float)
    yaw0 = float(config['robot_spawn']['yaw_deg'])
    pitcher = pitcher0[:2] + sampled['pitcher_dxy_m']
    cup = cup0[:2] + sampled['cup_dxy_m']
    spawn = spawn0 + [sampled['robot_dx_m'], 0.]
    yaw = yaw0 + sampled['robot_dyaw_deg']
    pitcher_rel = relative_to_robot(pitcher, spawn, yaw)
    cup_rel = relative_to_robot(cup, spawn, yaw)
    distance = float(np.linalg.norm(pitcher - cup))
    pitcher_yaw = pitcher_yaw0 + sampled['pitcher_dyaw_deg']
    layout = dict(
        schema_version=1, kind='h2_sharpa_layout', task=profile['task'], profile=profile['name'],
        profile_sha256=profile['sha256'], seed=seed, base_config=profile['experiment_config'],
        base_config_sha256=hashlib.sha256(config_bytes).hexdigest(),
        objects=dict(pitcher=dict(position_m=[round(float(v), 5) for v in (*pitcher, pitcher0[2])],
                                  rotation_deg=[0., 0., round(pitcher_yaw, 3)]),
                     cup=dict(position_m=[round(float(v), 5) for v in (*cup, cup0[2])],
                              rotation_deg=list(instances['cup']['rotation_deg']))),
        robot_spawn=dict(position_xy_m=[round(float(v), 5) for v in spawn], yaw_deg=round(yaw, 4)),
        render={},
        derived=dict(pitcher_in_start_frame_m=pitcher_rel, cup_in_start_frame_m=cup_rel,
                     centre_distance_m=round(distance, 4),
                     # The handle points along the pitcher's -x; the robot's right axis has heading yaw - 90 deg.
                     handle_toward_robot_right_deg=round(((pitcher_yaw + 180.) - (yaw - 90.) + 180.) % 360. - 180., 3)),
        sampled={key: (np.round(value, 5).tolist() if isinstance(value, list) else round(value, 5))
                 for key, value in sampled.items()},
        draws=int(draws), rejected=rejected or {})
    return layout


def write_layout(path: Path, layout: dict) -> None:
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(layout, indent=2) + '\n')
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--profile', default='h2_pour_water_r1')
    parser.add_argument('--seed', type=int)
    parser.add_argument('--seeds', help='Range start:stop for a summary table')
    parser.add_argument('--corner', type=int, help='Write the layout of this range corner (0-127) instead of a seed')
    parser.add_argument('--output', type=Path, help='Write the --seed layout here')
    args = parser.parse_args()
    profile = load_profile(args.profile)
    if args.seeds:
        start, stop = map(int, args.seeds.split(':'))
        for seed in range(start, stop):
            layout = sample_layout(profile, seed)
            print(json.dumps(dict(seed=seed, pitcher=layout['objects']['pitcher']['position_m'][:2],
                                  pitcher_yaw=layout['objects']['pitcher']['rotation_deg'][2],
                                  cup=layout['objects']['cup']['position_m'][:2], spawn=layout['robot_spawn'],
                                  **layout['derived'], draws=layout['draws'])))
        return
    if args.corner is not None:
        config_path = ROOT / profile['experiment_config']
        config_bytes = config_path.read_bytes()
        layout = build_layout(profile, json.loads(config_bytes), config_bytes, corner_offsets(profile, args.corner),
                              f'corner{args.corner}')
    elif args.seed is None:
        parser.error('give --seed, --seeds or --corner')
    else:
        layout = sample_layout(profile, args.seed)
    if args.output:
        write_layout(args.output, layout)
    print(json.dumps(layout, indent=2))


if __name__ == '__main__':
    main()
