"""Freeze indexed B8 initial states controlled by one master seed.

Independent named RNG streams keep robot, tool and stain draws stable across
retries, process order, shard count and extensions of the trajectory count.
Resolved layouts use the shared task schema; no robot assets are copied.
This prepares candidates only, without running or qualifying trajectories.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from humanoid_newton.env.registry import load_task_config, task_config_path
from humanoid_newton.env.seed import check_seed, episode_rng
from humanoid_newton.runtime.project_catalog import REPO_ROOT
from b8_stain_randomization import sample_stain

ALGORITHM = 'b8_initial_states/v1'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def encoded(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def same_layout_except_tool_yaw(recorded, current, label):
    """Reuse recorded support geometry after a nominal in-plane tool rotation."""
    adjusted = copy.deepcopy(current)
    tool = next(obj for obj in adjusted['add_instances'] if obj['name'] == label)
    old_tool = next(obj for obj in recorded['add_instances'] if obj['name'] == label)
    tool['rotation_deg'][2] = old_tool['rotation_deg'][2]
    return recorded == adjusted


def stream_seed(master_seed, index, stream):
    return int(episode_rng('b8', check_seed(master_seed),
        f'{ALGORITHM}/{check_seed(index)}/{stream}').integers(0, 2**63, dtype=np.int64))


def sample_initial_state(task, regions, stain_profile, base_effects, master_seed, index):
    """One index always resolves to the same state, independent of previous draws."""
    master_seed, index = check_seed(master_seed), check_seed(index)
    seeds = {name: stream_seed(master_seed, index, name)
             for name in ('episode', 'robot', 'object', 'stain')}
    resolved = copy.deepcopy(task)
    sampled = {}
    for name in ('robot', 'object'):
        rng = episode_rng('b8', seeds[name], f'{ALGORITHM}/{name}')
        spec = regions[name]
        bounds = np.asarray(spec['position_offsets_world_xy_m'], float)
        offset = rng.uniform(bounds[:, 0], bounds[:, 1])
        yaw = float(rng.uniform(*spec['yaw_offset_deg']))
        if name == 'robot':
            pose = resolved['layout']['robot_start']
            pose['position_xy_m'] = (np.asarray(pose['position_xy_m'])+offset).tolist()
            pose['yaw_deg'] += yaw
        else:
            pose = next(o for o in resolved['layout']['add_instances'] if o['name'] == spec['label'])
            pose['position_m'][:2] = (np.asarray(pose['position_m'][:2])+offset).tolist()
            pose['rotation_deg'][2] += yaw
        sampled[name] = dict(offset_world_xy_m=offset.tolist(), yaw_offset_deg=yaw,
                             pose=copy.deepcopy(pose))
    effects = sample_stain(base_effects, stain_profile, seeds['stain'])
    return dict(trajectory_id=f'{index:03d}', trajectory_index=index, master_seed=master_seed,
                episode_seed=seeds['episode'], stream_seeds=seeds, sampled=sampled,
                task_config=resolved, effects_config=effects)


def check_surface(state, frame, base_effects):
    """Geometric containment only; no reach/collision screen or rejection sampling."""
    from virtual_table_wipe import SurfaceStain
    top = np.asarray(frame['table_center_world_m'])
    rotation = np.asarray(frame['table_rotation_world'])
    half = np.asarray(frame['table_half_extents_m'])[:2]
    pose = state['sampled']['object']['pose']
    h = np.asarray(base_effects['tool_size_m'])*base_effects['visual_scale']/2
    corners = np.array([[x, y, 0] for x in (-h[0], h[0]) for y in (-h[1], h[1])])
    world = corners@Rotation.from_euler('xyz', pose['rotation_deg'], degrees=True).as_matrix().T+pose['position_m']
    object_margin = float(np.min(half-np.max(abs((world-top)@rotation)[:, :2], axis=0)))
    effects = state['effects_config']
    surface = SurfaceStain(effects)
    yy, xx = np.nonzero(surface.initial > 0)
    xy = np.c_[surface.x[yy, xx], surface.y[yy, xx]]+effects['patch_center_in_table_m']
    # Include the displayed cell half-width, rather than checking pixel centres only.
    cell_half = np.asarray(effects['table_size_m'])/effects['mask_size_px']*effects['mask_display_stride']/2
    stain_margin = float(np.min(half-np.max(abs(xy), axis=0)-cell_half))
    if min(object_margin, stain_margin) <= 0:
        raise ValueError(f'Initial state {state["trajectory_id"]} leaves its support')
    return dict(enlarged_tool_table_edge_margin_m=object_margin,
                stain_table_edge_margin_m=stain_margin)


def prepare(profile_path, output, master_seed=None):
    profile = json.loads(profile_path.read_text())
    if profile['task'] != 'b8' or profile['schema_version'] != 1:
        raise ValueError('Expected a B8 initial-state profile version 1')
    seed = check_seed(profile['master_seed'] if master_seed is None else master_seed)
    count = check_seed(profile['target_trajectories'])
    if count == 0:
        raise ValueError('Target trajectory count must be positive')
    regions_path, stain_path = [REPO_ROOT/profile[k] for k in ('regions_profile', 'stain_profile')]
    regions, stain = [json.loads(p.read_text()) for p in (regions_path, stain_path)]
    base_path = REPO_ROOT/stain['base_effects']
    base = json.loads(base_path.read_text())
    task = load_task_config('b8')
    source = REPO_ROOT/regions['source_run']
    metadata_path, frame_path = source/'episode/metadata.json', source/'tracking_manifest.json'
    if not same_layout_except_tool_yaw(json.loads(metadata_path.read_text())['task_layout'],
                                       task['layout'], regions['object']['label']):
        raise ValueError('Current task layout differs from recorded table geometry')
    frame = json.loads(frame_path.read_text())['visual_effects']
    inputs = [profile_path, regions_path, stain_path, base_path, task_config_path('b8'),
              metadata_path, frame_path, Path(__file__), Path(__file__).with_name('b8_stain_randomization.py'),
              Path(__file__).with_name('virtual_table_wipe.py'), REPO_ROOT/'src/humanoid_newton/env/seed.py']
    source_hashes = {str(p.resolve()): digest(p) for p in inputs}
    states = [sample_initial_state(task, regions, stain, base, seed, i) for i in range(count)]
    margins = [check_surface(state, frame, base) for state in states]
    assert len({s['episode_seed'] for s in states}) == count
    assert len({encoded(s['sampled']) for s in states}) == count
    assert states[-1] == sample_initial_state(task, regions, stain, base, seed, count-1)
    output.mkdir(parents=True, exist_ok=False)
    entries, files = [], {}
    for state, margin in zip(states, margins):
        folder = output/'initial_states'/state['trajectory_id']
        folder.mkdir(parents=True)
        task_path, effects_path = folder/'b8.yaml', folder/'effects.json'
        task_path.write_text(yaml.safe_dump(state['task_config'], sort_keys=False))
        effects_path.write_text(json.dumps(state['effects_config'], indent=2)+'\n')
        entry = {k: v for k, v in state.items() if k not in ('task_config', 'effects_config')}
        entry.update(task_config=task_path.relative_to(output).as_posix(),
                     effects_config=effects_path.relative_to(output).as_posix(),
                     stain=state['effects_config']['stain_randomization'], containment=margin,
                     state_sha256=hashlib.sha256(encoded(state).encode()).hexdigest())
        entries.append(entry)
        files.update({str(p.relative_to(output)): digest(p) for p in (task_path, effects_path)})
    (output/'initial_states.jsonl').write_text(''.join(encoded(e)+'\n' for e in entries))
    profile['master_seed'] = seed
    (output/'profile.json').write_text(json.dumps(profile, indent=2)+'\n')
    assert all(digest(p) == sha for p, sha in source_hashes.items())
    report = dict(algorithm=ALGORITHM, master_seed=seed, target_trajectories=count,
        initial_states_prepared=count, trajectories_simulated=0, successful_trajectories=0,
        numpy_version=np.__version__, source_sha256=source_hashes, files_sha256=files,
        initial_states_sha256=digest(output/'initial_states.jsonl'),
        index_range=[0, count-1], stable_across_retries_order_and_shards=True,
        sampling='independent continuous uniform draws; no rejection or success filtering',
        minimum_tool_table_edge_margin_m=min(m['enlarged_tool_table_edge_margin_m'] for m in margins),
        minimum_stain_table_edge_margin_m=min(m['stain_table_edge_margin_m'] for m in margins),
        physics_steps=0, runtime_randomization_caps_changed=False,
        randomized_reach_and_wiping_coverage_validated=False,
        limits='Prepared candidates only. The fixed Kimodo tracking reference needs retargeting before randomized execution.')
    (output/'manifest.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({k: report[k] for k in ('master_seed', 'initial_states_prepared',
          'trajectories_simulated', 'minimum_tool_table_edge_margin_m', 'minimum_stain_table_edge_margin_m')}, indent=2))


def import_candidates(profile_path, candidates_path, source_states_path, output):
    """Freeze hand-selected poses verbatim, retaining indexed seeds and stain files."""
    profile = json.loads(profile_path.read_text())
    if profile.get('task') != 'b8' or profile.get('schema_version') != 1:
        raise ValueError('Expected a B8 candidate profile version 1')
    if digest(source_states_path) != profile['source_initial_states_sha256']:
        raise ValueError('Candidate source initial states changed')
    originals = {s['trajectory_id']: s for s in map(json.loads, source_states_path.read_text().splitlines())}
    candidates = list(map(json.loads, candidates_path.read_text().splitlines()))
    if [c['trajectory_index'] for c in candidates] != list(range(len(originals))):
        raise ValueError('Candidate IDs must retain the complete original index sequence')
    output.mkdir(parents=True, exist_ok=False)
    entries, files = [], {}
    for candidate in candidates:
        sid = candidate['trajectory_id']
        original = originals[sid]
        if (candidate['episode_seed'] != original['episode_seed'] or
                candidate['master_seed'] != profile['source_master_seed'] or
                candidate['source_state_sha256'] != original['state_sha256']):
            raise ValueError(f'Candidate {sid} changed its original identity')
        task = yaml.safe_load((source_states_path.parent / original['task_config']).read_text())
        task['layout']['robot_start'] = copy.deepcopy(candidate['sampled']['robot']['pose'])
        label = candidate['sampled']['object']['pose']['name']
        tool = next(i for i in task['layout']['add_instances'] if i['name'] == label)
        tool.update(copy.deepcopy(candidate['sampled']['object']['pose']))
        folder = output / 'initial_states' / sid
        folder.mkdir(parents=True)
        task_path, effects_path = folder / 'b8.yaml', folder / 'effects.json'
        task_path.write_text(yaml.safe_dump(task, sort_keys=False))
        shutil.copyfile(source_states_path.parent / original['effects_config'], effects_path)
        effects = json.loads(effects_path.read_text())
        state = dict(trajectory_id=sid, trajectory_index=candidate['trajectory_index'],
                     master_seed=candidate['master_seed'], episode_seed=candidate['episode_seed'],
                     stream_seeds=candidate['stream_seeds'], sampled=candidate['sampled'],
                     task_config=task, effects_config=effects)
        entry = {k: v for k, v in state.items() if k not in ('task_config', 'effects_config')}
        entry.update(task_config=task_path.relative_to(output).as_posix(),
                     effects_config=effects_path.relative_to(output).as_posix(), stain=original['stain'],
                     source_state_sha256=original['state_sha256'], candidate_id=candidate['candidate_id'],
                     state_sha256=hashlib.sha256(encoded(state).encode()).hexdigest())
        entries.append(entry)
        files.update({str(p.relative_to(output)): digest(p) for p in (task_path, effects_path)})
    (output / 'initial_states.jsonl').write_text(''.join(encoded(s) + '\n' for s in entries))
    shutil.copyfile(profile_path, output / 'owner_profile.json')
    shutil.copyfile(candidates_path, output / 'owner_candidates.jsonl')
    report = dict(algorithm='b8_initial_states/owner_candidates_v1',
                  master_seed=profile['source_master_seed'], target_trajectories=len(entries),
                  initial_states_prepared=len(entries), trajectories_simulated=0,
                  initial_states_sha256=digest(output / 'initial_states.jsonl'), files_sha256=files,
                  source_sha256={str(p): digest(p) for p in
                                 (profile_path, candidates_path, source_states_path, Path(__file__))},
                  sampling='selected candidate poses copied verbatim; original stains and indexed seeds retained',
                  physics_steps=0, cpu_motion_checks_performed=False,
                  status='runtime_inputs_prepared_pending_native_execution')
    (output / 'manifest.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: report[k] for k in ('master_seed', 'initial_states_prepared', 'status')}))
    return report


def couple_positions(profile_path, output):
    """Recenter the seeded stain/tool layout in each robot's forward frame.

    The optional yaw interval remaps the original robot draws before coupling.
    Original identity, stain shapes, tool yaw and height survive; this creates
    new frozen inputs, never edits recorded episodes.
    """
    profile = json.loads(profile_path.read_text())
    source = REPO_ROOT / profile['source_states']
    frame_path = REPO_ROOT / profile['table_frame']
    base_path = REPO_ROOT / profile['base_effects']
    frame = json.loads(frame_path.read_text())['visual_effects']
    base = json.loads(base_path.read_text())
    top = np.asarray(frame['table_center_world_m'], float)
    table_r = np.asarray(frame['table_rotation_world'], float)
    neutral = np.asarray(profile['neutral_robot_world_xy_m'], float)
    yaw0 = float(profile['neutral_robot_yaw_deg'])
    forward = np.array([np.cos(np.radians(yaw0)), np.sin(np.radians(yaw0))])
    old_center = (top + table_r @ np.r_[base['patch_center_in_table_m'], 0.])[:2]
    new_center = neutral + forward * profile['stain_forward_distance_m']
    shift = new_center - old_center
    originals = list(map(json.loads, source.read_text().splitlines()))
    output.mkdir(parents=True, exist_ok=False)
    entries, files = [], {}
    for original in originals:
        task = yaml.safe_load((source.parent / original['task_config']).read_text())
        effects = json.loads((source.parent / original['effects_config']).read_text())
        sampled = copy.deepcopy(original['sampled'])
        robot = task['layout']['robot_start']
        source_yaw = float(robot['yaw_deg'])
        if 'robot_yaw_offset_deg' in profile:
            old_lo, old_hi = profile['source_robot_yaw_offset_deg']
            new_lo, new_hi = profile['robot_yaw_offset_deg']
            quantile = (source_yaw-yaw0-old_lo)/(old_hi-old_lo)
            if not 0. <= quantile <= 1.:
                raise ValueError('Source robot yaw lies outside its declared interval')
            robot['yaw_deg'] = yaw0 + new_lo + quantile*(new_hi-new_lo)
            sampled['robot']['source_yaw_offset_deg'] = source_yaw-yaw0
            sampled['robot']['yaw_offset_deg'] = robot['yaw_deg']-yaw0
            sampled['robot']['pose'] = copy.deepcopy(robot)
        rp = np.asarray(robot['position_xy_m'], float)
        delta = np.radians(robot['yaw_deg'] - yaw0)
        rotation = np.array([[np.cos(delta), -np.sin(delta)],
                             [np.sin(delta), np.cos(delta)]])
        def transform(xy):
            return rp + rotation @ (np.asarray(xy) - neutral + shift)
        tool = next(i for i in task['layout']['add_instances']
                    if i['name'] == effects['tool'])
        old_tool = list(tool['position_m'][:2])
        old_stain = (top + table_r @ np.r_[effects['patch_center_in_table_m'], 0.])[:2]
        tool['position_m'][:2] = transform(old_tool).tolist()
        stain_world = transform(old_stain)
        effects['patch_center_in_table_m'] = (
            table_r.T @ (np.r_[stain_world, top[2]] - top))[:2].tolist()
        sampled['object']['pose'] = copy.deepcopy(tool)
        # The previous offset described a fixed world interval; do not mislabel it
        # as the final coupled offset. Keep the original draw separately.
        sampled['object']['source_offset_world_xy_m'] = sampled['object'].pop('offset_world_xy_m', None)
        transform_record = dict(algorithm='robot_forward_coupled_positions/v1',
            source_robot_yaw_deg=source_yaw,
            robot_heading_delta_deg=robot['yaw_deg']-yaw0,
            source_tool_world_xy_m=old_tool, source_stain_world_xy_m=old_stain.tolist(),
            stain_world_xy_m=stain_world.tolist(),
            stain_center_robot_forward_left_m=(
                Rotation.from_euler('z', -robot['yaw_deg'], degrees=True).as_matrix()[:2, :2]
                @ (stain_world-rp)).tolist(),
            neutral_recentering_world_xy_m=shift.tolist(),
            positions_coupled=True, tool_yaw_and_stain_shapes_retained=True)
        effects['stain_randomization']['position_coupling'] = copy.deepcopy(transform_record)
        state = dict(trajectory_id=original['trajectory_id'],
            trajectory_index=original['trajectory_index'], master_seed=original['master_seed'],
            episode_seed=original['episode_seed'], stream_seeds=original['stream_seeds'],
            sampled=sampled, task_config=task, effects_config=effects,
            position_coupling=transform_record)
        folder = output/'initial_states'/state['trajectory_id']
        folder.mkdir(parents=True)
        task_path, effects_path = folder/'b8.yaml', folder/'effects.json'
        task_path.write_text(yaml.safe_dump(task, sort_keys=False))
        effects_path.write_text(json.dumps(effects, indent=2)+'\n')
        entry = {k: v for k, v in state.items() if k not in ('task_config', 'effects_config')}
        entry.update(task_config=task_path.relative_to(output).as_posix(),
            effects_config=effects_path.relative_to(output).as_posix(),
            stain=effects['stain_randomization'], source_state_sha256=original['state_sha256'],
            state_sha256=hashlib.sha256(encoded(state).encode()).hexdigest())
        entries.append(entry)
        files.update({str(p.relative_to(output)): digest(p) for p in (task_path, effects_path)})
    (output/'initial_states.jsonl').write_text(''.join(encoded(s)+'\n' for s in entries))
    shutil.copyfile(profile_path, output/'profile.json')
    report = dict(algorithm='robot_forward_coupled_positions/v1',
        master_seed=originals[0]['master_seed'], target_trajectories=len(entries),
        initial_states_prepared=len(entries), trajectories_simulated=0,
        initial_states_sha256=digest(output/'initial_states.jsonl'), files_sha256=files,
        source_sha256={str(p): digest(p) for p in (profile_path, source, frame_path, base_path, Path(__file__))},
        physics_steps=0, cpu_motion_checks_performed=False,
        status='coupled_layout_inputs_prepared_pending_native_execution')
    (output/'manifest.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({k: report[k] for k in ('master_seed', 'initial_states_prepared', 'status')}))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', type=Path, default=Path('configs/examples/b8_initial_states.json'))
    parser.add_argument('--master-seed', type=int, help='Override the persisted master seed for a new plan')
    parser.add_argument('--candidate-profile', type=Path)
    parser.add_argument('--candidates', type=Path)
    parser.add_argument('--source-states', type=Path)
    parser.add_argument('--coupling-profile', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.coupling_profile:
        couple_positions(args.coupling_profile.resolve(), args.output.resolve())
    elif args.candidate_profile:
        if not args.candidates or not args.source_states:
            parser.error('--candidate-profile requires --candidates and --source-states')
        import_candidates(args.candidate_profile.resolve(), args.candidates.resolve(),
                          args.source_states.resolve(), args.output.resolve())
    else:
        prepare(args.profile.resolve(), args.output.resolve(), args.master_seed)


if __name__ == '__main__':
    main()
