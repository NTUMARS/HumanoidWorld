"""Prepare frozen B8 base layouts and spatial inputs for the policy runner (--if-missing: evaluation/tasks/g1/b8.yaml's
prepare step; the E rooms are kosmo 079 / 002, configs/examples/humanworld_kosmo_e_rooms.json)."""
import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from b8_initial_states import check_surface, digest
from b8_stain_randomization import sample_stain
from humanoid_newton.env.registry import load_task_config, task_config_path, validate_task_config
from humanoid_newton.env.seed import episode_rng
from humanoid_newton.runtime.project_catalog import REPO_ROOT, asset_metadata
from virtual_table_wipe import SurfaceStain

PLAN = REPO_ROOT / 'configs/examples/b8_generalization_plan.json'
STAIN_PROFILE = REPO_ROOT / 'configs/examples/b8_stain_randomization.json'


def instances(task, effects):
    layout = task['layout']
    tool = next(item for item in layout['add_instances'] if item['name'] == effects['tool'])
    table = next(item for item in layout['add_fixed_objects'] if item['name'] == effects['table'])
    return tool, table


def table_frame(table):
    geometry = asset_metadata(table['asset_id'])['geometry']
    rotation = Rotation.from_euler('xyz', table['rotation_deg'], degrees=True).as_matrix()
    top = table['position_m'] + rotation @ [0., 0., geometry['top_surface_z_m']]
    return dict(table_center_world_m=top, table_rotation_world=rotation,
                table_half_extents_m=np.asarray(geometry['top_m']) / 2)


def inside_bounds(xy, bounds):
    bounds = np.asarray(bounds)
    return bool(np.all((bounds[:, 0] <= xy) & (xy <= bounds[:, 1])))


def spatial_draw(case, condition, reference):
    target = condition['move']
    bounds = np.asarray(condition['offset_xy_m'])
    rng = episode_rng('b8', case['scene_seed'], 'generalization/v1/spatial/' + target)
    xy = deepcopy(reference['world_xy_m'])
    xy[target] = (xy[target] + rng.uniform(bounds[:, 0], bounds[:, 1])).round(6).tolist()
    case['move'] = target
    case['inside_training_xy_bounds'] = inside_bounds(xy[target], reference['training_world_xy_bounds_m'][target])
    return xy, reference['robot_yaw_deg'], reference['tool_yaw_deg']


def training_draw(case, reference):
    """Draw a new coupled layout within the recorded training position envelope."""
    nominal = {name: np.asarray(xy) for name, xy in reference['world_xy_m'].items()}
    rng = {name: episode_rng('b8', case['scene_seed'], f'generalization/v2/training/{name}')
           for name in nominal}
    half_range = {name: np.asarray(bounds)
                  for name, bounds in reference['training_xy_draw_half_range_m'].items()}
    yaw_range = reference['training_yaw_draw_half_range_deg']
    for attempt in range(1, 101):
        offsets = {name: rng[name].uniform(-half, half) for name, half in half_range.items()}
        robot_yaw_offset = rng['robot'].uniform(-yaw_range['robot'], yaw_range['robot'])
        tool_yaw_offset = rng['tool'].uniform(-yaw_range['tool'], yaw_range['tool'])
        rotation = Rotation.from_euler('z', robot_yaw_offset, degrees=True).as_matrix()[:2, :2]
        robot_xy = nominal['robot'] + offsets['robot']
        xy = {'robot': robot_xy}
        for name in ('tool', 'stain'):
            xy[name] = robot_xy + rotation @ (nominal[name] - nominal['robot'] + offsets[name])
        xy = {name: point.round(6).tolist() for name, point in xy.items()}
        if all(inside_bounds(point, reference['training_world_xy_bounds_m'][name])
               for name, point in xy.items()):
            case['layout_draw_attempt'] = attempt
            return (xy, round(reference['robot_yaw_deg'] + robot_yaw_offset, 6),
                    round(reference['tool_yaw_deg'] + tool_yaw_offset, 6))
    raise ValueError(f'{case["id"]} could not sample a layout within the training bounds')


def authored_layout(case, draw, base_task, base_effects, frame):
    task, effects = deepcopy(base_task), deepcopy(base_effects)
    tool, _ = instances(task, effects)
    top, rotation = frame['table_center_world_m'], frame['table_rotation_world']
    xy, robot_yaw, tool_yaw = draw
    table_xy = {name: ((np.r_[point, top[2]] - top) @ rotation)[:2].round(6).tolist()
                for name, point in xy.items()}
    task['layout']['robot_start'].update(position_xy_m=xy['robot'], yaw_deg=robot_yaw)
    tool['position_m'][:2] = xy['tool']
    tool['rotation_deg'][2] = tool_yaw
    effects['patch_center_in_table_m'] = table_xy['stain']
    validate_task_config(task, 'b8')
    check = dict(trajectory_id=case['id'], sampled={'object': {'pose': tool}}, effects_config=effects)
    margins = check_surface(check, frame, effects)
    table_yaw = Rotation.from_matrix(rotation).as_euler('xyz', degrees=True)[2]
    case.update(layout_status='reference_layout_prepared', world_xy_m=xy, table_xy_m=table_xy,
                robot_yaw_deg=robot_yaw, tool_position_m=tool['position_m'],
                tool_rotation_deg=tool['rotation_deg'], stain_center_in_table_m=table_xy['stain'],
                robot_yaw_in_table_deg=(robot_yaw - table_yaw + 180) % 360 - 180,
                tool_yaw_in_table_deg=(tool_yaw - table_yaw + 180) % 360 - 180,
                table_edge_margins_m=margins)
    return task, effects


def spatial_overlap(case, effects, reference):
    mask = SurfaceStain(effects)
    active_y, active_x = np.nonzero(mask.initial > 0)
    stain_table = np.c_[mask.x[active_y, active_x], mask.y[active_y, active_x]] + effects['patch_center_in_table_m']
    tool_table = case['table_xy_m']['tool']
    tool_basis_in_table = Rotation.from_euler('z', case['tool_yaw_in_table_deg'], degrees=True).as_matrix()[:2, :2]
    cell_half = np.asarray(effects['table_size_m']) / effects['mask_size_px'] * effects['mask_display_stride'] / 2
    extent = np.asarray(effects['tool_size_m']) * effects['visual_scale'] / 2
    delta = (stain_table - tool_table) @ tool_basis_in_table
    edge = extent[:2] + cell_half @ np.abs(tool_basis_in_table)
    initial_tool = bool(np.any(np.all(np.abs(delta) <= edge, axis=1)))
    # Use all in-plane headings at the clean set-down point.
    delta = np.maximum(np.abs(stain_table - reference['clean_set_down_table_xy_m']) - cell_half, 0)
    reference_set_down = bool(np.any(np.linalg.norm(delta, axis=1) <= np.linalg.norm(extent[:2])))
    return dict(initial_tool=initial_tool, reference_set_down=reference_set_down)


def build_cases(plan, task, effects):
    cases, layouts = [], {}
    reference = plan['spatial_reference']
    legacy_spatial = plan['schema_version'] < 3
    _, table = instances(task, effects)
    frame = table_frame(table)
    for group, spec in plan['groups'].items():
        group_cases = []
        for condition in spec['conditions']:
            scale_range = condition.get('tool_scale_range')
            if scale_range is not None:
                lower, upper = scale_range
                if not np.isfinite(scale_range).all() or not 0 < lower < upper:
                    raise ValueError(f'{condition["name"]} needs an increasing positive tool scale range')
            for _ in range(condition['count']):
                index = len(group_cases)
                seed = spec['seed_start'] + index
                case = dict(id=f'{group}{index + 1:03d}', group=group, scene_seed=seed,
                            policy_seed=seed, condition=condition['name'], status=spec['status'])
                case.update({key: condition[key] for key in ('room', 'tool_scale') if key in condition})
                if scale_range is not None:
                    rng = episode_rng('b8', seed, 'generalization/v3/tool_scale')
                    case['tool_scale'] = float(rng.uniform(lower, upper))
                if group == 'B':
                    draw = spatial_draw(case, condition, reference)
                    layout = authored_layout(case, draw, task, effects, frame)
                    case['stain_overlap'] = spatial_overlap(case, layout[1], reference)
                    if legacy_spatial and (case['inside_training_xy_bounds'] or any(case['stain_overlap'].values())):
                        raise ValueError(f'{case["id"]} violates the legacy spatial training or stain constraints')
                    layouts[case['id']] = layout
                elif plan['schema_version'] >= 2:
                    draw = training_draw(case, reference)
                    layouts[case['id']] = authored_layout(case, draw, task, effects, frame)
                group_cases.append(case)
        if len(group_cases) != spec['count']:
            raise ValueError(f'{group} condition counts do not match the group count')
        cases.extend(group_cases)
    if [case['scene_seed'] for case in cases] != list(range(200, 500)):
        raise ValueError('B8 requires the shared 200–499 scene seed allocation')
    for target in ('robot', 'tool', 'stain'):
        points = [tuple(case['world_xy_m'][target]) for case in cases if case.get('move') == target]
        if len(set(points)) != len(points):
            raise ValueError(f'Duplicate B8 {target} position')
    return cases, layouts


def prepare(plan_path, output, *, runtime=False):
    plan = json.loads(plan_path.read_text())
    task = load_task_config('b8')
    if plan['schema_version'] not in (1, 2, 3) or plan['task'] != 'b8' or plan['scene'] != task['scene']:
        raise ValueError('Expected a B8 plan for the registered B8 scene')
    profile = json.loads(STAIN_PROFILE.read_text())
    effects_path = REPO_ROOT / profile['base_effects']
    effects = json.loads(effects_path.read_text())
    reference = plan['spatial_reference']
    effects = sample_stain(effects, profile, reference['stain_pattern_seed'])
    effects['stain_randomization'].pop('center_offset_table_xy_m')
    effects['stain_color_rgb'] = reference['stain_color_rgb']
    cases, layouts = build_cases(plan, task, effects)

    runtime_inputs = None
    if runtime:
        from b8_generalization_runtime import RuntimeInputs

        output = output.resolve()
        if not output.is_relative_to(REPO_ROOT):
            raise ValueError('Runtime adapters must be prepared inside the repository')
        runtime_inputs = RuntimeInputs(plan)
    output.mkdir(parents=True, exist_ok=False)
    for case in cases:
        if case['id'] not in layouts:
            continue
        folder = output / case['id']
        folder.mkdir()
        task_config, effects_config = layouts[case['id']]
        if runtime_inputs is not None:
            runtime_inputs.prepare_case(case, task_config, effects_config, folder)
            validate_task_config(task_config, 'b8')
        task_path, stain_path = folder / 'b8.yaml', folder / 'effects.json'
        task_path.write_text(yaml.safe_dump(task_config, sort_keys=False))
        stain_path.write_text(json.dumps(effects_config, indent=2) + '\n')
        case['task_config'] = task_path.relative_to(output).as_posix()
        case['effects_config'] = stain_path.relative_to(output).as_posix()
        case['files_sha256'] = dict(task_config=digest(task_path), effects_config=digest(stain_path))
        for key in ('tool_adapter', 'posture', 'scene_definition'):
            if key in case:
                case['files_sha256'][key] = digest(output / case[key])
    provenance = (task_config_path('b8'), STAIN_PROFILE, effects_path, Path(__file__).resolve(),
                  Path(__file__).resolve().with_name('b8_initial_states.py'),
                  Path(__file__).resolve().with_name('b8_stain_randomization.py'))
    manifest = dict(plan, plan_sha256=digest(plan_path), cases=cases,
                    source_sha256={str(path.relative_to(REPO_ROOT)): digest(path) for path in provenance})
    if runtime_inputs is not None:
        manifest['runtime_prepared'] = True
        manifest['source_sha256'].update(runtime_inputs.input_hashes)
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    spatial_count = sum(case['group'] == 'B' for case in cases)
    print(f'Prepared {spatial_count} spatial layouts and {len(layouts) - spatial_count} training-range reference layouts.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, default=PLAN)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--runtime', action='store_true', help='Materialize inputs for the evaluation runner')
    parser.add_argument('--if-missing', action='store_true',
                        help='do nothing when OUTPUT/manifest.json exists and was prepared from this plan')
    args = parser.parse_args()
    manifest = args.output/'manifest.json'
    if args.if_missing and manifest.is_file():
        if json.loads(manifest.read_text()).get('plan_sha256') != digest(args.plan):
            raise SystemExit(f'{manifest} was prepared from another plan: remove {args.output} and rerun')
        print(f'{manifest}: already prepared')
        return
    prepare(args.plan, args.output, runtime=args.runtime)


if __name__ == '__main__':
    main()
