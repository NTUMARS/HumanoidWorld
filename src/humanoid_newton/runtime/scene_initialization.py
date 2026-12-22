"""One-shot horizontal-surface placement and geometric reach screening.

Pure configuration processing: no simulator imports or resampling during replay.
Scene builders consume the returned instances through the shared prop loader.
"""
from pathlib import Path
from copy import deepcopy
from collections import deque, Counter
import hashlib
import math
import random
import re
import secrets
import uuid

from .project_catalog import REPO_ROOT, asset_metadata, _inside, _vector


class SceneSequence:
    """Keep source templates separate from the last successfully previewed scene.

    Restore never samples. New scenes use versioned independent seed streams;
    CLI seeds define the initial scene and the subsequent sequence, not a seed
    reused on every recording. A failed candidate does not replace current.
    """

    def __init__(self, task: dict, source: dict | None, resolved: dict, options: dict | None = None):
        self.task = deepcopy(task)
        self.source = deepcopy(source)
        self.current = deepcopy(resolved)
        self.options = dict(options or {})
        self.scene_id = uuid.uuid4().hex
        self.index = 0
        self.seeds = {}
        for domain, report, option in (('objects', 'initialization', 'seed'),
                                       ('lighting', 'lighting_initialization', 'lighting_seed')):
            seed = resolved.get(report, {}).get('seed')
            if seed is None:
                seed = self.options.get(option)
            self.seeds[domain] = secrets.randbits(64) if seed is None else seed

    @property
    def can_randomize(self) -> bool:
        return self.source is not None and any(
            self.current.get(key, {}).get('enabled', False)
            for key in ('initialization', 'lighting_initialization'))

    def prepare(self, action: str) -> tuple[dict, str]:
        if action == 'restore':
            return deepcopy(self.current), self.scene_id
        if action != 'randomize' or not self.can_randomize:
            raise ValueError('New scenes require an enabled randomization configuration and source templates')
        self.index += 1
        options = dict(self.options)
        for domain, report, option in (('objects', 'initialization', 'seed'),
                                       ('lighting', 'lighting_initialization', 'lighting_seed')):
            if self.current.get(report, {}).get('enabled'):
                options[option] = int.from_bytes(hashlib.sha256(
                    f'episode_scene_v1:{domain}:{self.seeds[domain]}:{self.index}'.encode('ascii')
                ).digest()[:8], 'big')
        scene = resolve_scene_initialization(self.source, task=self.task, **options)
        return scene, uuid.uuid4().hex

    def commit(self, scene: dict, scene_id: str) -> None:
        """Commit only after the new runtime has rendered its first preview."""
        self.current, self.scene_id = deepcopy(scene), scene_id


def add_randomization_arguments(parser) -> None:
    """Shared startup options for the operator and fixed overview."""
    parser.add_argument('--seed', type=int, help='Nonnegative scene seed; omitted seeds are generated and recorded')
    parser.add_argument('--min-graspable-objects', type=int, help='Required distinct right-hand geometric candidates (N)')
    parser.add_argument('--lighting-seed', type=int, help='Independent lighting seed; otherwise derived from the scene seed')
    parser.add_argument('--no-lighting-randomization', action='store_true', help='Keep authored lighting and the original dome light')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--randomization-mode', choices=('surface', 'local'),
                       help='Surface-area sampling (A) or original-position jitter (B)')
    group.add_argument('--no-randomization', action='store_true', help='Use the original instance templates')


def _rectangle(value):
    if (not isinstance(value, list) or len(value) != 4 or
            any(type(v) not in (int, float) or not math.isfinite(v) for v in value) or
            value[0] >= value[2] or value[1] >= value[3]):
        raise ValueError(f'Invalid XY rectangle [xmin, ymin, xmax, ymax]: {value}')


def _intersect_rect(a, b):
    rect = [max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])]
    return rect if rect[0] < rect[2] and rect[1] < rect[3] else None


def _subtract_rect(rect, obstacle):
    """Return a disjoint rectangular partition of rect minus obstacle."""
    cut = _intersect_rect(rect, obstacle)
    if cut is None:
        return [rect]
    x, y, upper_x, upper_y = rect
    a, b, c, d = cut
    return [r for r in ([x, y, a, upper_y], [c, y, upper_x, upper_y],
                       [a, y, c, b], [a, d, c, upper_y]) if r[0] < r[2] and r[1] < r[3]]


def validate_randomization(scene: dict) -> None:
    """Validate placement rules against the existing physical support boxes."""
    cfg = scene.get('randomization')
    if cfg is None:
        return
    if type(cfg['enabled']) is not bool or cfg['mode'] not in ('surface', 'local'):
        raise ValueError('Invalid randomization enabled/mode')
    counts = cfg['count_range']
    if (not isinstance(counts, list) or len(counts) != 2 or
            any(type(n) is not int for n in counts) or not 0 <= counts[0] <= counts[1] <= 64):
        raise ValueError('Randomization count_range must be within [0, 64]')
    if cfg['allow_duplicates'] is not True or cfg['yaw_range_deg'] != [0, 360]:
        raise ValueError('Expected sampling with replacement and full horizontal yaw')
    if cfg['on_placement_failure'] != 'error':
        raise ValueError('Exact-count randomization requires error on placement failure')
    minimum = cfg['min_graspable_objects']
    if type(minimum) is not int or not 0 <= minimum <= counts[0]:
        raise ValueError('min_graspable_objects must be an integer between 0 and count_range minimum')
    if type(cfg['max_layout_attempts']) is not int or not 1 <= cfg['max_layout_attempts'] <= 1000:
        raise ValueError('Invalid layout retry budget')
    if type(cfg['max_attempts_per_instance']) is not int or not 1 <= cfg['max_attempts_per_instance'] <= 10000:
        raise ValueError('Invalid placement retry budget')
    for key in ('edge_margin_m', 'object_gap_m', 'contact_tolerance_m'):
        if type(cfg[key]) not in (float, int) or not math.isfinite(cfg[key]) or cfg[key] < 0:
            raise ValueError(f'Invalid randomization {key}')
    jitter = cfg['local_xy_jitter_m']
    if (not isinstance(jitter, list) or len(jitter) != 2 or
            any(type(x) not in (int, float) or not math.isfinite(x) or x < 0 for x in jitter)):
        raise ValueError('Invalid local XY jitter')
    if not scene['instances'] or len({i['asset_id'] for i in scene['instances']}) != len(scene['instances']):
        raise ValueError('Expected one original template per asset')
    boxes = {b['name']: b for b in scene.get('collision', {}).get('boxes', [])}
    supports = {b['name']: b for b in scene.get('placement_supports', [])}
    if len(supports) != len(scene.get('placement_supports', [])):
        raise ValueError('Duplicate placement support')
    names = set()
    for surface in cfg['surfaces']:
        if surface['name'] in names:
            raise ValueError('Duplicate placement surface')
        names.add(surface['name'])
        _rectangle(surface['xy_bounds_m'])
        if ('support_id' in surface) == ('collision_box' in surface):
            raise ValueError('Each surface requires exactly one physical support reference')
        if 'support_id' in surface:
            support = supports[surface['support_id']]
            _rectangle(support['xy_bounds_m'])
            lower_x, lower_y, upper_x, upper_y = support['xy_bounds_m']
            support_z = support['height_m']
        else:
            box = boxes[surface['collision_box']]
            x, y, z = box['position_m']
            hx, hy, hz = box['half_extents_m']
            lower_x, lower_y, upper_x, upper_y = x-hx, y-hy, x+hx, y+hy
            support_z = z+hz
        a, b, c, d = surface['xy_bounds_m']
        if (type(support_z) not in (int, float) or not math.isfinite(support_z) or
                a < lower_x-1e-6 or c > upper_x+1e-6 or b < lower_y-1e-6 or d > upper_y+1e-6 or
                type(surface['height_m']) not in (int, float) or
                not math.isfinite(surface['height_m']) or abs(surface['height_m']-support_z) > 1e-6):
            raise ValueError(f'Surface is outside its physical support: {surface["name"]}')
    if not names or not cfg.get('source_files'):
        raise ValueError('Placement surfaces and their source files are required')
    for i, surface in enumerate(cfg['surfaces']):
        for other in cfg['surfaces'][:i]:
            if _intersect_rect(surface['xy_bounds_m'], other['xy_bounds_m']) is not None:
                raise ValueError('Placement surfaces must not overlap')
    for exclusion in cfg['exclusions']:
        _rectangle(exclusion['xy_bounds_m'])
    navigation = cfg['navigation']
    _rectangle(navigation['floor_bounds_m'])
    for obstacle in navigation.get('fixed_obstacles', []):
        _rectangle(obstacle['local_xy_bounds_m'])
    _fixed_obstacle_bounds(scene)
    for key in ('grid_resolution_m', 'docking_distance_m'):
        value = navigation[key]
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f'Invalid navigation {key}')
    if not .01 <= navigation['grid_resolution_m'] <= .2:
        raise ValueError('Navigation resolution must be within [0.01, 0.2] m')
    if type(navigation['floor_z_m']) not in (int, float) or not math.isfinite(navigation['floor_z_m']):
        raise ValueError('Invalid navigation floor height')
    for obstacle in navigation['static_obstacles']:
        _rectangle(obstacle['xy_bounds_m'])
    names = set()
    for stance in cfg['candidate_stances']:
        if not re.fullmatch(r'[a-z][a-z0-9_]*', stance['name']) or stance['name'] in names:
            raise ValueError('Invalid or duplicate stance name')
        names.add(stance['name'])
        _vector(stance['position_m'])
        if abs(stance['position_m'][2]-navigation['floor_z_m']) > 1e-6:
            raise ValueError('Candidate stance is not on the configured floor')
        if type(stance['yaw_deg']) not in (int, float) or not math.isfinite(stance['yaw_deg']):
            raise ValueError('Invalid stance yaw')
    if not names:
        raise ValueError('At least one candidate stance is required')



def _placement_geometry(template, root, verified):
    geometry = deepcopy(asset_metadata(template['asset_id'], root)['placement'])
    if geometry['schema_version'] != 1 or geometry['base_rotation_deg'] != template['rotation_deg']:
        raise ValueError(f'Stale placement orientation: {template["asset_id"]}')
    for key in ('bounds_min_m', 'bounds_max_m', 'support_point_m'):
        _vector(geometry[key])
    if any(a >= b for a, b in zip(geometry['bounds_min_m'], geometry['bounds_max_m'])):
        raise ValueError('Invalid placement geometry bounds')
    for key in ('visual_min_z_m', 'collision_min_z_m', 'support_sphere_radius_m'):
        if type(geometry[key]) not in (int, float) or not math.isfinite(geometry[key]):
            raise ValueError(f'Invalid placement geometry {key}')
    if not 0 <= geometry['support_sphere_radius_m'] <= .001:
        raise ValueError('Invalid placement support radius')
    if not geometry.get('source_files'):
        raise ValueError('Placement geometry requires its source files')
    _record_sources(geometry['source_files'], root, verified, 'placement geometry')
    return geometry


class SceneInitializationError(ValueError):
    """A bounded search failed; report contains the reproducible failure context."""
    def __init__(self, report: dict):
        self.report = deepcopy(report)
        if 'requested_count' in report:
            detail = (f"requested={report['requested_count']}, placed={report['actual_count']}, "
                      f"geometric_candidates={report['actual_graspable_objects']}/"
                      f"{report['min_graspable_objects']}")
        else:
            detail = f"cohort={report.get('cohort_sha256', 'unknown')}"
        super().__init__(f"Scene initialization failed: {report['failure_reason']}; "
                         f"seed={report['seed']}, {detail}")


def _record_sources(sources, root, verified, description):
    """Require each source file and record its digest in the report (provenance of this run)."""
    for path in sources:
        if path not in verified:
            file = _inside(Path(root), path)
            if not file.is_file():
                raise FileNotFoundError(f'Missing {description} source: {path}')
            verified[path] = hashlib.sha256(file.read_bytes()).hexdigest()


def _yaw_xy(point, yaw):
    angle = math.radians(yaw)
    co, si = math.cos(angle), math.sin(angle)
    return [co*point[0]-si*point[1], si*point[0]+co*point[1]]


def _line_hits_box(start, end, lower, upper):
    """Slab intersection for a closed segment and an axis-aligned 2D/3D box."""
    enter, leave = 0., 1.
    for a, b, lo, hi in zip(start, end, lower, upper):
        delta = b-a
        if abs(delta) < 1e-12:
            if a < lo or a > hi:
                return False
        else:
            first, last = sorted(((lo-a)/delta, (hi-a)/delta))
            enter, leave = max(enter, first), min(leave, last)
            if enter > leave:
                return False
    return True


def _floor_segment_clear(start, end, floor, obstacles, half):
    """Sweep a conservative footprint, including both endpoints and wall clearance."""
    if any(not floor[i]+half[i] < p[i] < floor[i+2]-half[i]
           for p in (start, end) for i in range(2)):
        return False
    return not any(_line_hits_box(start, end, [r[0]-half[0], r[1]-half[1]],
                                  [r[2]+half[0], r[3]+half[1]]) for r in obstacles)


def _reach_profile(task, root, verified):
    if task is None:
        raise ValueError('Randomized initialization requires the resolved task/robot context')
    profile = deepcopy(asset_metadata(task['robot_asset'], root)['right_hand_reach_profiles'][task['hand']])
    if (profile['schema_version'] != 1 or profile['hand'] != 'right' or
            profile['mjcf_field'] != task['robot_mjcf_field'] or
            profile['config_field'] != task['robot_config_field']):
        raise ValueError('Right-hand reach profile does not match the selected robot/hand')
    _vector(profile['shoulder_from_ground_m'])
    for key in ('max_distance_m', 'body_clearance_m', 'reach_safety_margin_m',
                'arm_chain_to_wrist_m', 'wrist_to_reference_m', 'nominal_root_height_m'):
        if type(profile[key]) not in (int, float) or not math.isfinite(profile[key]) or profile[key] <= 0:
            raise ValueError(f'Invalid reach profile {key}')
    upper = profile['arm_chain_to_wrist_m']+profile['wrist_to_reference_m']-profile['reach_safety_margin_m']
    if profile['max_distance_m'] > upper+1e-9:
        raise ValueError('Reach radius exceeds measured geometric upper bound minus safety margin')
    for key in ('forward_range_m', 'lateral_range_m', 'vertical_range_m', 'body_half_extents_xy_m'):
        value = profile[key]
        if (not isinstance(value, list) or len(value) != 2 or
                any(type(x) not in (int, float) or not math.isfinite(x) for x in value)):
            raise ValueError(f'Invalid reach profile {key}')
        if key == 'body_half_extents_xy_m':
            if min(value) <= 0:
                raise ValueError('Robot footprint must be positive')
        elif value[0] >= value[1]:
            raise ValueError(f'Invalid reach interval: {key}')
    margin = profile.get('approach_clearance_m', .02)
    if type(margin) not in (int, float) or not math.isfinite(margin) or margin < 0:
        raise ValueError('Invalid geometric approach clearance')
    if not profile.get('source_files'):
        raise ValueError('Robot reach profile requires its source file list')
    for path in profile['source_files']:  # present; their digests go into the report's source_sha256
        if path not in verified:
            verified[path] = hashlib.sha256(_inside(Path(root), path).read_bytes()).hexdigest()
    return profile


def _fixed_obstacle_bounds(scene: dict) -> list:
    """Transform optional fixed-instance footprints into world XY bounds."""
    instances = list(scene.get('fixed_objects', []))
    if scene.get('articulated'):
        instances.append(scene['articulated'])
    by_name = {item['name']: item for item in instances}
    bounds = []
    for obstacle in scene['randomization']['navigation'].get('fixed_obstacles', []):
        name = obstacle['instance_name']
        if name not in by_name:
            raise ValueError(f'Unknown fixed navigation instance: {name}')
        item = by_name[name]
        _vector(item['position_m'])
        _vector(item['rotation_deg'])
        if item['rotation_deg'][:2] != [0, 0]:
            raise ValueError('Fixed navigation footprints require upright instances')
        a, b, c, d = obstacle['local_xy_bounds_m']
        corners = [_yaw_xy([x, y], item['rotation_deg'][2]) for x in (a, c) for y in (b, d)]
        x, y = item['position_m'][:2]
        bounds.append([x+min(p[0] for p in corners), y+min(p[1] for p in corners),
                       x+max(p[0] for p in corners), y+max(p[1] for p in corners)])
    return bounds


def reachable_stances(scene: dict, task: dict, profile: dict) -> dict:
    """Geometric floor connectivity and final fixed-heading docking; no locomotion policy.

    Transit uses a disk enclosing the nominal non-arm footprint, allowing turns.
    Optional navigation_payload_bounds_xy_m is an axis-aligned envelope in the
    robot base frame, including carried-object offset, not just object dimensions.
    The caller must keep it conservative as the grasp/arm posture changes.
    Docking sweeps the oriented footprint from a reachable approach point.
    """
    cfg = scene['randomization']
    navigation = cfg['navigation']
    floor = navigation['floor_bounds_m']
    obstacles = [list(o['xy_bounds_m']) for o in navigation['static_obstacles']]
    obstacles.extend(_fixed_obstacle_bounds(scene))
    spawn = task.get('robot_spawn_translation_m', [0., 0., 0.])
    _vector(spawn)
    if abs(spawn[2]-navigation['floor_z_m']) > 1e-6:
        raise ValueError('Robot spawn must be on the navigation floor')
    half = list(profile['body_half_extents_xy_m'])
    payload = task.get('navigation_payload_bounds_xy_m')
    if payload is not None:
        _rectangle(payload)
        half = [max(half[i], abs(payload[i]), abs(payload[i+2])) for i in range(2)]
    clearance = profile['body_clearance_m']
    radius = math.hypot(*half)+clearance
    transit = [radius, radius]
    info = dict(method='floor_grid_and_straight_docking_v1', floor_bounds_m=floor,
                obstacles_xy_m=obstacles, transit_radius_m=radius, spawn_m=spawn,
                reachable=[], rejected=[])
    if payload is not None:
        info.update(method='floor_grid_and_payload_docking_v1',
                    payload_bounds_xy_m=list(payload), combined_half_extents_xy_m=half)
    if not _floor_segment_clear(spawn[:2], spawn[:2], floor, obstacles, transit):
        info['failure_reason'] = 'spawn_blocked'
        return info
    resolution = navigation['grid_resolution_m']
    nx, ny = [int((floor[i+2]-floor[i])/resolution)+1 for i in range(2)]
    if nx*ny > 100000:
        raise ValueError('Navigation grid exceeds 100000 cells')
    def point(cell):
        return [floor[0]+cell[0]*resolution, floor[1]+cell[1]*resolution]
    def nearest(p):
        return tuple(round((p[i]-floor[i])/resolution) for i in range(2))
    start = nearest(spawn)
    if not _floor_segment_clear(spawn[:2], point(start), floor, obstacles, transit):
        info['failure_reason'] = 'spawn_grid_connection_blocked'
        return info
    parents, queue = {start: None}, deque([start])
    while queue:
        cell = queue.popleft()
        for dx, dy in ((1, 0), (0, 1), (-1, 0), (0, -1)):
            neighbor = (cell[0]+dx, cell[1]+dy)
            if (neighbor in parents or not 0 <= neighbor[0] < nx or not 0 <= neighbor[1] < ny):
                continue
            if _floor_segment_clear(point(cell), point(neighbor), floor, obstacles, transit):
                parents[neighbor] = cell
                queue.append(neighbor)
    for stance in cfg['candidate_stances']:
        position, yaw = stance['position_m'], stance['yaw_deg']
        co, si = abs(math.cos(math.radians(yaw))), abs(math.sin(math.radians(yaw)))
        oriented = [co*half[0]+si*half[1]+clearance, si*half[0]+co*half[1]+clearance]
        offset = _yaw_xy([navigation['docking_distance_m'], 0.], yaw)
        approach = [position[i]-offset[i] for i in range(2)]
        cell = nearest(approach)
        reason = None
        if not _floor_segment_clear(approach, position[:2], floor, obstacles, oriented):
            reason = 'docking_or_stance_blocked'
        elif cell not in parents or not _floor_segment_clear(point(cell), approach, floor, obstacles, transit):
            reason = 'approach_unreachable'
        if reason:
            info['rejected'].append(dict(name=stance['name'], reason=reason))
            continue
        route = []
        while cell is not None:
            route.append(point(cell))
            cell = parents[cell]
        route.reverse()
        info['reachable'].append(dict(**stance, approach_xy_m=approach,
                                      path_xy_m=[spawn[:2], *route, approach, position[:2]]))
    return info


def geometric_grasp_stances(item: dict, instances: list, stances: list, profile: dict) -> list:
    """Right-hand reference-point envelope and simple clutter-line clearance, not IK."""
    target = item['placement']['grasp_reference_m']
    matches = []
    for stance in stances:
        yaw = stance['yaw_deg']
        offset = _yaw_xy(profile['shoulder_from_ground_m'], yaw)
        shoulder = [stance['position_m'][0]+offset[0], stance['position_m'][1]+offset[1],
                    stance['position_m'][2]+profile['shoulder_from_ground_m'][2]]
        delta = [target[i]-shoulder[i] for i in range(3)]
        local = [*_yaw_xy(delta, -yaw), delta[2]]
        if sum(v*v for v in local) > profile['max_distance_m']**2:
            continue
        if any(not profile[key][0] <= value <= profile[key][1] for key, value in zip(
                ('forward_range_m', 'lateral_range_m', 'vertical_range_m'), local)):
            continue
        blocked = False
        for other in instances:
            if other['name'] == item['name']:
                continue
            bounds = other['placement']['world_bounds_m']
            margin = profile.get('approach_clearance_m', .02)
            if _line_hits_box(shoulder, target, [x-margin for x in bounds[0]],
                              [x+margin for x in bounds[1]]):
                blocked = True
                break
        if not blocked:
            matches.append(stance['name'])
    return matches


def _candidate_instance(template, geometry, index, yaw, cfg, occupied, rng):
    """One geometry-bounded placement draw; retries may choose a new asset and yaw."""
    item = deepcopy(template)
    low, high = geometry['bounds_min_m'], geometry['bounds_max_m']
    radius = geometry['support_sphere_radius_m']
    corners = [_yaw_xy([x, y], yaw) for x in (low[0], high[0]) for y in (low[1], high[1])]
    x0, y0 = min(p[0] for p in corners)-radius, min(p[1] for p in corners)-radius
    x1, y1 = max(p[0] for p in corners)+radius, max(p[1] for p in corners)+radius
    edge, gap = cfg['edge_margin_m'], cfg['object_gap_m']
    free = []
    for surface in cfg['surfaces']:
        a, b, c, d = surface['xy_bounds_m']
        rect = [a+edge-x0, b+edge-y0, c-edge-x1, d-edge-y1]
        if rect[0] >= rect[2] or rect[1] >= rect[3]:
            continue
        pieces = [rect]
        obstacles = [(e['xy_bounds_m'], edge) for e in cfg['exclusions']]
        obstacles += [(rect, gap) for rect in occupied]
        for obstacle, margin in obstacles:
            a, b, c, d = obstacle
            blocked = [a-margin-x1, b-margin-y1, c+margin-x0, d+margin-y0]
            pieces = [part for rect in pieces for part in _subtract_rect(rect, blocked)]
        free.extend((surface, rect) for rect in pieces)
    if not free:
        return None
    if cfg['mode'] == 'surface':
        weights = [(r[2]-r[0])*(r[3]-r[1]) for _, r in free]
        surface, rect = rng.choices(free, weights=weights, k=1)[0]
        position = [rng.uniform(rect[0], rect[2]), rng.uniform(rect[1], rect[3])]
    else:
        original = template['position_m']
        position = [original[i]+rng.uniform(-cfg['local_xy_jitter_m'][i], cfg['local_xy_jitter_m'][i])
                    for i in range(2)]
        surface = next((s for s, r in free if r[0] <= position[0] <= r[2] and r[1] <= position[1] <= r[3]), None)
        if surface is None:
            return None
    support_z = min(geometry['visual_min_z_m'], geometry['collision_min_z_m'])
    item['name'] = f'{template["name"]}_instance_{index:03d}'
    angles = template['rotation_deg']
    item['rotation_deg'] = [angles[0], angles[1], (angles[2]+yaw) % 360.]
    item['position_m'] = [*position, surface['height_m']-support_z]
    center = _yaw_xy([(low[i]+high[i])/2 for i in range(2)], yaw)
    reference = [position[0]+center[0], position[1]+center[1], item['position_m'][2]+(low[2]+high[2])/2]
    bounds = [[position[0]+x0, position[1]+y0, surface['height_m']],
              [position[0]+x1, position[1]+y1, item['position_m'][2]+high[2]]]
    item['placement'] = dict(surface=surface['name'], yaw_deg=yaw, geometry=geometry,
                             grasp_reference_m=reference, world_bounds_m=bounds)
    return item


def _resolve_object_initialization(scene: dict, *, task: dict | None = None, seed: int | None = None,
                                 mode: str | None = None, enabled: bool | None = None,
                                 min_graspable_objects: int | None = None, repo_root=REPO_ROOT) -> dict:
    """Resolve one exact-count scene with a right-hand geometric quota before GPU startup."""
    result = deepcopy(scene)
    if 'initialization' in result:
        raise ValueError('Scene is already resolved; reuse its recorded instances')
    if seed is not None and (type(seed) is not int or not 0 <= seed < 2**64):
        raise ValueError('Scene seed must be an integer in [0, 2**64)')
    if 'randomization' not in result:
        if mode is not None or seed is not None or enabled is True or min_graspable_objects is not None:
            raise ValueError('This scene has no randomization configuration')
        return result
    cfg = result['randomization']
    if mode is not None:
        cfg['mode'], cfg['enabled'] = mode, True
    if enabled is not None:
        cfg['enabled'] = enabled
    if min_graspable_objects is not None:
        cfg['min_graspable_objects'] = min_graspable_objects
    validate_randomization(result)
    templates = deepcopy(result['instances'])
    reserved_names = {item['name'] for item in result.get('fixed_objects', [])}
    if result.get('articulated'):
        reserved_names.add(result['articulated']['name'])
    report = dict(algorithm='horizontal_surface_placement_v3', status='disabled' if not cfg['enabled'] else 'running',
                  enabled=cfg['enabled'], mode=cfg['mode'], seed=None, requested_count=len(templates),
                  actual_count=len(templates), min_graspable_objects=cfg['min_graspable_objects'],
                  actual_graspable_objects=0, graspability_method='right_hand_geometry_only',
                  dropped=[], rejections={}, failed_layouts=[], total_candidate_attempts=0)
    result['initialization'] = report
    if not cfg['enabled']:
        return result
    report['seed'] = secrets.randbits(64) if seed is None else seed
    rng = random.Random(report['seed'])
    required = report['requested_count'] = rng.randint(*cfg['count_range'])
    minimum = cfg['min_graspable_objects']
    report['actual_count'] = 0
    verified = {}
    _record_sources(cfg['source_files'], repo_root, verified, 'placement surfaces')
    profile = _reach_profile(task, repo_root, verified)
    navigation = reachable_stances(result, task, profile)
    report.update(robot_asset=task['robot_asset'], hand_profile=task['hand'],
                  reach_profile=profile, navigation=navigation)
    if navigation.get('failure_reason') or (minimum > 0 and not navigation['reachable']):
        report.update(status='error', failure_reason=navigation.get('failure_reason', 'no_reachable_stances'))
        raise SceneInitializationError(report)
    geometries = {}
    for template in templates:
        geometry = _placement_geometry(template, repo_root, verified)
        difference = geometry['collision_min_z_m']-geometry['visual_min_z_m']
        if -difference > cfg['contact_tolerance_m'] or (difference > cfg['contact_tolerance_m'] and
                                                        geometry['support_sphere_radius_m'] == 0):
            raise ValueError(f'Visual/collision support mismatch: {template["asset_id"]}')
        geometries[template['asset_id']] = geometry
    report['source_sha256'] = dict(sorted(verified.items()))
    rejections = Counter()
    for layout_attempt in range(1, cfg['max_layout_attempts']+1):
        placed, occupied = [], []
        for index in range(required):
            for attempt in range(1, cfg['max_attempts_per_instance']+1):
                report['total_candidate_attempts'] += 1
                template, yaw = rng.choice(templates), rng.uniform(0., 360.)
                item = _candidate_instance(template, geometries[template['asset_id']], index, yaw,
                                           cfg, occupied, rng)
                if item is None:
                    rejections['no_valid_placement'] += 1
                    continue
                if item['name'] in reserved_names:
                    rejections['fixed_instance_name_conflict'] += 1
                    continue
                trial = [*placed, item]
                certificates = [geometric_grasp_stances(i, trial, navigation['reachable'], profile) for i in trial]
                # First reserve N targets; subsequent clutter must preserve the quota.
                if sum(bool(c) for c in certificates) < min(minimum, index+1):
                    rejections['insufficient_geometric_candidates'] += 1
                    continue
                for other, stances in zip(trial, certificates):
                    other['placement'].update(geometric_graspable=bool(stances), reachable_stance_ids=stances)
                item['placement']['attempts'] = attempt
                placed.append(item)
                bounds = item['placement']['world_bounds_m']
                occupied.append([*bounds[0][:2], *bounds[1][:2]])
                break
            else:
                break
        report.update(layout_attempts=layout_attempt, actual_count=len(placed),
                      actual_graspable_objects=sum(i['placement']['geometric_graspable'] for i in placed),
                      rejections=dict(rejections))
        if len(placed) == required and report['actual_graspable_objects'] >= minimum:
            result['instances'] = placed
            report['status'] = 'pass'
            return result
        report['failed_layouts'].append(dict(attempt=layout_attempt, placed=len(placed),
                                             geometric_candidates=report['actual_graspable_objects']))
    report.update(status='error', failure_reason='layout_retry_budget_exhausted', partial_instances=placed)
    raise SceneInitializationError(report)


def validate_lighting_randomization(scene: dict) -> None:
    """Validate a reusable, world-space dome and rectangular light rig."""
    cfg = scene.get('lighting_randomization')
    if cfg is None:
        return
    if cfg.get('schema_version') != 1 or type(cfg.get('enabled')) is not bool:
        raise ValueError('Invalid lighting_randomization schema or enabled flag')
    lights = cfg.get('lights')
    if not isinstance(lights, list) or not 1 <= len(lights) <= 8:
        raise ValueError('Lighting requires 1 to 8 light definitions')
    names = set()
    for light in lights:
        name = light.get('name', '')
        if not re.fullmatch(r'[a-z][a-z0-9_]*', name) or name in names:
            raise ValueError('Invalid or duplicate light name')
        names.add(name)
        if light.get('type') not in ('dome', 'rect'):
            raise ValueError('Supported light types are dome and rect')
        ranges = {'intensity_range': (0., 1e6), 'temperature_range_k': (1000., 10000.)}
        if light['type'] == 'rect':
            _vector(light['position_m'])
            ranges.update(width_range_m=(.01, 10.), height_range_m=(.01, 10.))
            rotation = light.get('rotation_range_deg')
            if not isinstance(rotation, list) or len(rotation) != 3:
                raise ValueError('Rect light requires three XYZ rotation ranges')
            for index in range(3):
                ranges[f'rotation_{index}'] = (-360., 360.)
        for key, (lower, upper) in ranges.items():
            values = (light['rotation_range_deg'][int(key[-1])]
                      if key.startswith('rotation_') else light.get(key))
            if (not isinstance(values, list) or len(values) != 2 or
                    any(type(v) not in (int, float) or not math.isfinite(v) for v in values) or
                    not lower <= values[0] <= values[1] <= upper):
                raise ValueError(f'Invalid light {name} {key}')


def resolve_scene_initialization(scene: dict, *, task: dict | None = None, seed: int | None = None,
                                 mode: str | None = None, enabled: bool | None = None,
                                 min_graspable_objects: int | None = None, lighting_seed: int | None = None,
                                 lighting_enabled: bool | None = None, repo_root=REPO_ROOT) -> dict:
    """Sample layout and lighting once, using separate deterministic RNG streams.

    An explicit lighting seed varies illumination without consuming layout RNG.
    Otherwise derive it from the resolved layout seed using a versioned SHA-256
    namespace. Record actual light parameters for replay, not just seeds.
    """
    if 'lighting_initialization' in scene:
        raise ValueError('Scene is already resolved; reuse its recorded lights')
    if lighting_seed is not None and (type(lighting_seed) is not int or not 0 <= lighting_seed < 2**64):
        raise ValueError('Lighting seed must be an integer in [0, 2**64)')
    if lighting_enabled is not None and type(lighting_enabled) is not bool:
        raise ValueError('Invalid lighting enabled override')
    validate_lighting_randomization(scene)
    if 'lighting_randomization' not in scene and (lighting_seed is not None or lighting_enabled is True):
        raise ValueError('This scene has no lighting randomization configuration')
    result = _resolve_object_initialization(scene, task=task, seed=seed, mode=mode,
        enabled=enabled, min_graspable_objects=min_graspable_objects, repo_root=repo_root)
    cfg = result.get('lighting_randomization')
    if cfg is None:
        return result
    active = cfg['enabled'] if lighting_enabled is None else lighting_enabled
    cfg['enabled'] = active
    report = dict(algorithm='usd_lighting_v1', enabled=active, seed=None,
                  status='pass' if active else 'disabled', lights=[],
                  authored_light_policy='replace' if active else 'preserve')
    result['lighting_initialization'] = report
    if not active:
        return result
    if lighting_seed is None:
        parent_seed = result.get('initialization', {}).get('seed')
        if parent_seed is None:
            parent_seed = seed if seed is not None else secrets.randbits(64)
        lighting_seed = int.from_bytes(hashlib.sha256(
            f'lighting_v1:{parent_seed}'.encode('ascii')).digest()[:8], 'big')
    report['seed'] = lighting_seed
    rng = random.Random(lighting_seed)
    for definition in cfg['lights']:
        light = dict(name=definition['name'], type=definition['type'],
                     intensity=rng.uniform(*definition['intensity_range']),
                     temperature_k=rng.uniform(*definition['temperature_range_k']))
        if light['type'] == 'rect':
            light.update(position_m=list(definition['position_m']),
                rotation_deg=[rng.uniform(*limits) for limits in definition['rotation_range_deg']],
                width_m=rng.uniform(*definition['width_range_m']),
                height_m=rng.uniform(*definition['height_range_m']), normalize=True)
        report['lights'].append(light)
    return result
