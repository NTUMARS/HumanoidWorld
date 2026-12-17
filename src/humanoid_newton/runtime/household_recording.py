"""Frozen household evidence, streaming replay and ordinary recording import.

Files are sidecars inside the existing episode. Evaluation never overwrites
recorded data, imports code from metadata or starts another physics simulation.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

from .household_checker import HouseholdTaskChecker
from .household_bindings import prepare_task_binding, resolve_native_binding
from .project_catalog import REPO_ROOT, _read, load_household_task
from .task_audit import encoded

STATIC_FIELDS = ('body_labels', 'joint_labels', 'shape_labels', 'shape_body', 'joint_q_start', 'joint_qd_start',
                 'body_pose_convention', 'body_velocity_convention')


def prepare_evaluation(task_id, scene_id, binding_path=None, *, parameters=None, repo_root=REPO_ROOT, scene=None):
    task = load_household_task(task_id, repo_root)
    if not task.get('checker'):
        raise ValueError('Household task has no implemented checker: '+task_id)
    binding = prepare_task_binding(task_id, scene_id, binding_path, repo_root=repo_root, scene=scene)
    selected_parameters = {**binding.get('episode_parameters', {}), **(parameters or {})}
    configuration = dict(task=task, binding=binding, parameters=selected_parameters, scene_id=scene_id)
    # Validate without requiring a simulator or pretending absent bindings exist.
    checker = HouseholdTaskChecker(task, binding, parameters=selected_parameters)
    configuration['configuration_gaps'] = checker.configuration_gaps
    return configuration


def add_evaluation_arguments(parser):
    parser.add_argument('--evaluation-task', help='Registered household task ID; records native evidence')
    parser.add_argument('--task-seed', type=int, help='Episode seed for the task randomization levels')
    parser.add_argument('--task-levels', nargs='+', default=[], metavar='LEVEL',
                        help='Randomization levels, combined: L0 appearance, L1 object poses, L2 work-surface height, '
                             'L3 robot start; e.g. "L1 L2" or "L1+L2"')
    parser.add_argument('--evaluation-binding', type=Path, help='Explicit task/scene native binding JSON or YAML')
    parser.add_argument('--target-count', type=int, help='Required number of distinct objects for b2')
    parser.add_argument('--target-object-ids', nargs='+', help='Fixed required object IDs for b1')


def evaluation_scene(scene, args):
    """The scene with the evaluated household task's own object layout (``scene_layouts``) applied, and with
    ``--task-seed``/``--task-levels`` its randomization levels (``task_randomization``)."""
    if not getattr(args, 'evaluation_task', None):
        if getattr(args, 'task_levels', None) or getattr(args, 'task_seed', None) is not None:
            raise ValueError('--task-seed/--task-levels require --evaluation-task')
        return scene
    task = load_household_task(args.evaluation_task)
    from .task_randomization import parse_levels
    levels = parse_levels(getattr(args, 'task_levels', None) or [])
    seed = getattr(args, 'task_seed', None)
    if levels or seed is not None:
        if seed is None:
            raise ValueError('--task-levels requires --task-seed')
        from .task_randomization import resolve_task_episode
        return resolve_task_episode(scene, task, seed=seed, levels=levels)
    from .task_scene_layout import apply_task_scene_layout
    return apply_task_scene_layout(scene, task)


def attach_evaluation(task, scene, args):
    if getattr(args, 'no_online_evaluation', False):
        if not args.evaluation_task:
            raise ValueError('--no-online-evaluation requires --evaluation-task to select the layout')
        if args.evaluation_binding or args.target_count is not None or args.target_object_ids is not None:
            raise ValueError('Binding/count options cannot be used with --no-online-evaluation')
        task.pop('household_evaluation', None)
        return
    if not args.evaluation_task:
        if args.evaluation_binding or args.target_count is not None or args.target_object_ids is not None:
            raise ValueError('Household binding/count options require --evaluation-task')
        return
    parameters = {k: v for k, v in dict(target_count=args.target_count, target_object_ids=args.target_object_ids).items() if v is not None}
    task['household_evaluation'] = prepare_evaluation(args.evaluation_task, scene['id'],
        args.evaluation_binding, parameters=parameters, scene=scene)


class HouseholdEvidenceWriter:
    def __init__(self, episode, configuration, initial_snapshot, *, scene=None):
        self.episode = Path(episode)
        self.configuration = deepcopy(configuration)
        self.configuration['binding'] = resolve_native_binding(configuration['binding'], initial_snapshot)
        self.checker = HouseholdTaskChecker(self.configuration['task'], self.configuration['binding'],
                                            parameters=self.configuration.get('parameters'))
        self.configuration['configuration_gaps'] = self.checker.configuration_gaps
        self.static = {key: initial_snapshot[key] for key in STATIC_FIELDS if key in initial_snapshot}
        self.header = dict(schema_version=1, format='household_evidence_v1',
            configuration=self.configuration, scene=deepcopy(scene), static=self.static,
            initial_snapshot=initial_snapshot,
            configuration_sha256=hashlib.sha256(encoded(self.configuration).encode()).hexdigest())
        paths = [self.episode/name for name in ('household_metadata.json', 'household_evidence.jsonl',
                 'household_events.jsonl', 'household_result.json')]
        if any(path.exists() for path in paths):
            raise FileExistsError('Household evidence already exists in this episode')
        with paths[0].open('x') as f:
            f.write(encoded(self.header)+'\n')
        self.stream = paths[1].open('x')
        try:
            self.events = paths[2].open('x')
        except BaseException:
            self.stream.close()
            raise
        self.samples = 0
        self.closed = False

    def append(self, snapshot):
        if self.closed:
            raise RuntimeError('Evidence stream is closed')
        for key, value in self.static.items():
            if snapshot.get(key) != value:
                raise ValueError('Native identity layout changed within an episode: '+key)
        # Ensure serializability before updating temporal state.
        data = encoded({k: v for k, v in snapshot.items() if k not in STATIC_FIELDS})
        result = self.checker.update(snapshot)
        self.stream.write(data+'\n')
        for event in result['events']:
            self.events.write(encoded(event)+'\n')
        self.samples += 1
        return result

    def close(self, error=None):
        if self.closed:
            return
        self.closed = True
        try:
            self.stream.close()
        finally:
            self.events.close()
        result = self.checker.finish()
        result.update(samples=self.samples, recording_error=error)
        if error:
            result.update(success=None, status='insufficient_evidence')
        with (self.episode/'household_result.json').open('x') as f:
            f.write(encoded(result)+'\n')
        return result


def evaluate_trajectory(episode, *, configuration=None):
    """Recompute raw records using a fresh checker, optionally with explicit new rules."""
    episode = Path(episode)
    path = episode/'household_metadata.json'
    if path.exists():
        header = _read(path)
        if header.get('format') != 'household_evidence_v1' or header.get('schema_version') != 1:
            raise ValueError('Unsupported household evidence format')
        frozen = header['configuration']
        if hashlib.sha256(encoded(frozen).encode()).hexdigest() != header['configuration_sha256']:
            raise ValueError('Frozen household configuration checksum mismatch')
        selected = configuration or frozen
        if selected['scene_id'] != frozen['scene_id'] or selected['task']['id'] != frozen['task']['id']:
            raise ValueError('Rescoring must retain task and scene identity')
        checker = HouseholdTaskChecker(selected['task'], selected['binding'], parameters=selected.get('parameters'))
        count = 0
        with (episode/'household_evidence.jsonl').open() as f:
            for line in f:
                record = json.loads(line)
                if set(record) & set(STATIC_FIELDS):
                    raise ValueError('Per-frame evidence must not override frozen native identities')
                checker.update(dict(header['static'], **record))
                count += 1
        result = checker.finish()
        result.update(samples=count, recording_error=None)
        recorded_path = episode/'household_result.json'
        if recorded_path.exists():
            recorded = _read(recorded_path)
            result['recording_error'] = recorded.get('recording_error')
            if result['recording_error']:
                result.update(success=None, status='insufficient_evidence')
            if configuration is None and result != recorded:
                raise ValueError('Offline household evaluation differs from recorded online report')
        else:
            result.update(success=None, status='insufficient_evidence', recording_error='recording_not_finalized')
        return result
    if configuration is None:
        raise ValueError('Ordinary recordings require explicit task/scene evaluation configuration')
    meta = _read(episode/'metadata.json')
    scene = meta.get('scene', {})
    if scene.get('id') != configuration['scene_id']:
        raise ValueError('Ordinary recording and evaluation scene differ')
    checker = HouseholdTaskChecker(configuration['task'], configuration['binding'], parameters=configuration.get('parameters'))
    layout = meta.get('joint_layout', {})
    count = duplicates = 0
    previous = None
    with (episode/'states.jsonl').open() as f:
        for line in f:
            record = json.loads(line)
            snapshot = dict(body_labels=meta.get('body_labels', []), joint_labels=layout.get('labels', []),
                joint_q_start=layout.get('q_start', []), step=record['sequence'], sim_time_s=record['sim_time'],
                **{key: record[key] for key in ('body_q', 'joint_q', 'joint_qd') if key in record})
            if previous and (snapshot['step'], snapshot['sim_time_s']) == (previous['step'], previous['sim_time_s']):
                if snapshot != previous:
                    raise ValueError('Conflicting paused samples')
                duplicates += 1
                continue
            checker.update(snapshot)
            previous = snapshot
            count += 1
    result = checker.finish()
    result.update(samples=count, duplicate_paused_samples=duplicates, evidence_format='ordinary_recording',
                  recording_error=None)
    summary_path = episode/'summary.json'
    if not summary_path.exists() or not _read(summary_path).get('closed_cleanly', False):
        result.update(success=None, status='insufficient_evidence', recording_error='recording_not_finalized_cleanly')
    return result
