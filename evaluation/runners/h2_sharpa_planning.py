"""Measured H2 adapter for the existing isolated cuRobo arm service.

This prototype contains no solver, robot conversion or scene builder. A cold
plan explicitly pauses physics while keeping the native state/reference
channels alive; this is not a continuously realtime episode.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import threading
import time

import numpy as np
from scipy.spatial.transform import Rotation

from humanoid_newton.expert.reach import (
    Box, collision_boxes, collision_shapes, native_state, planning_snapshot,
)
from humanoid_newton.planning.arm_client import CuroboArmClient
from humanoid_newton.planning.arm_request import digest, resolve_arm_planner
from humanoid_newton.runtime.project_catalog import REPO_ROOT, _read, asset_file


class PlanningStopped(RuntimeError):
    fatal_planning_error = True


class PlanningInfrastructureError(RuntimeError):
    """The run must terminate; this is not a recoverable unreachable grasp."""
    fatal_planning_error = True


class PlanningPause:
    """Freeze physics, repeat the exact LowState, and account only paused wall time.

    The caller remains the only physics thread. The heartbeat publishes the
    same immutable LowState object and never changes its tick. The runner must
    continue refreshing the same producer's held H2 reference during the pause.
    """

    def __init__(self, sim, pacer, publisher, low_state, directory, *, clock=time.monotonic,
                 wall_clock=time.time, heartbeat_s=.05):
        self.sim, self.pacer, self.publisher, self.low_state = sim, pacer, publisher, low_state
        self.directory = Path(directory)
        self.clock, self.wall_clock = clock, wall_clock
        self.heartbeat_s = heartbeat_s
        self.records = []
        self.total_wall_s = 0.
        self._heartbeat_errors = None

    def _write(self, value):
        path = self.directory / 'planning_pause.json'
        temporary = path.with_suffix('.tmp')
        temporary.write_text(json.dumps(value, indent=2) + '\n')
        temporary.replace(path)

    def state_hash(self):
        h = hashlib.sha256()
        for value in (self.sim.state.joint_q.numpy(), self.sim.state.joint_qd.numpy(),
                      self.sim.state.body_q.numpy()):
            h.update(np.asarray(value).tobytes())
        return h.hexdigest()

    def health_check(self):
        """Surface relay transport faults while a slow GPU request is pending."""
        if self._heartbeat_errors:
            raise PlanningInfrastructureError('Planning LowState heartbeat failed') from self._heartbeat_errors[0]
        check = getattr(self.publisher, 'check', None)
        if check is not None:
            try:
                if check() is False:
                    raise RuntimeError('Dedicated LowState relay returned false health')
            except Exception as error:
                raise PlanningInfrastructureError('Dedicated LowState relay failed') from error

    @staticmethod
    def _validate_relay_ack(receipt, stage, mode, tick, payload_sha256):
        if (not isinstance(receipt, dict) or receipt.get('stage') != stage
                or receipt.get('mode') != mode or receipt.get('tick') != tick
                or receipt.get('payload_sha256') != payload_sha256):
            raise PlanningInfrastructureError('LowState relay acknowledgement differs from the immutable paused packet')
        if (type(receipt.get('write_count')) is not int or receipt['write_count'] < 1
                or receipt.get('write_false_count') != 0):
            raise PlanningInfrastructureError('LowState relay did not acknowledge successful DDS writes')

    @contextmanager
    def __call__(self, stage):
        start, start_wall = self.clock(), self.wall_clock()
        initial_hash = self.state_hash()
        record = dict(stage=stage, active=True, start_wall_time_s=start_wall,
            start_monotonic_s=start, physics_step_start=self.pacer.steps,
            sim_time_start_s=self.sim.elapsed, low_state_tick_start=int(self.low_state.tick),
            state_sha256_start=initial_hash, heartbeat_period_s=self.heartbeat_s,
            continuous_realtime=False)
        stop, errors = threading.Event(), []
        self._heartbeat_errors = errors
        relay = (callable(getattr(self.publisher, 'begin_pause', None))
                 and callable(getattr(self.publisher, 'end_pause', None)))
        record['publisher_mode'] = 'dedicated_relay' if relay else 'thread_fallback'
        thread = None
        start_receipt = end_receipt = None
        relay_error = None
        writes = dict(write_count=0, write_false_count=0, max_write_gap_s=0., last_write_monotonic_s=None)

        def heartbeat():
            try:
                while not stop.is_set():
                    result = self.publisher.Write(self.low_state)
                    now = self.clock()
                    if result is not None and not bool(result):
                        writes['write_false_count'] += 1
                        raise RuntimeError('LowState publisher.Write returned false')
                    if writes['last_write_monotonic_s'] is not None:
                        writes['max_write_gap_s'] = max(writes['max_write_gap_s'],
                                                       now-writes['last_write_monotonic_s'])
                    writes['last_write_monotonic_s'] = now
                    writes['write_count'] += 1
                    stop.wait(self.heartbeat_s)
            except BaseException as error:
                errors.append(error)

        try:
            self._write(record)
            if relay:
                try:
                    payload_sha256 = hashlib.sha256(bytes(self.low_state.serialize())).hexdigest()
                    record['expected_payload_sha256'] = payload_sha256
                    start_receipt = self.publisher.begin_pause(stage)
                    self._validate_relay_ack(start_receipt, stage, 'paused',
                                             int(self.low_state.tick), payload_sha256)
                    record['relay_start'] = start_receipt
                    record['heartbeat_period_s'] = start_receipt.get('publication_period_s')
                    self._write(record)
                except Exception as error:
                    raise PlanningInfrastructureError('Dedicated LowState relay could not enter pause') from error
            else:
                thread = threading.Thread(target=heartbeat, name='h2-planning-lowstate', daemon=True)
                thread.start()
            yield
        finally:
            if relay:
                if start_receipt is not None:
                    try:
                        end_receipt = self.publisher.end_pause(stage)
                        self._validate_relay_ack(end_receipt, stage, 'active',
                                                 int(self.low_state.tick), record['expected_payload_sha256'])
                        if end_receipt['write_count'] < start_receipt['write_count']:
                            raise PlanningInfrastructureError('LowState relay write counter regressed during pause')
                        record['relay_end'] = end_receipt
                    except Exception as error:
                        relay_error = error
            else:
                stop.set()
                if thread is not None:
                    thread.join(timeout=1.)
                record['fallback_publication'] = writes
            end = self.clock()
            elapsed = end - start
            # Preserve active-step lag, max_lag, step count and any failure.
            # Shifting only the epoch excludes this explicit pause from pacing.
            self.pacer.start += elapsed
            self.pacer.now = end
            self.total_wall_s += elapsed
            record.update(active=False, end_wall_time_s=self.wall_clock(),
                end_monotonic_s=end, paused_wall_s=elapsed,
                physics_step_end=self.pacer.steps, sim_time_end_s=self.sim.elapsed,
                low_state_tick_end=int(self.low_state.tick), state_sha256_end=self.state_hash(),
                heartbeat_error=str(relay_error or errors[0]) if relay_error or errors else None)
            self._heartbeat_errors = None
            self.records.append(record)
            self._write(record)
            (self.directory / 'planning_pauses.json').write_text(json.dumps(self.records, indent=2) + '\n')
            if (record['physics_step_end'] != record['physics_step_start']
                    or record['sim_time_end_s'] != record['sim_time_start_s']
                    or record['low_state_tick_end'] != record['low_state_tick_start']
                    or record['state_sha256_end'] != initial_hash):
                raise PlanningInfrastructureError('Physics state advanced during the explicit planning pause')
            if relay_error is not None or (thread is not None and thread.is_alive()) or errors:
                raise PlanningInfrastructureError('Planning LowState heartbeat failed') from (relay_error or (errors[0] if errors else None))

    def summary(self):
        return dict(continuous_realtime=not self.records, explicit_pause_count=len(self.records),
                    paused_wall_s=self.total_wall_s, pauses=self.records)


def measured_snapshot(sim, source):
    """Current native joints and every finite scene collider; no robot self as world."""
    q, qd, poses = (sim.state.joint_q.numpy(), sim.state.joint_qd.numpy(), sim.state.body_q.numpy())
    model = sim.model
    native = native_state(model.joint_label, model.joint_q_start.numpy(), q,
        sim.body_labels, poses, model.joint_qd_start.numpy(), qd)
    names = {str(label).rsplit('/', 1)[-1]: i for i, label in enumerate(sim.body_labels)}
    frames = {}
    for side in ('left', 'right'):
        frame = side + '_hand_C_MC'
        parent, offset = source.surviving_frame(frame, names)
        pose = poses[names[parent]]
        r = Rotation.from_quat(pose[3:]).as_matrix()
        frames[frame] = np.r_[pose[:3] + r @ offset[:3, 3],
            Rotation.from_matrix(r @ offset[:3, :3]).as_quat()].astype(float).tolist()
    native['frame_poses_world_xyz_xyzw'] = frames
    # collision_shapes' production default excludes /g1/. H2's actual body
    # partition is authoritative here, irrespective of generated labels.
    shapes = collision_shapes(model, robot_prefix='\0')
    boxes = collision_boxes(shapes, poses, radius_m=None,
                            exclude_bodies=range(sim.robot_body_count))
    skipped = dict(shapes.skipped)
    floor_receipt = None
    if skipped.get('plane'):
        if skipped['plane'] != 1 or set(skipped) != {'plane'}:
            raise ValueError('Unrepresented unbounded scene colliders: ' + str(skipped))
        scene_id = sim.experiment['config']['scene']
        manifest_path = REPO_ROOT / 'assets' / json.loads((REPO_ROOT / 'assets/index.json').read_text())['assets'][
            'scene:project:' + scene_id]
        floor = _read(manifest_path)['collision_floor']
        x0, y0, x1, y1 = map(float, floor['bounds_xy_m'])
        z = float(floor['top_z_source_units'])
        import newton
        plane_rows = np.flatnonzero(model.shape_type.numpy() == int(newton.GeoType.PLANE))
        if len(plane_rows) != 1:
            raise ValueError('The registered room plane is ambiguous in the measured model')
        row = int(plane_rows[0])
        transform = model.shape_transform.numpy()[row]
        plane_rotation = Rotation.from_quat(transform[3:])
        plane_position = transform[:3].copy()
        parent = int(model.shape_body.numpy()[row])
        if parent >= 0:
            parent_rotation = Rotation.from_quat(poses[parent, 3:])
            plane_position = poses[parent, :3] + parent_rotation.apply(plane_position)
            plane_rotation = parent_rotation * plane_rotation
        if (abs(float(plane_position[2])-z) > 1.e-6
                or np.linalg.norm(plane_rotation.apply([0., 0., 1.])-[0., 0., 1.]) > 1.e-6):
            raise ValueError('Measured floor plane differs from the registered floor bounds frame')
        # The arm workspace is bounded by the registered room. The finite
        # proxy extends a whole room width below its source halfspace surface;
        # feet are outside the arm planner sphere scope, not removed in physics.
        depth = max(x1-x0, y1-y0)
        boxes.append(Box('registered_floor_halfspace_workspace_proxy',
            np.array([(x0+x1)/2., (y0+y1)/2., z-depth/2.]),
            np.array([(x1-x0)/2., (y1-y0)/2., depth/2.]), np.array([0., 0., 0., 1.])))
        field = sim.experiment['scene_definition']['collision_field']
        source_path = asset_file('scene:project:' + scene_id, field)
        bounds_source = asset_file('scene:project:' + scene_id, 'collision_usd')
        floor_receipt = dict(manifest=str(manifest_path.relative_to(REPO_ROOT)),
            source=str(source_path.relative_to(REPO_ROOT)), bounds_xy_m=[x0, y0, x1, y1],
            top_z_m=z, proxy_depth_m=depth, scope='Finite registered-room arm workspace only',
            source_field=field, source_sha256=hashlib.sha256(source_path.read_bytes()).hexdigest(),
            bounds_source=str(bounds_source.relative_to(REPO_ROOT)),
            bounds_source_sha256=hashlib.sha256(bounds_source.read_bytes()).hexdigest(),
            manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest())
    elif skipped:
        raise ValueError('Scene colliders have no planner representation: ' + str(skipped))
    snapshot = planning_snapshot(native, boxes, step=round(sim.elapsed/sim.dt),
        sim_time_s=sim.elapsed, environment_id=sim.experiment['config']['id'])
    return snapshot, dict(boxes=len(boxes), robot_bodies_excluded=sim.robot_body_count,
        collider_labels=list(shapes.labels), box_labels=[box.name for box in boxes],
        component_boxes_preserved=True, target_removed=False, floor_proxy=floor_receipt)


def compiled_source_adjacency(source, labels, *, source_pairs=None):
    """Map the generator's source-physical adjacency to collapsed simulation bodies.

    Compound CMC/wrist/waist axes may have several moving collisionless frames
    between directly neighbouring physical components. The registered planner's
    provenance-checked report owns these pairs; do not build a second graph
    with a different joint-count rule in the execution screen.
    """
    if source_pairs is None:
        profile = resolve_arm_planner(profile_id='h2_sharpa_curobo', check_runtime=False)
        report_path = REPO_ROOT / profile['files']['config']
        report_path = report_path.parent / 'geometry_report.json'
        report = _read(report_path)
        if report.get('robot_asset') != 'robot:h2_sharpa':
            raise PlanningInfrastructureError('Physical adjacency report is for another robot')
        source_pairs = report['ignored_pairs']
    allowed_reasons = {'same_source_fixed_component',
                       'source_direct_collision_neighbors_through_empty_frames'}
    adjacent, receipts = set(), []
    for row in source_pairs:
        if row.get('reason') not in allowed_reasons or len(row.get('links', ())) != 2:
            raise PlanningInfrastructureError('Unsupported source physical adjacency exemption')
        a, b = row['links']
        parent_a, _ = source.surviving_frame(a, labels)
        parent_b, _ = source.surviving_frame(b, labels)
        pair = frozenset((labels[parent_a], labels[parent_b]))
        if len(pair) == 2:
            adjacent.add(pair)
            receipts.append(dict(source_links=[a, b], compiled_bodies=[parent_a, parent_b],
                                 reason=row['reason']))
    return adjacent, receipts


def screen_compiled_path(skill, response, *, sample_dt_s=.002, check_stop=None,
                         source_adjacency_pairs=None, allow_initial_contact_departure=False):
    """Finite sampled full native collision screen, without changing live state.

    The sphere planner can under-cover source hulls. This compensating check
    uses the compiled simulation's complete MuJoCo geoms at 2 ms interpolation
    points. It is a sampled screen, not a continuous swept-volume proof.
    The default rejects every non-adjacent penetration. The explicit staging
    recovery option permits only departure from contacts present at t=0:
    the same geom pair must never deepen or reappear, and the endpoint must
    be strictly clear. It does not exempt a pair from subsequent checking.
    """
    mj, model, sim, source = skill.mj, skill.model, skill.sim, skill.source
    skill._sync()
    data = mj.MjData(model)
    data.qpos[:] = skill.data.qpos
    labels = {str(label).rsplit('/', 1)[-1]: i for i, label in enumerate(sim.body_labels)}
    mj_to_newton = np.asarray(sim.solver.mjc_body_to_newton.numpy()).reshape(-1)
    body_names = {int(i): str(label).rsplit('/', 1)[-1]
                  for i, label in enumerate(sim.body_labels)}
    adjacent, adjacency_sources = compiled_source_adjacency(
        source, labels, source_pairs=source_adjacency_pairs)
    source_joint_indices = dict(zip(skill.body_names, sim.bound.body_joint_indices))
    source_joint_indices.update(zip(getattr(skill, 'hand_names', ()),
                                   getattr(sim.bound, 'hand_joint_indices', ())))
    if not set(response['joint_names']) <= set(source_joint_indices):
        raise PlanningInfrastructureError('A sampled joint is absent from the named H2 body/hand contract')
    joint_ids = [mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT,
        str(sim.model.joint_label[int(source_joint_indices[name])]).replace('/', '_'))
        for name in response['joint_names']]
    if min(joint_ids) < 0:
        raise PlanningInfrastructureError('A planned H2 joint is absent from compiled collision kinematics')
    addresses = np.asarray([model.jnt_qposadr[j] for j in joint_ids], int)
    path = np.asarray(response['positions'], float)
    duration = float(response['duration_s'])
    sample_times = np.linspace(0., duration, max(1, int(np.ceil(duration/sample_dt_s)))+1)
    source_times = np.arange(len(path))*float(response['interpolation_dt_s'])
    rows = np.column_stack([np.interp(sample_times, source_times, path[:, column])
                            for column in range(path.shape[1])])
    floor_geoms = {i for i in range(model.ngeom) if model.geom_type[i] == mj.mjtGeom.mjGEOM_PLANE
                   or 'floor_collision' in (mj.mj_id2name(model, mj.mjtObj.mjOBJ_GEOM, i) or '')}
    feet = {i for i, name in body_names.items()
            if name in ('left_ankle_pitch_link', 'right_ankle_pitch_link')}
    violations, maximum, checked, ignored_adjacency, foot_contacts = [], 0., 0, 0, 0
    initial_contacts, previous_contacts, permitted_departures = {}, {}, []
    for sample_index, (sample_time, row) in enumerate(zip(sample_times, rows)):
        if check_stop is not None and sample_index % 50 == 0:
            check_stop()
        data.qpos[addresses] = row
        mj.mj_forward(model, data)
        current_contacts = {}
        for contact in data.contact[:data.ncon]:
            a, b = [int(mj_to_newton[int(model.geom_bodyid[g])]) for g in contact.geom]
            robot_a, robot_b = 0 <= a < sim.robot_body_count, 0 <= b < sim.robot_body_count
            if not (robot_a or robot_b) or contact.dist >= 0.:
                continue
            ga, gb = map(int, contact.geom)
            if ((a in feet and gb in floor_geoms) or (b in feet and ga in floor_geoms)):
                foot_contacts += 1
                continue
            if robot_a and robot_b and frozenset((a, b)) in adjacent:
                ignored_adjacency += 1
                continue
            penetration = float(-contact.dist)
            maximum = max(maximum, penetration)
            geom_pair = tuple(sorted((ga, gb)))
            current_contacts[geom_pair] = max(current_contacts.get(geom_pair, 0.), penetration)
            if sample_index == 0:
                initial_contacts[geom_pair] = max(initial_contacts.get(geom_pair, 0.), penetration)
            departed = (allow_initial_contact_departure and sample_index < len(rows)-1
                        and geom_pair in initial_contacts
                        and (sample_index == 0 or geom_pair in previous_contacts)
                        and penetration <= previous_contacts.get(geom_pair, initial_contacts[geom_pair]))
            if departed:
                permitted_departures.append(dict(time_s=float(sample_time), penetration_m=penetration,
                    body_names=[body_names.get(a, 'world'), body_names.get(b, 'world')],
                    geom_names=[mj.mj_id2name(model, mj.mjtObj.mjOBJ_GEOM, g) for g in (ga, gb)]))
                continue
            checked += 1
            if len(violations) < 64:
                violations.append(dict(time_s=float(sample_time), penetration_m=penetration,
                    body_names=[body_names.get(a, 'world'), body_names.get(b, 'world')],
                    geom_names=[mj.mj_id2name(model, mj.mjtObj.mjOBJ_GEOM, g) for g in (ga, gb)]))
        previous_contacts = current_contacts
    return dict(passed=not checked, backend='Compiled MuJoCo full simulation geometry',
        sample_count=len(rows), maximum_sample_period_s=float(np.diff(sample_times).max()) if len(rows)>1 else 0.,
        finite_sampled_screen=True, continuous_collision_proof=False, maximum_penetration_m=maximum,
        penetrating_contacts=checked, violations=violations,
        ignored_direct_source_adjacency_contacts=ignored_adjacency,
        ignored_actual_foot_floor_contacts=foot_contacts, source_adjacency=adjacency_sources,
        initial_contact_departure_recovery=bool(allow_initial_contact_departure),
        initially_collision_free=not initial_contacts,
        initial_contact_pairs=[dict(geom_names=[mj.mj_id2name(model, mj.mjtObj.mjOBJ_GEOM, g) for g in pair],
                                    penetration_m=penetration) for pair, penetration in initial_contacts.items()],
        permitted_initial_contact_departures=permitted_departures,
        endpoint_collision_free=not previous_contacts,
        live_state_modified=False, world_objects_preserved=True)


def pinned_client_factory(cpus, client_factory=CuroboArmClient):
    """Spawn the planner worker on ``cpus`` instead of the caller's pacing core.

    Linux applies sched_setaffinity(0) to the calling thread only, and a
    forked child inherits that thread's mask; restore it right after spawning.
    """
    def factory(*args, **kwargs):
        pinned = os.sched_getaffinity(0)
        os.sched_setaffinity(0, cpus)
        try:
            return client_factory(*args, **kwargs)
        finally:
            os.sched_setaffinity(0, pinned)
    return factory


class H2CuroboPlanner:
    """Full-path references in native 31-channel order; SONIC still applies all body effort."""

    def __init__(self, sim, config, directory, pause, *, cuda_visible_devices=None,
                 client_factory=CuroboArmClient, clock=time.monotonic, sleep=time.sleep):
        self.sim, self.config, self.directory, self.pause = sim, config, Path(directory), pause
        self.cuda_visible_devices = cuda_visible_devices
        self.client_factory, self.clock, self.sleep = client_factory, clock, sleep
        self.client = self.profile = None
        self.positions = self.baseline = None
        self.duration_s = 0.
        self.plans = []
        self.hand_screens = []
        # Load the pinned producer's primary offset contract without importing
        # its command client/network package or constructing a second protocol.
        trace = getattr(sim, 'trace', None)
        if trace is None:
            trace = REPO_ROOT / _read(REPO_ROOT / 'configs/examples/trace_h2_sonic.json')['source']['checkout']
        protocol_path = Path(trace) / 'src/interface/commands/protocol.py'
        spec = importlib.util.spec_from_file_location('h2_native_reference_protocol', protocol_path)
        protocol = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(protocol)
        self.reference_offsets_s = np.asarray(protocol.G1_OFFSETS, float).copy()
        if (self.reference_offsets_s.shape != (10,) or not np.isfinite(self.reference_offsets_s).all()
                or self.reference_offsets_s[0] != 0. or np.any(np.diff(self.reference_offsets_s) <= 0.)):
            raise PlanningInfrastructureError('Pinned native H2 reference offsets changed')

    def start(self):
        """Spawn the worker before the pacing epoch: its imports and CUDA startup never run inside a pause."""
        if self.profile is None:
            self.profile = resolve_arm_planner(profile_id='h2_sharpa_curobo')
        if self.client is None:
            self.client = self.client_factory(self.profile, self.directory,
                environment_overrides={'CUDA_VISIBLE_DEVICES': self.cuda_visible_devices})

    def _check_stop(self):
        health_check = getattr(self.pause, 'health_check', None)
        if health_check is not None:
            health_check()
        path = self.directory.parent / 'control.json'
        if path.exists() and json.loads(path.read_text()).get('stop'):
            raise PlanningStopped('Experiment stopped while waiting for the planner')

    def screen_hand_target(self, skill, target_angles, stage='preshape'):
        """Check independent hand preshaping at the actual oriented staging pose.

        This is a strict full-geometry sampled check, not a cuRobo plan. The
        same 44 named hand targets as the skill are used; body and world remain
        measured and unchanged throughout the explicit zero-step pause.
        """
        if not set(target_angles) <= set(skill.hand_names):
            raise PlanningInfrastructureError('Preshape target has an unknown source hand coordinate')
        with self.pause(stage + '_collision_screen'):
            self._check_stop()
            measured = self.sim.bound.hand_state(self.sim.state.joint_q.numpy())
            duration = float(skill.config.get('preshape_s', .6))
            if not np.isfinite(duration) or duration <= 0.:
                raise PlanningInfrastructureError('Preshape duration must be finite and positive')
            target = [float(target_angles.get(name, 0.)) for name in skill.hand_names]
            report = screen_compiled_path(skill, dict(joint_names=list(skill.hand_names),
                positions=[np.asarray(measured, float).tolist(), target],
                interpolation_dt_s=duration, duration_s=duration), check_stop=self._check_stop)
            report.update(stage=stage, source_joint_names=list(skill.hand_names),
                          measured_hand_position_rad=np.asarray(measured, float).tolist(),
                          target_hand_position_rad=target,
                          scope='Independent hand preshape, body/world held at current measured state')
            self.hand_screens.append(report)
            (self.directory.parent / 'hand_geometry_screens.json').write_text(
                json.dumps(self.hand_screens, indent=2) + '\n')
            return report

    def plan(self, skill, position_world_m, rotation_world, stage):
        if stage == 'lift_check':
            raise ValueError('The shared planner has no carried-object contact contract for the closed-hand lift')
        with self.pause(stage):
            self._check_stop()
            self.start()
            while not self.client.ready():
                self._check_stop()
                self.sleep(.02)
            snapshot, world_receipt = measured_snapshot(self.sim, skill.source)
            action = dict(arm_motion=dict(side=skill.side,
                position_world_m=np.asarray(position_world_m, float).tolist(),
                quaternion_world_xyzw=Rotation.from_matrix(rotation_world).as_quat().tolist(),
                duration_s=float(skill.config.get({'orient_hand': 'orient_s',
                    'approach_object': 'approach_s'}[stage], 2.))))
            request = self.client.submit(snapshot, action)
            result = None
            while result is None:
                self._check_stop()
                try:
                    result = self.client.poll()
                except (ValueError, RuntimeError) as error:
                    raise PlanningInfrastructureError('The owned planner worker or response protocol failed') from error
                if result is None:
                    self.sleep(.02)
            request, response = result
            metadata = dict(stage=stage, request_id=request['request_id'], sim_time_s=self.sim.elapsed,
                snapshot_sha256=digest(snapshot), model_sha256=self.profile['model_sha256'],
                world=world_receipt, success=response['success'], status=response['status'],
                planner_backend='curobo', evidence_status='planned_not_executed')
            self.plans.append(metadata)
            (self.directory.parent / 'planner_plans.json').write_text(json.dumps(self.plans, indent=2) + '\n')
            if not response['success']:
                raise RuntimeError('cuRobo ' + stage + ' failed: ' + response['status'])
            screen = screen_compiled_path(skill, response, check_stop=self._check_stop)
            metadata['compiled_geometry_screen'] = screen
            (self.directory.parent / 'planner_plans.json').write_text(json.dumps(self.plans, indent=2) + '\n')
            if not screen['passed']:
                raise RuntimeError('cuRobo ' + stage + ' path intersects full compiled geometry; '
                    f"{screen['penetrating_contacts']} sampled contacts, maximum "
                    f"{screen['maximum_penetration_m']:.6f} m")
            self.positions = np.asarray(response['positions'], float)
            self.names = list(response['joint_names'])
            self.dt = float(response['interpolation_dt_s'])
            self.duration_s = float(response['duration_s'])
            self.baseline, _ = self.sim.bound.body_state(self.sim.state.joint_q.numpy(),
                                                        self.sim.state.joint_qd.numpy())
            self.dds = np.asarray([skill.body_names.index(name) for name in self.names], int)
            metadata.update(duration_s=self.duration_s, joint_names=self.names,
                            interpolation_dt_s=self.dt)
            (self.directory.parent / 'planner_plans.json').write_text(json.dumps(self.plans, indent=2) + '\n')
            return metadata

    def sample(self, elapsed_s):
        if self.positions is None:
            raise RuntimeError('A collision-screened plan is required before sampling')
        phase = max(0., float(elapsed_s))/self.dt
        i = min(int(phase), len(self.positions)-1)
        j = min(i+1, len(self.positions)-1)
        fraction = min(1., phase-i)
        q, dq = self.baseline.copy(), np.zeros(31)
        q[self.dds] = (1.-fraction)*self.positions[i] + fraction*self.positions[j]
        if elapsed_s < self.duration_s:
            dq[self.dds] = (self.positions[j]-self.positions[i])/self.dt
        return q, dq, elapsed_s >= self.duration_s

    def reference_horizon(self, elapsed_s):
        """Known checked-plan future references, using native Motion.sample offsets.

        Values are planned body references, never measured or extrapolated
        states. Sampling past the checked endpoint holds it with zero velocity.
        """
        rows = [self.sample(float(elapsed_s)+float(offset))
                for offset in self.reference_offsets_s]
        return dict(future_q=[q.tolist() for q, _, _ in rows],
                    future_dq=[dq.tolist() for _, dq, _ in rows],
                    future_offsets_s=self.reference_offsets_s.tolist(),
                    reference_scope='planned_body_reference_not_measured')

    def close(self):
        if self.client is not None:
            self.client.close()
            self.client = None
