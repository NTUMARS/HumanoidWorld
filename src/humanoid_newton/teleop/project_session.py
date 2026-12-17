"""SONIC project session: existing operator panel, DDS bridge and scene catalog."""
import json
import multiprocessing as mp
import signal
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace

from humanoid_newton.runtime.project_catalog import REPO_ROOT, asset_file


def _session_stop_reason(result, link=None):
    """Runtime termination is separate from the physics checker's task result."""
    if result.get('error'):
        return 'runtime_error'
    if result.get('operator_shutdown_error'):
        return 'operator_shutdown_error'
    return result.get('stop_reason') or getattr(link, 'stop_reason', None) or 'session_stopped'


class EpisodeLifecycle:
    """One prepared runtime permits one episode, then requires an explicit reset."""

    def __init__(self, capture, context: dict, can_randomize: bool, *, require_recording=False):
        self.capture, self.context = capture, dict(context)
        self.can_randomize = can_randomize
        self.require_recording = require_recording
        self.phase = 'preparing'
        self.prepare_action = None

    @property
    def freeze(self) -> bool:
        return self.phase in ('saving', 'awaiting_choice', 'switching')

    def update(self) -> None:
        if self.phase == 'preparing' and self.capture.preview_ready:
            self.phase = 'preview'
        elif self.phase == 'starting' and self.capture.pending is None and self.capture.recording:
            self.phase = 'recording'
        elif self.phase == 'saving' and self.capture.pending is None and not self.capture.recording:
            self.phase = 'awaiting_choice'

    def toggle_recording(self, control_ready: bool) -> bool:
        if self.capture.pending is not None:
            return False
        if self.phase == 'preview' and control_ready:
            if self.capture.request_recording(True):
                self.phase = 'starting'
                return True
        elif self.phase == 'recording':
            if self.capture.request_recording(False):
                self.phase = 'saving'
                return True
        return False

    def prepare(self, action: str) -> bool:
        if self.phase not in ('preview', 'awaiting_choice') or self.capture.pending is not None:
            return False
        if action not in ('restore', 'randomize') or (action == 'randomize' and not self.can_randomize):
            return False
        self.prepare_action, self.phase = action, 'switching'
        return True

    def status(self, control_ready: bool) -> dict:
        return dict(self.context, scene_phase=self.phase, runtime_ready=True,
                    preview_ready=self.capture.preview_ready, can_randomize=self.can_randomize,
                    can_prepare=self.phase in ('preview', 'awaiting_choice'),
                    can_record=(self.phase == 'preview' and control_ready) or self.phase == 'recording',
                    can_release=(self.phase == 'recording' if self.require_recording
                                 else self.phase in ('preview', 'recording')),
                    prepare_action=self.prepare_action)


def _read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def _write_status(mailbox: Path, **values) -> None:
    packet = dict(monotonic_time=time.monotonic(), camera_ready=False, recording=False,
                  control_ready=False, runtime_ready=False, can_record=False,
                  can_prepare=False, can_release=False)
    packet.update(values)
    temporary = mailbox / 'supervisor_status.tmp'
    temporary.write_text(json.dumps(packet))
    temporary.replace(mailbox / 'status.json')


def _operator_environment(task: dict, mailbox: Path, output: Path, port: int, pico: bool) -> dict:
    delivery = REPO_ROOT / 'whole_body_controller'
    return dict(os.environ, NEWTON_UI_DIR=str(mailbox), NEWTON_CAMERA_PORT=str(port),
        SONIC_SCENE_LIFECYCLE='1', SONIC_INPUT_TYPE='zmq_manager' if pico else 'keyboard',
        NEWTON_HEAD_CAMERA_ENABLED='1' if task['cameras'].get('enable_head_camera', True) else '0',
        NEWTON_LEFT_VIEW=task['cameras'].get('left_view', 'third_person'),
        SONIC_SIM_LOCKSTEP='1' if task.get('control_clock', 'simulation') == 'simulation' else '0',
        SONIC_CONTROL_LOG=str(output / 'sonic.log'),
        SONIC_MODEL_CONFIG=json.dumps({**{field: str(asset_file(task['policy_asset'], field))
            for field in ('encoder', 'decoder', 'observations')},
            'planner': str(asset_file(task['planner_asset'], 'planner'))}),
        SONIC_OPERATOR_LABEL=f'NEWTON / SONIC / {task["id"]} / G1 + {task["hand"].upper()} / Simulation only',
        # SONIC links the CUDA 13 runtime; on a CUDA 12 driver it only initialises through
        # the forward-compat libcuda, and a bare libcuda.so.1 resolves to the 12.8 compat
        # copy first. Keep the compat directory ahead of everything, and do not discard a
        # LD_LIBRARY_PATH the caller set.
        # On a consumer GPU with a CUDA 12 driver the CUDA 13 forward-compat libcuda cannot initialise
        # (TensorRT error 804, process aborts with -6): forward compatibility is a data-center-GPU feature.
        # SONIC_CUDA_COMPAT_DIR - a cudart 13 stand-in forwarding to 12.4, with TensorRT built for CUDA 12 -
        # therefore REPLACES that directory, not merely precedes it: leaving it on the path is enough to fail.
        # Unset: unchanged.
        LD_LIBRARY_PATH=':'.join(p for p in ((os.environ['SONIC_CUDA_COMPAT_DIR'],)
            if os.environ.get('SONIC_CUDA_COMPAT_DIR') else ('/usr/local/cuda-13.0/compat',)) + (
            f'{delivery}/runtime/lib',
            f'{delivery}/gear_sonic_deploy/thirdparty/unitree_sdk2/thirdparty/lib/x86_64',
            os.environ.get('LD_LIBRARY_PATH', '')) if p))


def _scene_process(*args, **kwargs) -> None:
    # Isolate DDS participants, CUDA graphs and renderer subprocesses per reset.
    os.setsid()
    stop_event = args[6]
    signal.signal(signal.SIGTERM, lambda *_: stop_event.set())
    signal.signal(signal.SIGINT, lambda *_: stop_event.set())
    try:
        _run_scene_session(*args, **kwargs)
    except BaseException:
        output = Path(args[2])
        output.mkdir(parents=True, exist_ok=True)
        report = _read_json(output / 'session.json')
        report.update(status='failed', error=traceback.format_exc())
        (output / 'session.json').write_text(json.dumps(report, indent=2))
        raise


def _stop_scene_process(process, stop_event, timeout_s=60.) -> None:
    if process is None:
        return
    stop_event.set()
    process.join(timeout=timeout_s)
    if process.is_alive():
        # The group is created by this supervisor, never a shared robot session.
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            process.kill()
        process.join(timeout=5)
        raise TimeoutError('Scene shutdown did not flush within the deadline')
    _clear_scene_process_group(process)


def _clear_scene_process_group(process) -> None:
    """Reap any renderer/input child left behind by an unexpected runtime exit."""
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def run_session(task: dict, scene: dict, output: Path, dataset: Path, port: int,
                *, pico_python: Path | None = None, source_scene: dict | None = None,
                randomization_options: dict | None = None, scene_runner=None):
    """Keep one panel and dataset while each prepared scene gets a fresh runtime."""
    from humanoid_newton.runtime.scene_initialization import SceneSequence, SceneInitializationError
    from humanoid_newton.teleop.project_pico import check_ports

    output, dataset = Path(output).resolve(), Path(dataset).resolve()
    check_ports((port, 5556, 5557) + ((13579,) if pico_python and task.get('pico_video', True) else ()))
    sequence = SceneSequence(task, source_scene, scene, randomization_options)
    output.mkdir(parents=True, exist_ok=False)
    (output / 'resolved_config.json').write_text(json.dumps(dict(task=task, scene=scene), indent=2))
    mailbox = output / 'operator'
    mailbox.mkdir()
    context = mp.get_context('spawn')
    panel = worker = stop_event = None
    generation, action, seen = 0, 'initial', None
    runs, result = [], dict(status='failed', task=task['id'])
    candidate, candidate_id = scene, sequence.scene_id
    phase, error, committed = 'preparing', None, False
    worker_output = None
    switching_started = None
    started = time.monotonic()
    consecutive_invalid_seeds = 0
    try:
        with (output / 'operator.log').open('w') as log:
            _write_status(mailbox, scene_generation=generation, scene_phase=phase,
                          can_randomize=sequence.can_randomize)
            panel = subprocess.Popen([sys.executable, '-m', 'whole_body_controller.sonic.control_panel'],
                env=_operator_environment(task, mailbox, output, port, pico_python is not None),
                cwd=REPO_ROOT / 'whole_body_controller', stdout=log, stderr=subprocess.STDOUT)
            while panel.poll() is None:
                if worker is None:
                    _write_status(mailbox, scene_generation=generation, scene_phase=phase,
                                  scene_error=error, can_randomize=sequence.can_randomize,
                                  **({'can_prepare': True} if phase == 'error' else {}))
                    if phase == 'error':
                        request = _read_json(mailbox / 'request.json')
                        if (request.get('id') != seen and request.get('scene_generation') == generation
                                and request.get('action') in ('restore_scene', 'randomize_scene')):
                            seen = request['id']
                            action = 'restore' if request['action'] == 'restore_scene' else 'randomize'
                            phase, error = 'preparing', None
                            generation += 1
                            started = time.monotonic()
                        time.sleep(.05)
                        continue
                    stopped = _read_json(mailbox / 'controller_stopped.json')
                    if stopped.get('scene_generation') != generation:
                        if time.monotonic() - started > 20:
                            phase, error = 'error', 'Controller did not acknowledge shutdown; retry scene preparation'
                        time.sleep(.05)
                        continue
                    try:
                        if action not in ('initial', 'pose_edit'):
                            candidate, candidate_id = sequence.prepare(action)
                        (mailbox / 'controller_ready').unlink(missing_ok=True)
                        consecutive_invalid_seeds = 0
                        recording_context = dict(scene_id=candidate_id, scene_generation=generation,
                                                 scene_action=action, randomization_index=sequence.index,
                                                 repeated_seed=(action == 'restore'))
                        if candidate.get('initialization', {}).get('enabled'):
                            with (output / 'scene_sampling_log.jsonl').open('a') as sample_log:
                                sample_log.write(json.dumps(dict(status='accepted', episode_created=False,
                                    scene_generation=generation, randomization_index=sequence.index,
                                    initialization=candidate['initialization'])) + '\n')
                        worker_output = output / f'scene_{generation:04d}'
                        stop_event = context.Event()
                        worker = context.Process(target=scene_runner or _scene_process,
                            args=(task, candidate, worker_output, dataset, port, mailbox, stop_event,
                                  recording_context, sequence.can_randomize),
                            kwargs=dict(pico_python=pico_python))
                        worker.start()
                        committed = False
                        switching_started = None
                        started = time.monotonic()
                    except Exception as exc:
                        if worker is not None and worker.pid is not None:
                            _stop_scene_process(worker, stop_event)
                        worker = None
                        invalid_sample = isinstance(exc, SceneInitializationError)
                        phase, error = 'error', str(exc)
                        failure = dict(generation=generation,
                                       status='invalid_scene' if invalid_sample else 'failed', error=error,
                                       scene_action=action, randomization_index=sequence.index,
                                       episode_created=False, task_failure=False)
                        if hasattr(exc, 'report'):
                            failure['initialization'] = exc.report
                        runs.append(failure)
                        if invalid_sample:
                            with (output / 'scene_sampling_log.jsonl').open('a') as sample_log:
                                sample_log.write(json.dumps(failure) + '\n')
                        failure_output = output / (f'scene_{generation:04d}_sample_{sequence.index:04d}'
                                                   if invalid_sample else f'scene_{generation:04d}')
                        failure_output.mkdir(parents=True, exist_ok=True)
                        (failure_output / 'session.json').write_text(json.dumps(failure, indent=2))
                        if invalid_sample and action == 'randomize':
                            consecutive_invalid_seeds += 1
                            if consecutive_invalid_seeds < 100:
                                phase, error = 'preparing', None
                else:
                    status = _read_json(mailbox / 'status.json')
                    if status.get('scene_phase') == 'switching' and switching_started is None:
                        switching_started = time.monotonic()
                    if (not committed and status.get('scene_generation') == generation
                            and status.get('preview_ready')):
                        sequence.commit(candidate, candidate_id)
                        committed = True
                    if not worker.is_alive():
                        worker.join()
                        _clear_scene_process_group(worker)
                        report = _read_json(worker_output / 'session.json')
                        runs.append(dict(generation=generation, **report))
                        requested = report.get('prepare_action')
                        exitcode = worker.exitcode
                        worker = None
                        if exitcode == 0 and report.get('status') == 'pass' and requested:
                            action, phase, error = requested, 'preparing', None
                            if report.get('edited_scene') is not None:
                                import uuid
                                candidate = report['edited_scene']
                                candidate_id = uuid.uuid4().hex
                                action = 'pose_edit'
                            generation += 1
                        elif exitcode == 0 and report.get('stop_reason') == 'pico_operator_stop':
                            break
                        else:
                            phase, error = 'error', report.get('error') or f'Scene runtime exited ({exitcode})'
                            seen = _read_json(mailbox / 'request.json').get('id')
                        started = time.monotonic()
                    elif ((not status.get('preview_ready') and time.monotonic() - started > 600)
                          or (switching_started is not None and time.monotonic() - switching_started > 90)):
                        error = 'Scene preparation/shutdown timed out; retry preparation'
                        try:
                            _stop_scene_process(worker, stop_event, timeout_s=0.)
                        except TimeoutError as exc:
                            error += f': {exc}'
                        runs.append(dict(generation=generation, status='failed', error=error))
                        worker = None
                        phase = 'error'
                        seen = _read_json(mailbox / 'request.json').get('id')
                time.sleep(.05)
            if panel.returncode not in (None, 0):
                raise RuntimeError(f'Operator exited {panel.returncode}; see {output / "operator.log"}')
            result['status'] = 'pass' if phase != 'error' else 'failed'
            if error:
                result['error'] = error
    except BaseException as exc:
        result['error'] = repr(exc)
        raise
    finally:
        try:
            _stop_scene_process(worker, stop_event)
            if worker is not None and worker_output is not None:
                report = _read_json(worker_output / 'session.json')
                runs.append(dict(generation=generation, **report))
                if worker.exitcode != 0 or report.get('status') != 'pass':
                    result.update(status='failed', error=report.get('error') or 'Scene shutdown failed')
        except BaseException as exc:
            result.update(status='failed', error=repr(exc))
            raise
        finally:
            if panel is not None and panel.poll() is None:
                panel.terminate()
                try:
                    panel.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    panel.kill()
                    panel.wait()
            # Keep existing summary fields for single-scene validation callers.
            summary = dict(runs[-1] if runs else {}, **result)
            summary['scene_runs'] = runs
            (output / 'session.json').write_text(json.dumps(summary, indent=2))


def seed_sonic(sim, task, scene=None):
    import mujoco
    import newton
    import warp as wp
    import yaml
    from humanoid_newton.engine.sonic import SonicStateView
    config = yaml.safe_load(asset_file(task['robot_asset'], task['robot_config_field']).read_text())
    config.update(INTERFACE='lo', DOMAIN_ID=0, USE_JOYSTICK=0)
    manager = sim.physics_manager
    view = SonicStateView(manager, mujoco.MjModel.from_xml_path(str(asset_file(task['robot_asset'], task['robot_mjcf_field']))), config)
    from humanoid_newton.engine.actuator_execution import resolve_actuator_execution
    view.gain_factors = resolve_actuator_execution(task.get('physics', {}).get('actuator_execution'))
    model = manager.get_model()
    q = manager.get_state_0().joint_q.numpy().copy()
    starts = dict(zip(model.joint_label, model.joint_q_start.numpy()))
    for name, angle in zip(view.groups['body'], config['DEFAULT_DOF_ANGLES'], strict=True):
        q[starts['g1/' + name]] = angle
    # Optional per-joint override of the seeded standing posture (A10 robot-state
    # conditions). Degrees, by the robot's own joint names; unknown names are an error
    # rather than a silent no-op, so a typo cannot quietly evaluate the default pose.
    overrides = (scene or {}).get('robot_initial_joints_deg') or {}
    if overrides:
        import math
        known = set(view.groups['body'])
        unknown = sorted(set(overrides) - known)
        if unknown:
            raise ValueError(f'robot_initial_joints_deg names unknown joints: {unknown}')
        for name, degrees in overrides.items():
            q[starts['g1/' + name]] = math.radians(float(degrees))
    for state in (manager.get_state_0(), manager.get_state_1()):
        state.joint_q.assign(q)
        state.joint_qd.zero_()
        newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    wp.synchronize()
    if scene is not None and scene.get('robot_initial_pose') is not None:
        from humanoid_newton.engine.initial_pose import apply_initial_pose
        apply_initial_pose(manager, scene['robot_initial_pose'])
    view.refresh_after_seed()
    return view, config


def _run_scene_session(task: dict, scene: dict, output: Path, dataset: Path, port: int,
                       mailbox: Path, stop_event, recording_context: dict, can_randomize: bool,
                       *, pico_python: Path | None = None, operator_factory=None):
    import numpy as np
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize
    from gear_sonic.utils.mujoco_sim.unitree_sdk2py_bridge import UnitreeSdk2Bridge
    from gear_sonic.utils.newton_sim.operator_link import OperatorLink
    from humanoid_newton.runtime.project_scene import project_simulation
    from humanoid_newton.rendering.project_capture import ProjectCapture
    from humanoid_newton.teleop.simulation_clock import SimulationClock, RealtimePacer
    from humanoid_newton.teleop.project_pico import PicoSessionEnded
    from humanoid_newton.runtime.agent_observation import observation_policy

    agent_policy = observation_policy(task) if operator_factory is not None else {}
    agent_privileged = agent_policy.get('privileged_info', False)
    agent_contacts = agent_policy.get('contact_feedback', False)
    agent_visual = agent_policy.get('visual_feedback', False)

    if pico_python is not None:
        from humanoid_newton.teleop.project_pico import check_ports
        check_ports((port, 5556, 5557) + ((13579,) if task.get('pico_video', True) else ()))
    output.mkdir(parents=True, exist_ok=False)
    (output / 'resolved_config.json').write_text(json.dumps(dict(task=task, scene=scene), indent=2))
    capture = pico = pico_video = benchmark = link = household = visual_dir = None
    result = dict(recording_context, status='failed', task=task['id'], cuda_graph=task['physics']['cuda_graph'])
    clock = SimulationClock() if task.get('control_clock', 'simulation') == 'simulation' else None
    result['control_clock'] = 'simulation' if clock else 'wall'
    timings = {name: 0. for name in ('observation_before_s', 'action_wait_s',
        'command_apply_s', 'physics_submit_s', 'observation_after_s', 'capture_publish_s', 'pacing_s')}
    result['scheduler'] = 'condition_wait_completed_step_pacing_v1'
    pacer = RealtimePacer(task['physics']['dt_s'])
    try:
        if pico_python is not None:
            from humanoid_newton.teleop.project_pico import PicoProcess
            pico = PicoProcess(pico_python, output / 'pico', task['hand'],
                               controller_ready=mailbox / 'controller_ready', own_process_group=False)
            print('Waiting for PICO tracking before starting Newton (60 s timeout).', flush=True)
            pico.start()
            if task.get('pico_video', True):
                from humanoid_newton.rendering.pico_video import PicoVideoProcess
                pico_video = PicoVideoProcess(output / 'pico_video', port)
                pico_video.start()
        with project_simulation(task, scene, output, render=False) as (sim, _):
            view, config = seed_sonic(sim, task, scene)
            manager = sim.physics_manager
            if task.get('household_evaluation') is not None:
                if benchmark is not None:
                    raise ValueError('Only one evaluator may own a session')
                from .household_recording import HouseholdRecording
                household = HouseholdRecording(manager, view.solver, task['household_evaluation'], scene)
            ChannelFactoryInitialize(0, 'lo')
            bridge = UnitreeSdk2Bridge(config)
            capture_options = dict(recording_context=dict(recording_context, initial_state=dict(
                joint_q=manager.get_state_0().joint_q.numpy().tolist(),
                joint_qd=manager.get_state_0().joint_qd.numpy().tolist(),
                body_q=manager.get_state_0().body_q.numpy().tolist())))
            if agent_visual:
                capture_options['agent_visual_feedback'] = True
            if task['cameras']['renderer'] == 'ovrtx' and task['cameras'].get('visual_only_worker', True):
                import tempfile
                from humanoid_newton.rendering.visual_snapshot import describe_visual_scene
                # Crate stage by path instead of ~0.9 GB of USDA text; the directory outlives the capture.
                visual_dir = tempfile.TemporaryDirectory(prefix='visual_scene_')
                capture_options['descriptor'] = describe_visual_scene(sim, binary_dir=visual_dir.name)
            capture_started = time.monotonic()
            capture = ProjectCapture(task, scene, output / 'render', dataset, port,
                                     manager.get_model().body_label, **capture_options)
            result['capture_startup_seconds'] = time.monotonic() - capture_started
            # Called on this physics-owning thread only at the recording boundary.
            capture.initial_state_provider = lambda: dict(
                joint_q=manager.get_state_0().joint_q.numpy().tolist(),
                joint_qd=manager.get_state_0().joint_qd.numpy().tolist(),
                body_q=manager.get_state_0().body_q.numpy().tolist())
            # Reuse the established mailbox contract. Here "band" denotes an
            # initialization state hold, not an additional physical force.
            adapter = SimpleNamespace(elastic_band=SimpleNamespace(enable=True),
                state_0=manager.get_state_0(), capture_controller=capture)
            lifecycle = EpisodeLifecycle(capture, recording_context, can_randomize,
                                         require_recording=benchmark is not None or household is not None)
            adapter.episode_lifecycle = lifecycle
            link = (OperatorLink(mailbox, adapter) if operator_factory is None
                    else operator_factory(mailbox, adapter))
            from humanoid_newton.teleop.scene_pose_request import PoseRequestInbox
            pose_inbox = PoseRequestInbox(mailbox)
            next_capture = 0.
            steps = 0
            started = time.monotonic()
            walking_started = None
            min_height = float('inf')
            record_toggles = 0
            pico_tracking = {}
            # This session alone advances physics. Reuse the completed-step
            # observation until the next step; DDS/UI updates do not mutate it.
            measured = time.monotonic()
            obs = view.prepare_obs()
            timings['observation_before_s'] += time.monotonic() - measured
            while not stop_event.is_set():
                tick = time.monotonic()
                advanced = False
                if pico:
                    try:
                        pico_tracking = pico.check(require_tracking=not adapter.elastic_band.enable)
                    except PicoSessionEnded:
                        result['stop_reason'] = 'pico_operator_stop'
                        break
                if pico_video:
                    pico_video.check()
                capture.update()
                lifecycle.update()
                if household is not None:
                    household.sync(capture, steps, steps*task['physics']['dt_s'])
                if pico and pico.events.record_toggles != record_toggles:
                    if (pico.events.record_toggles - record_toggles) % 2:
                        lifecycle.toggle_recording(adapter.operator_control_ready and
                                                       getattr(adapter, 'operator_input_ready', True))
                    record_toggles = pico.events.record_toggles
                adapter.state_0 = manager.get_state_0()
                if pico:
                    adapter.operator_input_ready = pico_tracking['input_ready']
                    adapter.operator_input_error = pico_tracking['input_error']
                    adapter.operator_stream_mode = pico.events.stream_mode
                if operator_factory is not None:
                    # A copied observation cannot mutate the state published to SONIC.
                    link.observe(dict(step=steps, sim_time_s=steps*task['physics']['dt_s'],
                        environment_id=task.get('benchmark', {}).get('environment_id', 0),
                        contact_feedback=(household.contact_feedback(steps) if household is not None else
                                          benchmark.contact_feedback(steps) if benchmark is not None else None)
                                         if agent_contacts else None,
                        visual_feedback=capture.agent_visual_feedback(steps, steps*task['physics']['dt_s'],
                                                                      recording_context['scene_generation'])
                                        if agent_visual else None,
                        privileged_info=household.privileged_information(steps)
                                        if agent_privileged and household is not None else None,
                        task_context=(household.feedback() if household is not None else
                                      benchmark.task_context() if benchmark is not None else None),
                        body_labels=list(manager.get_model().body_label),
                        observation={key: np.asarray(value).tolist() for key, value in obs.items()},
                        body_q=manager.get_state_0().body_q.numpy().tolist()))
                edited_scene = pose_inbox.poll(scene=scene,
                    generation=recording_context['scene_generation'], lifecycle=lifecycle,
                    benchmark=benchmark is not None or household is not None)
                if edited_scene is not None:
                    result['edited_scene'] = edited_scene
                    adapter.elastic_band.enable = True
                    # Publish switching before leaving so the panel stops SONIC.
                    if hasattr(link, 'last_status'):
                        link.last_status = 0.
                link.update()
                if benchmark is not None:
                    if lifecycle.phase in ('saving', 'awaiting_choice'):
                        result['stop_reason'] = 'benchmark_recording_stopped'
                        break
                    if lifecycle.phase != 'recording':
                        adapter.elastic_band.enable = True
                if household is not None and lifecycle.phase != 'recording':
                    adapter.elastic_band.enable = True
                if lifecycle.freeze:
                    adapter.elastic_band.enable = True
                if lifecycle.prepare_action:
                    result['prepare_action'] = lifecycle.prepare_action
                    break
                if clock and not adapter.elastic_band.enable:
                    clock.stamp(obs, steps)
                elif clock:
                    clock.stamp_paused(obs)
                bridge.PublishLowState(obs)
                torque = {}
                if not adapter.elastic_band.enable:
                    if walking_started is None:
                        walking_started = tick
                        pacer.reset(tick)
                    if clock:
                        measured = time.monotonic()
                        clock.wait_for_action(bridge, steps)
                        timings['action_wait_s'] += time.monotonic() - measured
                    measured = time.monotonic()
                    with bridge.low_cmd_lock, bridge.left_hand_cmd_lock, bridge.right_hand_cmd_lock:
                        ready = clock is None or clock.ready(bridge.low_cmd, steps)
                        if ready:
                            _, torque = view.write_command(bridge, observation=obs)
                    timings['command_apply_s'] += time.monotonic() - measured
                    if ready:
                        measured = time.monotonic()
                        sim.step(render=False)
                        timings['physics_submit_s'] += time.monotonic() - measured
                        steps += 1
                        advanced = True
                        measured = time.monotonic()
                        obs = view.prepare_obs()
                        timings['observation_after_s'] += time.monotonic() - measured
                        if household is not None:
                            result['household'] = household.update(steps, steps*task['physics']['dt_s'])
                        if benchmark is not None:
                            result['benchmark'] = benchmark.update(steps, steps*task['physics']['dt_s'], torque)
                            if result['benchmark']['status'] != 'running':
                                result['stop_reason'] = 'benchmark_terminal'
                min_height = min(min_height, float(obs['floating_base_pose'][2]))
                # Offline rollout cadence must follow simulated time, not host speed.
                capture_tick = (steps * task['physics']['dt_s']
                                if task['cameras'].get('clock', 'wall') == 'simulation' else tick)
                terminal = result.get('stop_reason') == 'benchmark_terminal'
                if terminal or capture_tick + 1.e-9 >= next_capture:
                    measured = time.monotonic()
                    capture.publish(dict(scene_id=recording_context['scene_id'],
                        scene_generation=recording_context['scene_generation'], sequence=steps, sim_time=manager.get_simulation_time(),
                        pico_stream_mode=pico.events.stream_mode if pico else None,
                        pico_timestamp_ns=pico_tracking.get('headset_timestamp_ns'),
                        control_clock=result['control_clock'], policy_step=clock.last_ack_step if clock else None,
                        wall_time=time.time(), monotonic_time=tick, dropped_before=capture.dropped,
                        body_q=manager.get_state_0().body_q.numpy().copy(),
                        joint_q=manager.get_state_0().joint_q.numpy().tolist(),
                        joint_qd=manager.get_state_0().joint_qd.numpy().tolist(),
                        observation={k: np.asarray(v).tolist() for k, v in obs.items()}, tau=torque,
                        inspire=bridge.inspire_dataset_fields(),
                        cuda_graph=task['physics']['cuda_graph'], band_enabled=adapter.elastic_band.enable))
                    next_capture = capture_tick + 1. / task['cameras']['fps']
                    timings['capture_publish_s'] += time.monotonic() - measured
                if terminal:
                    break
                measured = time.monotonic()
                if advanced:
                    delay = pacer.completed_step_delay(measured)
                elif adapter.elastic_band.enable:
                    delay = max(0., task['physics']['dt_s'] - (measured - tick))
                    pacer.reset(measured)
                else:
                    delay = 0.  # The bounded condition wait already serviced this iteration.
                if delay > 0:
                    time.sleep(delay)
                timings['pacing_s'] += time.monotonic() - measured
            active_end = time.monotonic()
            result.update(capture.close(), status='pass', physics_steps=steps,
                simulation_seconds=manager.get_simulation_time(), wall_seconds=time.monotonic()-started,
                root_height_min=min_height, fell=min_height < .3,
                graph_executed=steps > 0 and manager._graph is not None,
                target_physics_hz=1. / task['physics']['dt_s'],
                active_physics_hz=steps / (active_end - walking_started) if walking_started else 0.,
                nconmax=view.solver.mjw_data.naconmax, njmax=view.solver.mjw_data.njmax)
    except BaseException as exc:
        result['error'] = repr(exc)
        raise
    finally:
        result['loop_timings_s'] = timings
        if operator_factory is not None and link is not None:
            try:
                link.close()
            except Exception as exc:
                result['operator_shutdown_error'] = repr(exc)
        if benchmark is not None:
            try:
                result['stop_reason'] = _session_stop_reason(result, link)
                benchmark.close()
                recording_directory = output / ('benchmark' if benchmark.audit is not None else 'initialization_diagnostics')
                recording_directory.mkdir(exist_ok=True)
                (recording_directory / 'recording.json').write_text(json.dumps(dict(
                    recording_episode=str(capture.episode) if capture is not None else None,
                    stop_reason=result['stop_reason'],
                    error=result.get('error'),
                    operator_shutdown_error=result.get('operator_shutdown_error'),
                    protocol='one_recording_per_evaluated_session_v1'), indent=2))
            except Exception as exc:
                result['benchmark_shutdown_error'] = repr(exc)
        if household is not None:
            try:
                result['stop_reason'] = _session_stop_reason(result, link)
                result['household'] = household.close(error=result.get('error'))
            except Exception as exc:
                result['household_shutdown_error'] = repr(exc)
        if clock:
            result.update(policy_updates=clock.policy_updates, policy_wait_seconds=clock.wait_seconds)
        if pico is not None:
            pico.close()
        if pico_video is not None:
            pico_video.close()
        if capture is not None:
            try:
                capture.close(error=result.get('error'))
            except Exception as exc:
                result['capture_shutdown_error'] = repr(exc)
                capture.abort()
        if visual_dir is not None:
            visual_dir.cleanup()
        (output / 'session.json').write_text(json.dumps(result, indent=2))
