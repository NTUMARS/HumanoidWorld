"""Closed-loop parcel evaluation on the release G1 simulator."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .a12_retention import retention_class
from .a12_impact import SceneImpact
from .cases import cases, A12_SCENES
from .checker import TASKS, score
from .conditions import compile_case
from . import live_start, policy_start
from .reference_start import restore_start
from ..action_history import build_action_history
from ...control_rate import Execution
from ...live_cameras import LiveCameras, LiveCameraProcess

# The rendering package is in this checkout, so the cameras need no extra import path (A11 imports this name).
ParcelCameras = LiveCameras

GRAY_FRACTION = 0.3


def gray_fraction(image):
    a = image.astype(np.int16)
    neutral = (abs(a[..., 0] - a[..., 1]) < 4) & (abs(a[..., 1] - a[..., 2]) < 4)
    return float((neutral & (abs(a[..., 0] - 162) < 12)).mean())


REPO = Path(__file__).resolve().parents[3]
FPS = 30
CONFIG_HASH = {
    'A12': 'cc238c6f1e693ae79addfa9451dac41bdad763f6a3e8c4fcb4a7ddabae1a358f',
}


def simulator_task(task):
    from humanoid_newton.env.registry import load_task_class, load_task_config

    source_id = TASKS[task]['source_id']
    config = load_task_config(source_id)
    digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    if digest != CONFIG_HASH[task]:
        raise ValueError(f'{task}: expected simulator config {CONFIG_HASH[task]}, found {digest}')
    return load_task_class(source_id), config


class ParcelCameraProcess(LiveCameraProcess):
    def __init__(self, *args, timeout_s=900., **kwargs):
        self.cold_timeout_s = timeout_s
        super().__init__(*args, timeout_s=timeout_s, **kwargs)

    def render(self, frame):
        # OVRTX compiles the ray-tracing pipelines on the first frame of a cold cache.
        return super().render(frame, timeout_s=300.0 if self.render_seconds else self.cold_timeout_s)


class Rollout:
    max_chunk = 16

    def __init__(self, env, policy, camera, image, seed):
        self.env, self.policy, self.camera = env, policy, camera
        self.image, self.seed = image, seed
        self.execution = Execution(FPS)
        self.tokens, self.hands = {}, {}
        self.frame = -1

        self.rows = None
        self.previous_query = 0
        self.history_images = self.images = None
        self.queries = 0

    def on_frame(self, frame):
        from policy_client import state44
        from humanoid_newton.rendering.image_conditions import apply_image_conditions

        self.frame = int(frame['frame_index'])
        hands = frame['inspire_state']
        self.hands[self.frame] = np.r_[hands['left'], hands['right']]
        if self.rows is not None and self.frame < self.query_frame + len(self.rows):
            return
        images = self.camera.render(dict(index=self.frame, body_q=self.env.scene.body_q()))
        for view in ('ego_view', 'chest'):
            rgb = images[view]
            if rgb.shape != (480, 640, 3) or rgb.dtype != np.uint8:
                raise RuntimeError(f'{view}: bad live camera shape or dtype at frame {self.frame}')
            fraction = gray_fraction(rgb)
            if getattr(self, 'residential_scan', False):
                from .scan_quality import flat_background_fraction

                broad = fraction
                fraction = flat_background_fraction(rgb)
                with (self.observation_dir / 'scan_quality.jsonl').open('a') as audit:
                    audit.write(
                        json.dumps(
                            dict(
                                frame=self.frame,
                                view=view,
                                broad_gray=broad,
                                flat_background=fraction,
                                limit=GRAY_FRACTION,
                            )
                        )
                        + '\n'
                    )
                if fraction > GRAY_FRACTION:
                    from PIL import Image

                    Image.fromarray(rgb).save(self.observation_dir / f'rejected_{view}_{self.frame}.png')
            if fraction > GRAY_FRACTION:
                raise RuntimeError(f'{view}: the renderer returned a splatless frame at {self.frame}')
        self.history_images, self.images = self.images, {
            view: apply_image_conditions(rgb, self.image, seed=self.seed, frame=self.frame, view=view)
            for view, rgb in images.items()
        }
        if self.frame == 0 and hasattr(self, 'observation_dir'):
            from PIL import Image

            for view, rgb in self.images.items():
                Image.fromarray(rgb).save(self.observation_dir / f'input_{view}.png')
        state = state44(self.env.robot.obs['body_q'], hands['left'], hands['right'], frame['base_pose_world'][3:])
        past, valid = build_action_history(self.frame, self.tokens, self.hands)
        meta, reply = self.policy.predict(
            frame=self.frame,
            history_frame=self.previous_query,
            current=self.images,
            history=self.history_images or self.images,
            state=state,
            past_actions=past,
            history_valid=valid,
            seed=self.seed,
        )
        action = np.asarray(reply['action'], np.float32)
        count = min(self.max_chunk, int(meta['execution_steps']))
        if (
            action.ndim != 2
            or action.shape[1] != 76
            or not 1 <= count <= len(action)
            or not np.isfinite(action[:count]).all()
        ):
            raise ValueError(f'Invalid policy response at frame {self.frame}')
        self.rows = action[:count]
        self.previous_query = self.query_frame = self.frame
        self.query_time = float(frame['sim_time_s'])
        self.polynomial = self.execution.query(meta, reply)
        self.queries += 1


class ParcelRollout(Rollout):
    """Use acknowledged SONIC handoff and interpolation."""

    def __init__(self, env, policy, camera, image, seed, cleanup):
        super().__init__(env, policy, camera, image, seed)
        from humanoid_newton.env.robot import CONTROL_STEPS
        from ..a7.deterministic_runner import SonicTokenTransport, send_token, wait_for_consumed_token
        from ..a7.policy_action import PolicyActionPlayer, REPLAN_FRAMES

        self.max_chunk = REPLAN_FRAMES
        self.transport = SonicTokenTransport()
        robot = env.robot
        retire_standing_packet(robot)
        self.player = PolicyActionPlayer(robot, send_token, self.transport.submit)
        self.control_steps = CONTROL_STEPS
        self.acknowledged_periods = 0
        original_apply = robot.apply_controls
        previous_debug = None

        def verified_apply():
            nonlocal previous_debug
            original_apply()
            step = robot.lockstep_step
            if step % CONTROL_STEPS == 0:
                receipt = wait_for_consumed_token(
                    robot, step, self.token, previous_debug, self.transport.before_first_action
                )
                previous_debug = receipt['sonic_debug_index']
                self.acknowledged_periods += 1

        robot.apply_controls = verified_apply
        cleanup.callback(setattr, robot, 'apply_controls', original_apply)

    def policy_step(self):
        if self.polynomial is not None:
            raise ValueError('This parcel controller expects discrete 30 Hz action rows')
        if self.frame == self.player.next_query_frame:
            self.player.start_chunk(self.frame, self.query_time, self.rows, self.hands[self.frame])
        control_id = self.env.robot.lockstep_step // self.control_steps
        self.token, _ = self.player.execute(self.frame, self.env.scene.sim_time_s, control_id)
        self.tokens[self.frame] = self.token
        self.env.control_period()


def policy_class(base, saved):
    class CarryPolicy(base):
        def prepare_episode_state(self):
            if 'transfer_floor_height_m' in self.config['success']:
                self.scene.definition['robot_initial_pose']['ground_height_m'] = self.config['success'][
                    'transfer_floor_height_m'
                ]
            super().prepare_episode_state()

        def _settle_stable_start(self, stable_s, resolved):
            from humanoid_newton.env.robot import CONTROL_STEPS

            if saved is None:
                return live_start.a12_settle(self)
            period_s = CONTROL_STEPS * self.scene.dt_s
            periods = round(saved['settle_s'] / period_s)
            self.ready_samples = list(saved['ready_samples'])
            self.robot.initial_commands_locked = True
            self.control_period(periods)
            return periods * period_s

    return retention_class(CarryPolicy)


def build_env(config, saved, output):
    """The A12 simulator. ``saved``: the recorded start's manifest, or None to settle live."""
    base, _ = simulator_task('A12')
    return policy_class(base, saved)(config, dict(output_dir=str(output / 'native'), frame_fps=FPS, arm_control='sonic',
                                                  sonic_startup_timeout_s=600.0))


def retire_standing_packet(robot):
    with robot.lock:
        if robot._motion is not None or robot.held_command()['mode'] != 0:
            raise RuntimeError('Parcel tasks must begin with the standing planner command')
        robot._packet = None
        robot._packet_new = False


def run(args):
    _, clean_config = simulator_task(args.task)
    from humanoid_newton.collect.recorder import write_json
    from humanoid_newton.env.task_env import EpisodeTimeout, ExpertFailure
    from humanoid_newton.cli.hb import real_robot_block

    if real_robot_block('eval'):
        raise RuntimeError('Simulation blocked while the real robot controller is active')
    from policy_client import PolicyClient

    case_id = Path(args.case_id).name
    case = SimpleNamespace(**next(row for row in cases() if row['case_id'] == case_id))
    if case.scene_seed != args.seed:
        raise ValueError('Seed does not match the A12 suite')
    native_config, levels, layout_seed, display, image = compile_case(case, clean_config)
    archived_start = args.source / 'starts' / case_id
    args.output.mkdir(parents=True, exist_ok=True)
    report = dict(
        status='infrastructure_error',
        success=None,
        task=args.task,
        title=TASKS[args.task]['title'],
        case_id=case_id,
        seed=args.seed,
        layout_seed=layout_seed,
        inference_seed=case.inference_seed,
        action_fps=FPS,
        policy=args.policy,
        category=case.category,
        variant=case.variant,
    )
    try:
        with ExitStack() as cleanup:
            version = importlib.metadata.version('ovrtx')
            if version.split('.')[:3] != ['0', '5', '1']:
                raise RuntimeError(f'A12 requires OVRTX 0.5.1, found {version}')
            policy = PolicyClient(args.output, policy=args.policy, task=args.task_text, device='cuda:0')
            cleanup.callback(policy.close)
            if policy.layout != 'feedback76':
                raise ValueError('A12 requires the 76-value action interface')
            binding = dict(
                task=args.task,
                case=case_id,
                seed=args.seed,
                layout_seed=layout_seed,
                inference_seed=case.inference_seed,
                policy=policy.report['policy'],
                checkpoint_sha256=policy_start.checkpoint_sha256(policy.report['checkpoint']),
                task_config_sha256=hashlib.sha256(json.dumps(native_config, sort_keys=True).encode()).hexdigest(),
            )
            saved = None if live_start.is_live(vars(case)) else policy_start.load(archived_start, binding)
            report['binding'] = binding
            # Prefer the CUDA runtime installed with the simulator, even without a host toolkit.
            cuda = importlib.metadata.distribution('nvidia-cuda-runtime-cu12').locate_file('nvidia/cuda_runtime/lib')
            os.environ['LD_LIBRARY_PATH'] = os.pathsep.join(filter(None, (str(cuda), os.getenv('LD_LIBRARY_PATH'))))
            # SONIC: the standard controller every G1 task uses (target/release, one controller for
            # all G1 tasks). It cannot load the archived sonic_history.bin, so its history comes from the live settle
            # of env.reset (the archived settle_s, same layout) before the archived physics state is restored; the
            # start is no longer bit-identical to the published A12 evaluation's (which restored that history).
            # A live case has no archived state: its reset ends when the loaded robot has stood still (live_start.py).
            env = cleanup.enter_context(build_env(native_config, saved, args.output))
            # SonicAgentProcess guards native engine creation across all G1 tasks.
            env.reset(layout_seed, levels)
            report['start'] = (live_start.record(env) if saved is None
                               else restore_start(env, archived_start, args.output))
            write_json(args.output / 'randomization.json', env.episode)
            write_json(args.output / 'resolved_task_config.json', env.config)
            metadata = dict(env.scene.metadata(), task_id=env.id, display_conditions=display)
            camera = ParcelCameraProcess(
                args.output / 'live_cameras',
                dict(metadata=metadata, first=dict(body_q=env.scene.body_q())),
            )
            cleanup.callback(camera.close)
            report['renderer'] = dict(backend=camera.backend, version=version)
            env.scene_impact = SceneImpact()
            player = ParcelRollout(env, policy, camera, image, case.inference_seed, cleanup)
            player.observation_dir = args.output
            player.residential_scan = native_config['scene'] in A12_SCENES
            write_json(
                args.output / 'conditions.json',
                dict(display=display, image=image, variant=case.variant, scene=native_config['scene']),
            )
            env.on_frame.append(player.on_frame)
            env._emit_frame()  # Record the canonical starting frame and unlock the A12 task commands.
            env.stage = 'approach_doorway'
            env.robot.set_arm_motor_targets(None)
            env.robot.track_arm_positions = False
            env.robot.fixed_planner_upper_body = None
            env.robot.arm_override = None
            env.robot.stance_override = None
            env.robot.swing_clearance = None
            report['start']['sonic_history'] = 'live_settle'
            report.update(status='completed', success=False, stop_reason='budget')
            budget = 30.0
            report['budget_s'] = budget
            while env.scene.sim_time_s < budget - 1e-9:
                timed_out = False
                try:
                    player.policy_step()
                except EpisodeTimeout:
                    timed_out = True
                except ExpertFailure as error:
                    report['stop_reason'] = str(error)
                    break
                env.run_reward()
                decision = score(args.task, env.reward.summary()['predicates'])
                if decision['success']:
                    report['stop_reason'] = 'success'
                    break
                if timed_out:
                    break
            env.run_reward()
            decision = score(args.task, env.reward.summary()['predicates'])
            report.update(decision)
            report['success'] = decision['success'] and report['stop_reason'] == 'success'
            report.update(
                predicates=env.reward.summary()['predicates'],
                sim_time_s=env.scene.sim_time_s,
                execution=player.execution.record,
            )
            report['final_stage'] = env.stage
            report['policy_queries'] = player.queries
            report['sonic_acknowledged_periods'] = player.acknowledged_periods
    except Exception as error:
        report.update(status='infrastructure_error', success=None, error=f'{type(error).__name__}: {error}')
        write_json(args.output / 'infrastructure_error.json', report)
        raise
    write_json(args.output / 'policy_result.json', report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case-id', required=True)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--policy', required=True)
    parser.add_argument('--task-text', required=True)
    args = parser.parse_args()
    args.task = 'A12'
    from evaluation.controller_network import validate_endpoint
    validate_endpoint()
    run(args)


if __name__ == '__main__':
    main()
