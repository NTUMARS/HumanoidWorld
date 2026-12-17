"""Closed-loop A11 worker for the shared evaluation queue."""
import argparse
from contextlib import ExitStack
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

from . import assets
from ..checkpoint_files import checkpoint_sha256
from .cases import adapt_limits, cases, load_case
from .report import score
from ..parcel.runtime import ParcelRollout, ParcelCameraProcess, ParcelCameras, FPS, REPO
from ..parcel import live_start
from ..parcel.reference_start import restore_start

REFERENCE_POLICY = 'ACT/a11_grasp'  # the published checkpoint (assets.MODEL_SHA); any policy may be evaluated


def build_env(config, saved, output):
    """The A11 simulator. ``saved``: the recorded start's manifest, or None to settle live."""
    from humanoid_newton.tasks.a11 import A11
    from humanoid_newton.runtime.project_catalog import load_project_task

    # The room has no pedal bin. Its contact override is optional in the recording profile.
    profile, _ = load_project_task(config['physics_profile'], hand='inspire', scene_id='task_scan_040')
    overrides = profile['physics']['contact_overrides']
    for item in overrides:
        if item.get('shape') == 'garbage_main_.*_collision_box':
            item['optional'] = True
    settings = dict(output_dir=str(output / 'native'), frame_fps=FPS, arm_control='sonic',
                    physics=dict(contact_overrides=overrides), sonic_startup_timeout_s=600.0)
    if saved is None:
        return live_start.a11_class(A11)(config, settings)
    return A11(config, dict(settings, settle_s=saved['settle_s']))


def run(args):
    from humanoid_newton.collect.recorder import write_json
    from humanoid_newton.env.task_env import EpisodeTimeout, ExpertFailure
    from humanoid_newton.cli.hb import real_robot_block

    if real_robot_block('eval'):
        raise RuntimeError('Simulation blocked while the real robot controller is active')
    sys.path.insert(0, str(REPO / 'evaluation'))
    from policy_client import PolicyClient

    case_id = Path(args.case_id).name
    case = SimpleNamespace(**next(row for row in cases() if row['case_id'] == case_id))
    if case.scene_seed != args.seed:
        raise ValueError('Seed does not match the A11 suite')
    row, native_config, saved = load_case(args.source, vars(case))
    layout_seed = row['layout_seed']
    display, image = row['conditions']['display'], row['conditions']['image']
    levels = ['L1', 'L3']
    archived_start = args.source / 'starts' / case_id
    args.output.mkdir(parents=True, exist_ok=True)
    report = dict(
        status='infrastructure_error',
        success=None,
        task=args.task,
        title='Cabinet to window table',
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
                raise RuntimeError(f'A11 requires OVRTX 0.5.1, found {version}')
            policy = PolicyClient(args.output, policy=args.policy, task=args.task_text, device='cuda:0')
            cleanup.callback(policy.close)
            if policy.layout != 'feedback76':
                raise ValueError('A11 requires the 76-value action interface')
            binding = dict(
                task=args.task,
                case=case_id,
                seed=args.seed,
                layout_seed=layout_seed,
                inference_seed=case.inference_seed,
                policy=policy.report['policy'],
                checkpoint_sha256=checkpoint_sha256(policy.report['checkpoint']),
                task_config_sha256=hashlib.sha256(json.dumps(native_config, sort_keys=True).encode()).hexdigest(),
            )
            if binding['policy'] == REFERENCE_POLICY and binding['checkpoint_sha256'] != assets.MODEL_SHA:
                raise ValueError(f'{REFERENCE_POLICY} is not the published A11 checkpoint')
            report['binding'] = binding
            report['snapshot'] = row['snapshot']
            report['model_sha256'] = binding['checkpoint_sha256']
            cuda = importlib.metadata.distribution('nvidia-cuda-runtime-cu12').locate_file('nvidia/cuda_runtime/lib')
            os.environ['LD_LIBRARY_PATH'] = os.pathsep.join(filter(None, (str(cuda), os.getenv('LD_LIBRARY_PATH'))))
            # SONIC: the standard controller every G1 task uses (target/release, one controller for
            # all G1 tasks). It cannot load the archived sonic_history.bin, so its history comes from the live settle
            # of env.reset (the archived settle_s, same layout) before the archived physics state is restored; the
            # start is no longer bit-identical to the published A11 evaluation's (which restored that history).
            # A live case has no archived state: its reset ends when the robot has stood still (parcel/live_start.py).
            # Translate only the randomization limits, retaining the RNG namespace of the recorded layouts.
            adapt_limits(native_config)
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
                camera_class=ParcelCameras,
                # Match render_check.COLD_TIMEOUT_S for a new per-worker driver cache.
                timeout_s=3600.,
            )
            cleanup.callback(camera.close)
            report['renderer'] = dict(backend=camera.backend, version=version)
            env.start_posture_audit()
            player = ParcelRollout(env, policy, camera, image, case.inference_seed, cleanup)
            player.observation_dir = args.output
            player.residential_scan = case.category == 'E'
            write_json(
                args.output / 'conditions.json',
                dict(display=display, image=image, variant=case.variant, scene=native_config['scene']),
            )
            env.on_frame.append(player.on_frame)
            env._emit_frame()
            report['start']['sonic_history'] = 'live_settle'
            report.update(status='completed', success=False, stop_reason='budget')
            budget = 60.0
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
                decision = score(env.reward.summary()['predicates'])
                if decision['success']:
                    report['stop_reason'] = 'success'
                    break
                if timed_out:
                    break
            env.run_reward()
            decision = score(env.reward.summary()['predicates'])
            report.update(decision)
            report['success'] = decision['success'] and report['stop_reason'] == 'success'
            report.update(
                predicates=env.reward.summary()['predicates'],
                sim_time_s=env.scene.sim_time_s,
                execution=player.execution.record,
            )
            report['execution'].update(control_periods=player.acknowledged_periods,
                                       replan_frames=player.max_chunk, control_rate_hz=50)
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
    args.task = 'A11'
    from evaluation.controller_network import validate_endpoint
    validate_endpoint()
    run(args)


if __name__ == '__main__':
    main()
