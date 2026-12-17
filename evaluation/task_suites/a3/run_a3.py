"""Evaluate A3 using the same startup, simulator and action executor as B4 collection."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import tarfile
import time
from tempfile import TemporaryDirectory

import numpy as np

from ..a7.door_trace import DoorTrace
from ..prepare_runs import inference_seed_for_case
from ..sonic_runtime import controller_receipt, require_standard_sonic
from ..a7.policy_action import ACTION_SIZE, FPS
from ..a7.episode_runner import run_b4_episode
from ..a7.training_start_snapshot import save_boundary
from ..a7.deterministic_runner import FridgeOpenPilot, HINGE, SonicTokenTransport, json_default, send_token
from .action_validation import checked_action
from .action_history import build_action_history
from .a3_cases import case_for_id
from .case_inputs import case_paths
from .image_conditions import apply as apply_image_condition
from .fridge_scale import context_for as fridge_scale_context
from .room_transfer import context_for as room_transfer_context
from humanoid_newton.env.task_env import ExpertFailure

HERE = Path(__file__).resolve().parent
VALIDATION = HERE.parents[1]
WORKSPACE = VALIDATION.parent
POLICY_RUNS = VALIDATION / 'a3_checkpoint_eval'
RENDER_REFERENCE = WORKSPACE / 'runs/b4_b5_main34_reference'
INSTRUCTION = 'Walk to the refrigerator, pull its upper door open with your right hand, release the handle and pull your hand back.'
HISTORY = 40

def evaluation_cameras(camera_out, metadata, body_q):
    # Spawn imports this module under __mp_main__. A renderer subprocess independently
    # applies the same asset checks, camera mounts, lighting and buffer color mapping.
    from . import clean_live_cameras
    return clean_live_cameras.LiveCameraProcess(
        camera_out, dict(metadata=metadata, first=dict(body_q=body_q), steps_per_frame=1))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=str, required=True, help='Scene seed from the selected case')
    parser.add_argument('--budget-s', type=int, default=60)
    parser.add_argument('--policy', help='A3 76D policy/checkpoint name')
    parser.add_argument('--expert-smoke', type=Path, help='Validate evaluation using exported action rows')
    parser.add_argument('--output', type=Path, required=True, dest='out')
    parser.add_argument('--case-id', required=True, help='manifest case id or queue name')
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--input', type=Path, help='precompiled scene archive for this case')
    inputs.add_argument('--input-dir', type=Path, help='directory of <case-id>.tar.gz inputs and .tar.json receipts')
    parser.add_argument('--case-receipt', type=Path, help='receipt path, required with --input')
    parser.add_argument('--fallback-flow', type=Path, help='handle geometry if absent in archive')
    args = parser.parse_args()
    if args.budget_s <= 0:
        parser.error('--budget-s must be positive')
    if (args.policy is None) == (args.expert_smoke is None):
        parser.error('Select exactly one action provider')
    case = case_for_id(args.case_id.rsplit('/', 1)[-1])
    inference_seed = None
    if args.policy:
        try:
            inference_seed = inference_seed_for_case('A3', case['case_id'])
        except ValueError as error:
            parser.error(str(error))
        case = {**case, 'inference_seed': inference_seed, 'duration_s': args.budget_s}
    if args.input_dir is not None:
        if args.case_receipt is not None:
            parser.error('--case-receipt cannot be combined with --input-dir')
        args.input, args.case_receipt = case_paths(args.input_dir, case['case_id'])
    elif args.case_receipt is None:
        parser.error('--case-receipt is required with --input')
    if int(args.seed) != case['scene_seed']:
        parser.error('seed does not match the selected case')
    from ..preflight_assets import require_cases
    require_cases('A3', [case])
    camera_profile = None
    if args.policy:
        from ..training_render import training_profile, validate_assets

        validate_assets('A3', [case])
        camera_profile = training_profile('A3')
    receipt = json.loads(args.case_receipt.read_text())
    with args.input.open('rb') as stream:
        archive_sha = hashlib.file_digest(stream, 'sha256').hexdigest()
    if (receipt.get('case_id') != case['case_id'] or receipt.get('scene_seed') != case['scene_seed']
            or receipt.get('archive_sha256') != archive_sha or receipt.get('variant') != case['variant']):
        raise ValueError('A3 scene receipt does not match case, variant and input archive')
    os.environ['A3_CASE_JSON'] = json.dumps(case)
    require_standard_sonic()
    start_time = time.monotonic()
    with tarfile.open(args.input) as source:
        execution = json.load(source.extractfile('source/execution.json'))
        neutral = json.loads(next(source.extractfile('source/controls.jsonl')))
        flow = json.load(source.extractfile('source/flow_config.json'))
    if 'handle' not in flow:
        if args.fallback_flow is None:
            parser.error('archive has no handle geometry; supply --fallback-flow')
        flow = json.loads(args.fallback_flow.read_text())

    import policy_client
    if args.policy:
        cfg = policy_client.resolve_policy(args.policy)
        if cfg['action_space'] != 'sonic_dfx6':
            parser.error('This B4 version uses 44D observations and 76D actions')

    expert = None
    if args.expert_smoke:
        from ..a7.action_dataset import read_episode_actions
        expert = read_episode_actions(args.expert_smoke)
    frames = args.budget_s * FPS if expert is None else len(expert)
    args.out.mkdir(parents=True)
    recorded, measured, commands, queries = [], {}, {}, []
    first_reached = None
    camera = policy = door = ready = None
    transport = SonicTokenTransport()
    if execution['collection_randomization']['seed'] != case['scene_seed']:
        raise ValueError('precompiled archive scene seed does not match the selected case')

    def initialize(frame, randomization):
        nonlocal ready, door, camera
        ready = frame
        door = DoorTrace(env.scene, HINGE, flow['handle'])
        save_boundary(args.out, env.robot.view, ready.physics_step)
        start=dict(physics_step=ready.physics_step, source_frame_index=ready.source_frame_index,
                   randomization=randomization, scene_physics=env.robot.verify_scene_physics(),
                   sonic=controller_receipt(env.robot), stand_trace=env.robot.startup_trace)
        start['sonic_sha256'] = start['sonic']['binary_sha256']
        (args.out/'start.json').write_text(json.dumps(start,default=json_default))
        if args.policy:
            from .clean_live_cameras import CAMERA_RENDER_REVISION
            metadata=env.scene.metadata()
            metadata.update(scene=execution['actual_initial_scene'],
                            robot_asset_revision='867ecc3103fb75002adc1c19632119032af54a40')
            metadata['policy_camera_revision']=CAMERA_RENDER_REVISION
            (args.out/'camera_metadata.json').write_text(json.dumps(metadata,default=json_default))
            camera=evaluation_cameras(args.out/'camera',metadata,env.scene.body_q())

    def observe(frame):
        index=frame['frame_index']
        state=frame['inspire_state']
        measured[index]=np.r_[state['left'],state['right']]
        recorded.append(dict(frame_index=index, sim_time_s=frame['sim_time_s'],
                             body_q=frame['body_q'], state44=frame['policy_state44']))

    def get_action(obs, requested):
        index=obs['frame_index']
        if expert is not None:
            return expert[index:index+requested]
        render_started = time.monotonic()
        rgb=camera.render(dict(index=index,body_q=obs['body_q']))
        render_s = time.monotonic() - render_started
        rgb=apply_image_condition(rgb, case, index)
        for view in ('ego_view','chest'):
            if rgb[view].shape!=(480,640,3) or np.max(np.std(rgb[view],axis=(0,1)))<3:
                raise RuntimeError(f'Invalid live {view} observation at frame {index}')
        past,valid=build_action_history(index,commands,measured,HISTORY,ACTION_SIZE)
        rpc_started = time.monotonic()
        meta, output=policy.predict(frame=index, history_frame=index, current=rgb, history=rgb,
            state=obs['policy_state44'], past_actions=past, history_valid=valid, seed=inference_seed)
        rpc_s = time.monotonic() - rpc_started
        action=checked_action(output,meta,requested,ACTION_SIZE)
        rows=len(action)

        queries.append(dict(frame=index, rows=rows, valid_history=int(valid.sum()), requested_seed=inference_seed,
                            render_s=render_s, rpc_s=rpc_s, head_s=meta['head_s']))
        if index==0:
            from PIL import Image
            for view, image in rgb.items():
                Image.fromarray(image).save(args.out/f'first_{view}.png')
        return action

    def before_step(step, token):
        env.robot.expected_task_control=(step,token,transport.before_first_action)

    def after_step(step, frame, token, _hands):
        nonlocal first_reached
        commands[frame]=token
        elapsed=(env.scene.physics_step-ready.physics_step)*env.scene.dt_s
        event=door.record(env.contacts,elapsed)
        if event['door_deg']>50 and first_reached is None:
            first_reached=elapsed
        evidence=dict(env.robot.last_task_control, frame_index=frame,
                      relative_physics_step=step-ready.physics_step, input_token=token, **event)
        controls.write(json.dumps(evidence,default=json_default)+'\n')

    stop='time_limit' if expert is None else 'expert_complete'
    # SONIC starts from the published startup motion, not from the first folder its reference directory lists
    # (that order depends on the filesystem; a3/startup_reference.py).
    from .startup_reference import write_startup_reference
    sonic_reference=write_startup_reference(args.out/'sonic_startup_reference')
    with fridge_scale_context(case), room_transfer_context(case), (args.out/'controls.jsonl').open('x') as controls, FridgeOpenPilot(
            execution,neutral,'eai_fridge_pico_collection_sole_outline',args.out,sonic_reference_dir=sonic_reference) as env, TemporaryDirectory(prefix='a3_b6_eval_') as socket:
        if args.policy:
            connection=Path(socket)/'run'
            connection.symlink_to(args.out.resolve(),target_is_directory=True)
            policy=policy_client.PolicyClient(connection,policy=args.policy,task=INSTRUCTION)
        try:
            run_b4_episode(env,execution['collection_randomization']['seed'],(),get_action,
                transport.submit,send_token,frames=frames,on_frame=observe,on_ready=initialize,
                before_step=before_step,on_step=after_step,strict_budget=expert is None)
        except ExpertFailure:
            stop='fall'
        finally:
            for resource in (policy,camera):
                if resource is not None:
                    resource.close()
        report=dict(seed=args.seed,policy=args.policy or 'expert_smoke',start_physics_step=ready.physics_step,
                    target_duration_s=frames/FPS,success=first_reached is not None and door.first_handle_contact is not None and stop!='fall',
                    simulated_s=(env.scene.physics_step-ready.physics_step)*env.scene.dt_s,
                    start_condition='five_stable_B6_frames', first_reached_s=first_reached,
                    startup_handoff=transport.startup_handoff,stop=stop, queries=queries, **door.summary())
        with (args.out/'capture.npz').open('wb') as file:
            np.savez_compressed(file,body_q=np.asarray([f['body_q'] for f in recorded],np.float32),
                                sim_time=np.asarray([f['sim_time_s'] for f in recorded]),
                                frame_index=np.asarray([f['frame_index'] for f in recorded]),
                                state44=np.asarray([f['state44'] for f in recorded],np.float32))
        report['stop_reason'] = stop
        report['camera_profile'] = camera_profile
        report['scene_seed'] = case['scene_seed']
        report['inference_seed'] = inference_seed
        report['case'] = case
        report['input_mode'] = 'reference' if expert is not None else 'model'
        report['wall_s'] = {'ended': time.monotonic() - start_time}
        (args.out/'policy_result.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(report),flush=True)

if __name__=='__main__':
    main()
