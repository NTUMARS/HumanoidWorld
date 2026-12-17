"""Run one basket-transfer policy episode on the registered Newton scene."""

import argparse
from collections import deque
from contextlib import ExitStack
from importlib.metadata import version
import json
from pathlib import Path
import sys

import numpy as np

from humanoid_newton.cli.hb import real_robot_block
from humanoid_newton.collect.recorder import EpisodeRecorder, dumps_line, write_json
from humanoid_newton.env.registry import TaskConfigError, load_task_class, load_task_config, validate_task_config
from humanoid_newton.env.robot import HAND_OPEN
from humanoid_newton.env.task_env import EpisodeTimeout, ExpertFailure
from humanoid_newton.expert.grasp import _hand_open_check
from humanoid_newton.expert.manipulation_object import RigidShapeObject
from humanoid_newton.rendering.episode_render import VideoWriter, raw_gray_fraction
from rigid_live_cameras import LiveCameraProcess, SIZE, VIEWS

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO/'evaluation'))
from policy_client import PolicyClient, resolve_policy, state44
import control_rate  # noqa: E402  (evaluation/control_rate.py)

TASK = 'example_transfer_basket'
POLICY = 'ACT/a20_b512_s4000'
FPS, REPLAN, HISTORY = 30, 12, 40
PLAIN_BUDGET_S = 60.
PLAIN_SEEDS = range(100, 150)  # A20 plain cohort in data/eval/e50_1116/manifest.json.
INFERENCE_SEED = 42
SAMPLING_SEED_STRIDE = 100000
GREY_VOID = .3  # Same raw OVRTX background-grey criterion as b6_policy_eval.


def predict(policy, frame, images, state, history, seed):
    past = np.zeros((HISTORY, 76), np.float32)
    valid = np.zeros(HISTORY, np.float32)
    if len(history):
        past[-len(history):] = history
        valid[-len(history):] = 1.
    return policy.predict(frame=frame, history_frame=frame, current=images, history=images,
                          state=state, past_actions=past, history_valid=valid, seed=seed*SAMPLING_SEED_STRIDE+frame)


def recording_paths(dataset, episode_index):
    """Resolve the selected episode's Parquet and RGB files from its export."""
    info = json.loads((dataset/'meta/info.json').read_text())
    fields = dict(episode_index=episode_index, episode_chunk=episode_index//info['chunks_size'])
    return (info['data_path'].format(**fields),
            {view: dataset/info['video_path'].format(video_key=f'observation.images.{view}', **fields) for view in VIEWS})


def check_recording(policy, dataset, output, seed, policy_name, episode_index=0):
    """Check the training revision with exact recorded RGB and measured action history."""
    import hashlib
    import cv2
    import pyarrow.parquet as pq

    relative, videos = recording_paths(dataset, episode_index)
    if policy_name == POLICY:
        root = Path(resolve_policy(policy_name)['checkpoint_path'])
        stats = json.loads((root/'dataset_stats.json').read_text())
        with (dataset/relative).open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != stats['parquet_sha256'][relative]:
                raise ValueError('Recorded episode differs from the training statistics manifest')
    keys = ['observation.state', 'observation.inspire_left_hand_state',
            'observation.inspire_right_hand_state', 'observation.projected_gravity', 'action.motion_token']
    columns = pq.read_table(dataset/relative, columns=keys).to_pydict()
    body, left, right, gravity, token = (np.asarray(columns[k], np.float32) for k in keys)
    if body.shape[1] == 43:
        # The old state43 export interleaved the virtual left hand before the right arm.
        body = np.column_stack((body[:, :22], body[:, 29:36]))
    elif body.shape[1] == 41:
        body = body[:, :29]
    else:
        raise ValueError(f'Unsupported basket export state layout: {body.shape}')
    state = np.column_stack((body, left, right, gravity))
    action = np.column_stack((token, left, right))
    results = []
    initial = None
    for frame in (0, 120, 300):
        images = {}
        for view in VIEWS:
            video = cv2.VideoCapture(str(videos[view]))
            try:
                video.set(cv2.CAP_PROP_POS_FRAMES, frame)
                ok, bgr = video.read()
                if not ok:
                    raise ValueError(f'Could not decode {view} frame {frame}')
                images[view] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            finally:
                video.release()
        # At the first training frame the history window is padded with that frame.
        history = action[max(0, frame-HISTORY):max(frame, 1)]
        meta, reply = predict(policy, frame, images, state[frame], history, seed)
        predicted = reply['action'][:16]
        expected = action[frame:frame+16]
        x, y = predicted[:, :64], expected[:, :64]
        cosine = np.sum(x*y, axis=1)/np.maximum(np.linalg.norm(x, axis=1)*np.linalg.norm(y, axis=1), 1e-8)
        results.append(dict(frame=frame, action_shape=list(predicted.shape), step_s=meta['head_s'],
                            mean_token_cosine=float(cosine.mean()),
                            mean_hand_error=float(np.abs(predicted[:, 64:]-expected[:, 64:]).mean())))
        if frame == 0:
            initial = dict(images=images, state=state[0])
    write_json(output/'recorded_inference.json', results)
    print(json.dumps(results), flush=True)
    return initial


def training_start(dataset, seed):
    """Resolve the first native frame of the training episode for this seed."""
    with (dataset/'meta/sim_episodes.jsonl').open() as stream:
        matches = [episode for episode in map(json.loads, stream)
                   if episode['seed'] == seed and episode['levels'] == ['L1', 'L3']
                   and episode['task'] == TASK and episode['trimmed_leading_frames'] == 0]
    if len(matches) != 1:
        raise ValueError(f'Training start requires one untrimmed L1+L3 basket episode for seed {seed}')
    episode = matches[0]
    source = REPO/episode['provenance']['source_run']/'episode'
    metadata = json.loads((source/'metadata.json').read_text())
    with (source/'frames.jsonl').open() as stream:
        frame = json.loads(next(stream))
    if frame['frame_index'] != 0 or frame['sim_time_s'] != 0:
        raise ValueError('Native training recording is missing frame 0')
    return dict(source=source, metadata=metadata, joints=np.asarray(frame['joint_q_full'], np.float32),
                frames=episode['length'], episode_index=episode['episode_index'])


def training_video(dataset, frames, stack, episode_index):
    """Read the training cameras at policy query times, holding the final frame when the clip ends."""
    import cv2

    readers = {}
    _, videos = recording_paths(dataset, episode_index)
    for view, path in videos.items():
        reader = cv2.VideoCapture(str(path))
        stack.callback(reader.release)
        if not reader.isOpened() or reader.get(cv2.CAP_PROP_FRAME_COUNT) != frames or reader.get(cv2.CAP_PROP_FPS) != FPS:
            raise ValueError(f'Training video has unexpected length or frame rate: {path}')
        readers[view] = reader
    last = -1
    images = {}

    def at(frame):
        nonlocal last, images
        target = min(frame, frames-1)
        if target < last:
            raise ValueError('Training video queries must advance in time')
        if target != last:
            images = {}
            for view, reader in readers.items():
                for _ in range(last+1, target):
                    if not reader.grab():
                        raise ValueError(f'Could not advance {view} to training frame {target}')
                ok, bgr = reader.read()
                if not ok or bgr.shape != (SIZE[1], SIZE[0], 3):
                    raise ValueError(f'Could not read {view} training frame {target} at the policy resolution')
                images[view] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            last = target
        return target, images

    return at


def rollout(policy, output, seed, budget, stack, report, task_config, initial=None, generalization=None,
            *, inference_seed=INFERENCE_SEED):
    from gear_sonic.utils.teleop.zmq.zmq_planner_sender import build_command_message, pack_pose_message

    run = dict(name='policy', output_dir=str(output), frame_fps=FPS)
    if generalization is not None:
        run.update(generalization.run_options())
    env = stack.enter_context(load_task_class(TASK)(task_config, run))
    levels = () if generalization is not None else ('L1', 'L3')
    env.reset(seed, levels)
    report.update(scene_seed=seed, inference_seed_base=inference_seed, sampling_seed_stride=SAMPLING_SEED_STRIDE,
                  randomization=env.episode['randomization'])
    scene, robot = env.scene, env.robot
    recorded_video = initial.get('video') if initial is not None else None
    env._recording = False
    # The recorded start has both thumbs at the vendor open position.
    robot.set_hands(HAND_OPEN, HAND_OPEN)
    for side in ('left', 'right'):
        _hand_open_check(env, side, HAND_OPEN, 3.)
    debug = robot.latest_debug() or {}
    token0 = np.asarray(debug.get('token_state', []), np.float32)
    if token0.shape != (64,) or not np.isfinite(token0).all():
        raise RuntimeError('SONIC did not publish a finite initial token')
    tick = 0

    def send(token, enter=False):
        nonlocal tick
        if enter:
            robot._send(build_command_message(start=True, stop=False, planner=False))
        packet = pack_pose_message(dict(token_state=token.reshape(1, 64), frame_index=np.array([tick], np.int64)),
                                   topic='pose', version=4)
        with robot.lock:
            robot._packet, robot._packet_new = packet, True
        tick += 1

    for i in range(25):
        send(token0, enter=i < 5)
        env.control_period(1)
    if initial is not None:
        if initial['metadata'] != json.loads(dumps_line(scene.metadata())):
            raise ValueError('Training frame and evaluation have different scene or physics metadata')
        joints = initial['joints']
        if joints.shape != scene.host('joint_q').shape or not np.isfinite(joints).all():
            raise ValueError('Training joint positions do not match the live scene')
        scene.write_joint_state(joints)
        robot.reseed(preserve_hands=True)
        report['training_start'] = dict(source=initial['source'], episode_index=initial['episode_index'],
                                        frame=0, zero_initial_velocities=True,
                                        joint_q_max_error=float(np.max(np.abs(scene.host('joint_q')-joints))),
                                        recorded_observation_frame=0)
        if recorded_video is not None:
            report['training_start'].update(camera_source='training_video', proprioception_source='live',
                                            training_video_frames=initial['frames'])
    if generalization is not None:
        generalization.restore(env, report)
    env.stage = 'policy'
    scene.reset_clock()
    env._frame_index, env._next_frame_step = -1, 0
    env.reward.reset()
    env.target = RigidShapeObject(env, 'basket', env.config['expert']['grasp_shape'], max_closure=.5)
    env.right_hand_body = scene.body_index('env_0/g1/right_hand_base_link')
    env.start_poses = np.asarray(scene.body_q()).copy()
    env.static_ids = [i for i, label in enumerate(scene.labels) if '/g1/' not in label and i not in env.target.bodies]
    env.max_prop_displacement_m, env.trace = 0., []
    basket_z0 = env.basket_pose()[0][2]
    recorder = EpisodeRecorder(output/'episode', task_id=TASK, config_name='policy', seed=seed, levels=levels)
    recorder.begin(env)
    stack.callback(lambda: recorder.finish(report))
    if recorded_video is None:
        camera_init = dict(metadata=scene.metadata(), first=dict(body_q=scene.body_q()), steps_per_frame=1)
        camera_kwargs = {}
        if generalization is not None:
            from basket_generalization import GeneralizationCameras
            camera_init.update(generalization.camera_options())
            camera_kwargs['camera_class'] = GeneralizationCameras
        cameras = LiveCameraProcess(output/'live_cameras', camera_init, **camera_kwargs)
        stack.callback(cameras.close)
    writer = VideoWriter(output/'policy_cameras.mp4', (SIZE[0]*2, SIZE[1]), FPS)
    stack.callback(writer.close)
    log = stack.enter_context((output/'policy_trace.jsonl').open('x'))
    history = deque(maxlen=HISTORY)
    held = token0
    chunk = None
    previous_hands = None
    execution = control_rate.Execution(FPS)  # control-rate execution (evaluation/control_rate.py, FLASH)
    report['execution'] = execution.record
    poly = dict(chunk=None, t0=0.)
    env._recording = True

    def on_frame(row):
        nonlocal chunk, previous_hands
        frame = row['frame_index']
        left, right = (row['inspire_state'][side] for side in ('left', 'right'))
        if previous_hands is not None:
            history.append(np.r_[held, previous_hands])
        previous_hands = np.r_[left, right]
        if frame % REPLAN == 0:
            if real_robot_block('basket-policy-monitor'):
                raise RuntimeError('Real-robot controller started during the simulation')
            if recorded_video is None:
                images = cameras.render(dict(index=frame, body_q=row['body_q']))
                if report.get('protocol') == 'plain':
                    grey = max(raw_gray_fraction(images[view]) for view in VIEWS)
                    if grey > GREY_VOID:
                        report.setdefault('grey_frames', []).append(dict(frame=frame, share=round(grey, 3)))
            else:
                image_frame, images = recorded_video(frame)
            state = state44(robot.obs['body_q'], left, right, row['base_pose_world'][3:7])
            if initial is not None and recorded_video is None and frame == 0:
                report['training_start']['live_state_max_error'] = float(np.max(np.abs(state-initial['state'])))
                images, state = initial['images'], initial['state']
            meta, reply = predict(policy, frame, images, state, history or [np.r_[token0, left, right]], inference_seed)
            chunk = reply['action']
            if meta['execution_steps'] < REPLAN:
                raise ValueError('Policy chunk is shorter than the requested execution interval')
            poly.update(chunk=execution.query(meta, reply), t0=scene.sim_time_s)
            image = np.concatenate([images[view] for view in VIEWS], axis=1)
            for _ in range(min(REPLAN, budget-frame)):
                writer.write(image)
            entry = dict(frame=frame, sampling_seed=inference_seed*SAMPLING_SEED_STRIDE+frame,
                         inference_s=meta['head_s'], position=robot.pelvis_pose()[0].tolist(),
                         basket=env.basket_pose()[0].tolist(), right_hand=right)
            if recorded_video is not None:
                entry['training_image_frame'] = image_frame
            log.write(json.dumps(entry)+'\n')
            log.flush()
            print(json.dumps(entry), flush=True)

    env.on_frame.append(on_frame)
    try:
        env._emit_frame()
        while env._frame_index < budget-1:
            sent = None
            if chunk is not None:
                action = chunk[env._frame_index % REPLAN]
                held, hands = action[:64], np.clip(action[64:], 0., 1.)  # held: the executed history (30 Hz row)
                value = execution.period(poly['chunk'], scene.sim_time_s - poly['t0'])
                if value is not None:  # FLASH: the polynomial at this 20 ms control period
                    sent, hands = value[:64].astype(np.float32), np.clip(value[64:76], 0., 1.)
                robot.set_hands(hands[:6], hands[6:])
            send(held if sent is None else sent)
            env.control_period(1)
        report['stop_reason'] = 'policy budget elapsed'
    except (EpisodeTimeout, ExpertFailure) as stop:
        report['stop_reason'] = str(stop)
        report['task_failure'] = True
    except Exception as error:
        report['stop_reason'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        write_json(output/'basket_contact_trace.json', env.trace)
        report.update(sim_time_s=scene.sim_time_s, frames=recorder.frames,
                      standing=env.reward.standing(),
                      final_basket_xyz=env.basket_pose()[0].tolist(),
                      max_basket_lift_m=max((r['basket_position_m'][2]-basket_z0 for r in env.trace), default=0.),
                      destination_support_periods=getattr(env, 'destination_support_periods', 0),
                      independent_support_periods=getattr(env, 'independent_support_periods', 0),
                      max_other_prop_displacement_m=env.max_prop_displacement_m)


def score_plain(report, output, budget):
    """Apply the published A20 support criterion to a valid plain rollout."""
    from basket_generalization import historical_score
    from basket_generalization_report import check_policy_video

    if report.get('grey_frames'):
        return dict(invalid=True, success=None, invalid_reason='OVRTX background-grey policy frames')
    video = check_policy_video(output, report['frames'], budget)
    trace = json.loads((output/'basket_contact_trace.json').read_text())
    return dict(video=video, **historical_score(report, trace))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--policy', default=POLICY)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--seed', type=int, help='Episode seed (default: first plain seed for a plain rollout)')
    parser.add_argument('--list-plain-seeds', action='store_true', help='Print the 50 fixed seeds, one per line')
    parser.add_argument('--budget-s', type=float, default=PLAIN_BUDGET_S)
    parser.add_argument('--generalization-plan', type=Path, help='Optional frozen supplement manifest')
    parser.add_argument('--generalization-case', help='Frozen A20 case ID, optionally prefixed by model/')
    parser.add_argument('--robot-start-xy-m', type=float, nargs=2, metavar=('X', 'Y'),
                        help='Override the L3 robot XY half-ranges in metres for this rollout')
    parser.add_argument('--recorded-dataset', type=Path, help='Optional training episode inference before rollout')
    parser.add_argument('--training-start', action='store_true',
                        help='Restore the recorded episode for --seed and use its first observation once')
    parser.add_argument('--training-images', action='store_true',
                        help='Use training RGB at every query with live proprioception (requires --training-start)')
    parser.add_argument('--offline-only', action='store_true', help='Stop after the recorded inference')
    args = parser.parse_args()
    if args.list_plain_seeds:
        print(*PLAIN_SEEDS, sep='\n')
        return
    if args.output is None:
        parser.error('A rollout needs --output')
    budget = round(args.budget_s*FPS)
    if budget < 1 or (args.offline_only and not args.recorded_dataset):
        parser.error('Expected a positive budget and a recorded dataset in offline-only mode')
    if args.training_start and (not args.recorded_dataset or args.offline_only or args.robot_start_xy_m is not None):
        parser.error('--training-start needs --recorded-dataset and the original start configuration')
    if args.training_images and not args.training_start:
        parser.error('--training-images needs --training-start')
    if real_robot_block('basket-policy'):
        raise SystemExit(75)
    task_config = load_task_config(TASK)
    generalization = None
    renderer = None
    inference_seed = INFERENCE_SEED
    if args.generalization_case:
        if args.training_start or args.recorded_dataset or args.robot_start_xy_m is not None or args.budget_s != 60:
            parser.error('Generalization uses the fixed 60 s live-observation protocol without diagnostic overrides')
        from basket_generalization import Generalization, case_seed, historical_score, inference_base
        from basket_scene_lock import DEFAULT_LOCK, validate_renderer
        generalization = Generalization(args.generalization_case, args.seed, args.generalization_plan or DEFAULT_LOCK)
        args.seed = case_seed(generalization.case)
        renderer = validate_renderer(generalization.plan)
        inference_seed = inference_base(generalization.case, INFERENCE_SEED)
        task_config = generalization.configure(task_config)
        validate_task_config(task_config, TASK, source='generalization')
    diagnostic_overrides = (args.recorded_dataset is not None or args.robot_start_xy_m is not None
                            or args.budget_s != PLAIN_BUDGET_S)
    if args.seed is None:
        args.seed = 0 if diagnostic_overrides else PLAIN_SEEDS[0]
    plain = generalization is None and not diagnostic_overrides and args.seed in PLAIN_SEEDS
    start_ranges = task_config['randomization']['L3']['robot']
    if args.robot_start_xy_m is not None:
        start_ranges['xy_m'] = args.robot_start_xy_m
        try:
            validate_task_config(task_config, TASK, source='--robot-start-xy-m')
        except TaskConfigError as error:
            parser.error(str(error))
    output = args.output.resolve()
    if len(str(output/'policy.sock').encode()) > 107:
        parser.error('Use a shorter --output path for the Unix policy socket')
    output.mkdir(parents=True, exist_ok=False)
    cfg = resolve_policy(args.policy)
    if cfg['action_space'] != 'sonic_dfx6':
        parser.error('Basket evaluation requires the SONIC token and two DFX6 hands')
    task_text = task_config['instruction'].strip()
    if cfg['name'] == POLICY:
        # the training instruction: dataset_stats.json in local training outputs; the published checkpoint
        # (HF act a20-basket-transfer/b512-trimv2/step-004000) carries it as config.json task_text
        checkpoint = Path(cfg['checkpoint_path'])
        stats = checkpoint/'dataset_stats.json'
        task_text = (json.loads(stats.read_text())['instruction'] if stats.is_file()
                     else json.loads((checkpoint/'config.json').read_text())['task_text'])
    report = dict(task=TASK, policy=cfg['name'], seed=args.seed, budget_s=args.budget_s,
                  diagnostic_only=not plain, robot_start_ranges=start_ranges)
    if renderer is not None:
        report['renderer'] = renderer
    if plain:
        report.update(protocol='plain', renderer_version=version('ovrtx'),
                      sampling_seed_stride=SAMPLING_SEED_STRIDE)
    try:
        initial = training_start(args.recorded_dataset, args.seed) if args.training_start else None
        with ExitStack() as stack:
            policy = PolicyClient(output, policy=cfg['name'], task=task_text)
            stack.callback(policy.close)
            report['policy_server'] = policy.report
            if args.training_images:
                initial['video'] = training_video(args.recorded_dataset, initial['frames'], stack, initial['episode_index'])
            elif args.recorded_dataset:
                episode_index = initial['episode_index'] if initial is not None else 0
                recorded = check_recording(policy, args.recorded_dataset, output, inference_seed, cfg['name'], episode_index)
                if initial is not None:
                    initial.update(recorded)
            if not args.offline_only:
                rollout(policy, output, args.seed, budget, stack, report, task_config, initial, generalization,
                        inference_seed=inference_seed)
        if plain:
            report.update(score_plain(report, output, budget))
        elif generalization is not None:
            trace = json.loads((output/'basket_contact_trace.json').read_text())
            report.update(historical_score(report, trace))
            if renderer is not None and report.get('grey_frames'):
                report.update(invalid=True, success=None, invalid_reason='OVRTX background-grey policy frames')
    except Exception as error:
        report['stop_reason'] = f'{type(error).__name__}: {error}'
        if plain:
            report.update(invalid=True, success=None)
        raise
    finally:
        write_json(output/'policy_result.json', report)


if __name__ == '__main__':
    main()
