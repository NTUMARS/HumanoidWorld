"""Native A26 closed loop through the shared policy API, or expert command replay."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import sys
import time
import numpy as np

REPO = Path(__file__).resolve().parents[2]
for p in (REPO/'src', REPO/'evaluation'):
    sys.path.insert(0, str(p))
from evaluation.a26.contract import apply_action
from humanoid_newton.cli.hb import real_robot_block
from humanoid_newton.env.registry import load_task_config, load_task_class
from humanoid_newton.env.task_env import ExpertFailure
from humanoid_newton.collect.recorder import EpisodeRecorder, write_json, dumps_line


def state44(env):
    from policy_client import state44 as pack_state
    obs, hands = env.robot.obs, env.robot.hand_state()
    return pack_state(obs['body_q'], hands['left'], hands['right'], obs['floating_base_pose'][3:7])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed',type=int,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--policy', default='A26ACT/best50')
    parser.add_argument('--task-config', default='a26_turn_on_light',
                        choices=['a26_turn_on_light', 'a26_turn_on_light_wide20'])
    parser.add_argument('--replay', action='store_true')
    parser.add_argument('--expert-actions',type=Path,help='Explicit recorded complete hybrid78 commands (.npy), for replay only')
    parser.add_argument('--budget-s',type=float,default=60.)
    parser.add_argument('--generalization',action='store_true',help='Resolve the immutable350-case A26 protocol')
    parser.add_argument('--generalization-version',choices=['v2','v3'],default='v2')
    parser.add_argument('--checkpoint',type=Path)
    parser.add_argument('--policy-python',type=Path)
    parser.add_argument('--task-text', help='Instruction used by the shared queue/server')
    parser.add_argument('--source-initial-state',type=Path,help='Expert replay diagnostic only: restore recorded joint positions and estimated initial velocities')
    args = parser.parse_args()
    if args.replay and args.expert_actions is None:
        parser.error('--replay requires --expert-actions; no private debug recording is inferred')
    if real_robot_block('a26-act-evaluation'):
        raise RuntimeError('Real-robot guard refused simulation startup')
    output = args.output.resolve()
    output.mkdir(parents=True,exist_ok=False)
    config = load_task_config(args.task_config)
    randomization = config['randomization']['L3']['robot']
    case=None;run_overrides={};condition={}
    if args.generalization:
        if args.generalization_version=='v3':
            from evaluation.a26.generalization_v3 import pick
        else:
            from evaluation.a26.generalization import pick
        from evaluation.a26.generalization_runtime import prepare
        case=pick(args.seed);config,run_overrides,condition=prepare(case)
    report = dict(task='A26',task_config=args.task_config,seed=args.seed, frame_fps=50, policy=args.policy,
        evaluation_started=False, success=False, mode='expert_replay' if args.replay else 'closed_loop',
        budget_s=args.budget_s, source_contract='a26_g1_hybrid78_v1', policy_uses_expert=False,
        replan_frames=16, training_distribution=dict(levels=['L3'],xy_half_range_m=randomization['xy_m'],
                                                   yaw_half_range_deg=randomization['yaw_deg']))
    recorder = None
    from humanoid_newton.tasks.a26_checker import A26Checker,Observation
    checker=A26Checker(on_angle_rad=config['success']['on_angle_rad'])
    expert_socket=args.policy.startswith('A26ExpertReplay/')
    if expert_socket:report.update(mode='expert_dataset_socket_replay',policy_uses_expert=True)
    if case:report['generalization']=condition
    started = time.monotonic()
    try:
        with ExitStack() as stack:
            client = None
            if not args.replay:
                from policy_client import PolicyClient
                overrides={k:v for k,v in [('checkpoint_path',args.checkpoint),('python',args.policy_python)] if v is not None}
                task_text='Walk to the wall switch and turn on the room light.' if case and case['category']=='E' and case['parameters'].get('carry')=='switch_only' else 'Walk to the switch beside the refrigerator and turn on the room light.'
                task_text=args.task_text or task_text
                report['task_text']=task_text
                client = PolicyClient(output, policy=args.policy, task=task_text,config_overrides=overrides)
                stack.callback(client.close)
                report['policy_server'] = client.report
            config['episode']['max_duration_s'] = args.budget_s+.1
            env = stack.enter_context(load_task_class(args.task_config)(config, dict(output_dir=str(output), frame_fps=50,
                arm_control='reference_pd', sonic_startup_timeout_s=600.,**run_overrides)))
            layout_seed=case['layout_seed'] if case else args.seed
            if case and case['category']=='D':
                from evaluation.a26.generalization import arm_offsets
                from evaluation.a26.generalization_runtime import limits_ok,room_clearance
                env.setup();nominal=env.start_upper_body
                for attempt,offsets in enumerate(arm_offsets(case['seed']),1):
                    env.start_upper_body=nominal
                    if not limits_ok(env,offsets):continue
                    target=np.asarray(nominal(),float).copy()
                    for name,offset in offsets.items():target[env.robot.names.index(name)]+=offset
                    env.start_upper_body=lambda:target.copy()
                    env.reset(layout_seed,['L3']);safe,clearance=room_clearance(env,.03)
                    if safe:
                        condition['arm_initialization']=dict(offsets_rad=offsets,draw=attempt,clearance=clearance);break
                else:raise RuntimeError('No collision-free D posture after64 deterministic draws')
            else:
                # V3 E has already baked its shared relative layout into the
                # config and zeroed L3 offsets. Keep its actual reset RNG seed
                # unique across all 50 rollouts, independently of layout pairing.
                reset_seed=args.seed if case and case['category']=='E' and case['parameters'].get('carry')=='switch_only' else layout_seed
                env.reset(reset_seed, ['L3'])
            if args.source_initial_state:
                if not expert_socket:raise ValueError('Recorded source initialization is only allowed for the expert diagnostic adapter')
                source=[]
                with args.source_initial_state.open() as stream:
                    for _,line in zip(range(3),stream):source.append(json.loads(line))
                from evaluation.a26.source_initialization import restore_initial
                report['source_initialization']=restore_initial(env,source)
            env.stage = 'expert_replay' if args.replay or expert_socket else 'policy'
            env.bad_contacts=[];env.index_contact=False;env.events=[];env.stance_hold=None
            wall_check=None
            if case and case['category']=='E' and case['parameters'].get('carry')=='switch_only':
                from evaluation.a26.source_wall_check import SourceWallCheck
                wall_check=SourceWallCheck(env,case['parameters']['wall'])
            env.robot.set_empty_wrist_reference([0.,0.],transition_s=.4)
            write_json(output/'initialization.json', dict(resolved=env.episode,
                actual_frame0_base_pose=env.robot.obs['floating_base_pose'],rollout_seed=args.seed,
                layout_seed=layout_seed,native_reset_seed=env.episode['seed'],condition=condition))
            recorder = EpisodeRecorder(output/'episode',task_id=args.task_config,config_name=report['mode'],seed=args.seed,levels=['L3'])
            recorder.begin(env)
            actions = np.load(args.expert_actions) if args.replay else None
            if actions is not None and (actions.ndim!=2 or actions.shape[1]!=78 or not np.isfinite(actions).all()):
                raise ValueError('Replay requires finite N x 78 complete command rows')
            cameras = None
            if client is not None:
                from evaluation.live_cameras import LiveCameraProcess
                from evaluation.a26.generalization_cameras import GeneralizationCameras
                first = env.frame_state()
                metadata=env.scene.metadata()
                if case:metadata=dict(metadata,a26_generalization=case)
                cameras = LiveCameraProcess(output/'live_cameras',dict(metadata=metadata,first=first,
                    steps_per_frame=1),camera_class=GeneralizationCameras,hybrid=False)
                stack.callback(cameras.close)
            trace = stack.enter_context((output/'actions.jsonl').open('x'))
            query_log = stack.enter_context((output/'queries.jsonl').open('x'))
            if client is not None:
                (output/'queries').mkdir()
            light_history=[]
            chunk=None
            stable_ticks=0
            report['evaluation_started']=True
            steps = len(actions) if actions is not None else round(50*args.budget_s)
            for i in range(steps):
                light_history.append(dict(a26_task=env.task_state()))
                if actions is not None:
                    action=actions[i]
                else:
                    if i % 16 == 0:
                        if real_robot_block('a26-act-evaluation-monitor'):
                            raise RuntimeError('Real-robot guard stopped evaluation')
                        frame=env.frame_state()
                        images=cameras.render(dict(index=i,body_q=frame['body_q'],a26_task=frame['a26_task'],light_history=light_history))
                        if case:
                            from evaluation.a26.generalization import post_image
                            images={view:post_image(case,view,rgb,i) for view,rgb in images.items()}
                        if i==0:
                            from PIL import Image
                            Image.fromarray(np.concatenate([images['ego_view'],images['chest']],axis=1)).save(output/'policy_first_frame.jpg')
                        if any(image.std()<2. for image in images.values()):
                            raise RuntimeError('Blank policy camera')
                        observed_state=state44(env)
                        query_seed=1234+args.seed+i
                        meta,reply=client.predict(frame=i,history_frame=i,current=images,history=images,
                            state=observed_state,past_actions=np.zeros((40,78),np.float32),history_valid=np.zeros(40,np.float32),seed=query_seed)
                        assert meta['execution_steps']>=16 and reply['action'].shape[1]==78
                        chunk=reply['action'][:16]
                        np.savez_compressed(output/'queries'/f'{i:06d}.npz',state=observed_state,
                            ego_view=images['ego_view'],chest=images['chest'],action=chunk,seed=np.array(query_seed))
                        query_log.write(dumps_line(dict(frame=i,physics_step=env.scene.physics_step,
                            sim_time_s=env.scene.sim_time_s,seed=query_seed,reply=meta))+'\n')
                        query_log.flush()
                    action=chunk[i%16]
                scene_command=action
                if case and case['category']=='E':
                    from evaluation.a26.generalization_runtime import scene_action
                    scene_command=scene_action(action,condition['action_frame_calibration'])
                apply_action(env,scene_command)
                trace.write(dumps_line(dict(frame=i,physics_step=env.scene.physics_step,action=action,scene_action=scene_command))+'\n')
                env.control_period(1)
                wall_violation=wall_check.update(env,i) if wall_check is not None else None
                success=bool(env.run_reward())
                stable_ticks=stable_ticks+1 if success else 0
                checked=checker.update(Observation.from_env(env))
                if checked['success']!=(stable_ticks>=15):raise RuntimeError('Independent checker disagrees with native hold verdict')
                if i%100==0:
                    print('A26 frame',i,'light',env.task_state()['light_on'],'contacts',len(env.bad_contacts),flush=True)
                if wall_violation:
                    report['stop_reason']='Measured source mounting-wall penetration';break
                if actions is None and stable_ticks>=15:
                    report['success']=True;report['stop_reason']='Native predicates passed continuously for 0.3 s';break
                if env.bad_contacts:
                    report['stop_reason']='Native unintended contact';break
            if actions is not None:
                report['success']=bool(env.run_reward())
            report.update(native_predicates=env.reward.summary(),task_state=env.task_state(),
                          checker=checker.last,
                          action_rows=i+1,sim_time_s=env.scene.sim_time_s,
                          stop_reason=report.get('stop_reason','Expert replay completed' if actions is not None else 'Policy budget elapsed'))
            if wall_check is not None:report['source_wall_check']=wall_check.report()
            write_json(output/'contact_evidence.json',dict(bad_contacts=env.bad_contacts,events=env.events))
            recorder.finish(report)
            recorder=None
    except ExpertFailure as error:
        report.update(success=False,stop_reason=str(error),native_failure=True)
        if not report['evaluation_started']:
            report['infrastructure_error']=f'Startup ExpertFailure before policy execution: {error}'
    except Exception as error:
        import traceback
        report.update(infrastructure_error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
        print(report['traceback'],flush=True)
    finally:
        report['wall_s']=time.monotonic()-started
        if recorder is not None:
            recorder.finish(report)
        write_json(output/'policy_result.json',report)
    if report.get('infrastructure_error'):
        raise SystemExit(2)
    raise SystemExit(0 if report['success'] else 1)


if __name__ == '__main__':
    main()
