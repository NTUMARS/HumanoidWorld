"""Camera-conditioned native token policy evaluation in the collection task.

The expert's staged controller is never called. Its raw reward is retained, while
observable task predicates are also reported without requiring expert stage labels.
"""
import argparse
import gc
import json
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np

# Checks recorded but not required for success (drop the release predicate).
OPTIONAL_CHECKS=frozenset({'released_at_box'})
SUCCESS_RULE='all_physical_checks_except_release_v1'

# Resolve the checkout from this file, so the runner works wherever the repository
# is cloned. Runtime modules are delivered next to this file.
REPO = Path(__file__).resolve().parents[2]
_HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(_HERE), str(REPO/'src'), str(REPO/'evaluation'), str(REPO/'evaluation/runners'), str(REPO/'whole_body_controller'), str(REPO/'whole_body_controller/external_dependencies/unitree_sdk2_python')]
os.environ['PYTHONPATH'] = os.pathsep.join(sys.path[:7])
os.environ['CYCLONEDDS_HOME'] = str(REPO/'whole_body_controller/runtime/cyclonedds')
from humanoid_newton.collect.recorder import EpisodeRecorder, to_jsonable
from humanoid_newton.env.registry import load_task_config
from humanoid_newton.env.task_env import ExpertFailure, EpisodeTimeout
from trolley_sonic_only_20261113 import SonicTrolleyTask
from humanoid_newton.env.robot import RobotManager
from humanoid_newton.rendering.episode_render import VideoWriter
from humanoid_newton.expert.hands import OPEN_TOLERANCE_RAD
from humanoid_newton.cli.hb import real_robot_block
from policy_client import PolicyClient, PreviewStop, state44
from rigid_live_cameras import LiveCameraProcess


def write(p, value):
    p.write_text(json.dumps(value,indent=2,default=to_jsonable)+'\n')


def bootstrap():
    # Reuse the exact collection runtime (2 substeps and LowState relay), without
    # invoking its expert collector or changing the shared source.
    p = _HERE/'trolley_substeps2_lowstate_relay.py'
    source = p.read_text().rsplit("runpy.run_path(",1)[0]
    exec(compile(source,str(p),'exec'),{'__file__':str(p),'__name__':'collection_runtime'})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--policy',required=True)
    parser.add_argument('--task-config',type=Path,required=True)
    parser.add_argument('--seed',type=int,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--policy-device',default='cuda:0')
    parser.add_argument('--render-gpu',default=None,help='Optional physical GPU for the renderer child')
    # A10 visual-appearance conditions: identical option surface to b4/b6/b7.
    from humanoid_newton.rendering.scene_appearance import (add_appearance_arguments,
        appearance_from_args, appearance_metadata, write_appearance_record)
    add_appearance_arguments(parser)
    # A10 generalization conditions: appearance preset / display-only scene edits / image transforms
    # from one JSON (rendering/eval_conditions.py). Without the flag the rollout is exactly as before.
    parser.add_argument('--eval-conditions',type=Path,default=None,help='Optional evaluation-condition JSON')
    args=parser.parse_args()
    os.chdir(REPO)
    if real_robot_block('trolley policy evaluation'):return 75
    output=args.output;output.mkdir(parents=True,exist_ok=False)
    result_file = output / ('preview_result.json' if os.environ.get('HB_PREVIEW_FIRST_FRAME') else 'policy_result.json')
    appearance=appearance_from_args(args)
    conditions=None
    if args.eval_conditions is not None:
        from humanoid_newton.rendering.eval_conditions import load_eval_conditions
        from humanoid_newton.rendering.scene_appearance import resolve_appearance
        conditions=load_eval_conditions(args.eval_conditions)
        if conditions.get('appearance'):
            if args.appearance!='normal':raise SystemExit('--appearance and an --eval-conditions appearance are exclusive')
            appearance=resolve_appearance(conditions['appearance']['preset'],conditions['appearance']['config'])
        write(output/'eval_conditions.json',conditions)
    write_appearance_record(output,appearance)
    (output/'action_chunks').mkdir()
    report=dict(policy=args.policy,seed=args.seed,status='initializing',success=None,success_rule=SUCCESS_RULE,
        task='trolley_push',levels=['L1','L3'],expert_controller_enabled=False,
        metric_note='Physical destination/stop/contact/release/standing predicates from the collection configuration; scripted stage reward also retained separately.',
        native_action_contract='SONIC token64 + measured INSPIRE left6/right6; no expert arm/contact-force/swing controller')
    if conditions is not None:
        report['eval_conditions']=dict(name=conditions.get('name'),category=conditions.get('category'),source=conditions['source'],
            blocks=sorted(k for k in ('appearance','display','image') if conditions.get(k)))
    env=policy=cameras=writer=recorder=None
    records=[];chunks=[];trace=(output/'policy_trace.jsonl').open('x')
    started=time.monotonic();state={'k':-1,'action':None,'query':0,'chunk_start':0,'sent':0}
    metrics={'hands_pushed':False,'closed_seen':False,'released_at_box':False}
    # Executed rows per policy frame (the SONIC token sent, the measured DFX6), for the interface's past_actions:
    # FLASH and ODE condition on them; sending zeros made every query look like frame 0.
    hist={'token':{},'dfx':{}};HISTORY_ROWS=40
    try:
        task_config=json.loads(args.task_config.read_text())
        policy=PolicyClient(output,policy=args.policy,task=task_config['instruction'],device=args.policy_device)
        def forbidden(*a, **k):
            raise RuntimeError('Hybrid motor API forbidden in policy evaluation')
        for name in ('set_arm_contact_force','set_arm_policy_blend','set_empty_wrist_reference','set_swing_clearance','set_stance_reference','set_stance_support_wrenches'):
            if hasattr(RobotManager,name): setattr(RobotManager,name,forbidden)
        env=SonicTrolleyTask(task_config,dict(name='hf_policy',out_dir=str(output/'native'),
            output_dir=str(output/'native'),sonic_startup_timeout_s=600.,arm_control='sonic',cuda_graph=True))
        env.reset(args.seed,['L1','L3'])
        robot,scene=env.robot,env.scene
        write(output/'resolved_task_config.json',env.config)
        write(output/'randomization.json',env.episode)
        # Reset is identical to collection. Once the policy starts its native
        # outputs own the robot; expert-only auxiliary efforts are disabled.
        robot.arm_override=None;robot.stance_override=None;robot.swing_clearance=None
        robot.command(mode=0,upper_body=None)
        from gear_sonic.utils.teleop.zmq.zmq_planner_sender import pack_pose_message, build_command_message
        def send_token(token,enter=False):
            packet=pack_pose_message(dict(token_state=np.asarray(token,np.float32).reshape(1,-1),
                frame_index=np.array([state['sent']],np.int64)),topic='pose',version=4)
            state['sent']+=1
            if enter:robot._send(build_command_message(start=True,stop=False,planner=False))
            with robot.lock:robot._packet,robot._packet_new=packet,True
        debug=robot.latest_debug()
        if debug is None or np.asarray(debug.get('token_state',[])).size != 64:
            raise RuntimeError('SONIC has no token_state after canonical reset')
        token0=np.asarray(debug['token_state'],np.float32).ravel()
        send_token(token0,enter=True)
        live_metadata=appearance_metadata(scene.metadata(),appearance)
        if conditions is not None and conditions.get('display'):
            live_metadata=dict(live_metadata,display_conditions=conditions['display'])
        visible=os.environ.get('CUDA_VISIBLE_DEVICES')
        if args.render_gpu is not None:os.environ['CUDA_VISIBLE_DEVICES']=args.render_gpu
        try:
            cameras=LiveCameraProcess(output/'live_cameras',dict(metadata=live_metadata,
                first=dict(body_q=scene.body_q()),steps_per_frame=1))
        finally:
            if visible is None:os.environ.pop('CUDA_VISIBLE_DEVICES',None)
            else:os.environ['CUDA_VISIBLE_DEVICES']=visible
        writer=VideoWriter(output/'policy_cameras.mp4',(1280,480),30)
        recorder=EpisodeRecorder(output/'episode',task_id='trolley_push',config_name='hf_policy',seed=args.seed,levels=['L1','L3'])
        recorder.begin(env)
        start_frame=0
        env._frame_index, env._next_frame_step = -1,0
        env.stage='policy'
        def query(k,frame):
            # The first frame may compile the GPU driver's ray-tracing pipelines.
            images=cameras.render_checked(dict(index=k,body_q=scene.body_q()), report, timeout_s=900. if k==0 else 300.)
            if conditions is not None and conditions.get('image'):
                from humanoid_newton.rendering.image_conditions import apply_image_conditions
                images={v:apply_image_conditions(img,conditions['image'],seed=args.seed,frame=k,view=v) for v,img in images.items()}
            combined=np.concatenate([images[v] for v in ('ego_view','chest')],axis=1)
            # Repeat each held observation for its 16/30 s interval in the video.
            for _ in range(16):writer.write(combined)
            measured=robot.hand_state();obs=robot.obs
            proprio=state44(obs['body_q'],measured['left'],measured['right'],obs['floating_base_pose'][3:7])
            past=np.zeros((HISTORY_ROWS,76),np.float32);valid=np.zeros(HISTORY_ROWS,np.float32)
            for row,f in enumerate(range(k-HISTORY_ROWS,k)):
                if f in hist['token'] and f in hist['dfx']:
                    past[row]=np.r_[hist['token'][f],hist['dfx'][f]];valid[row]=1.
            meta,out=policy.predict(frame=k,history_frame=k,current=images,history=images,state=proprio,
                past_actions=past,history_valid=valid,seed=args.seed*100000+k)
            action=out['action'][:min(16,int(meta['execution_steps']))]
            if action.shape!=(16,76) or not np.isfinite(action).all():raise ValueError(f'Unexpected action {action.shape}')
            np.savez_compressed(output/'action_chunks'/f'{k:06d}.npz',action=action,state=proprio,frame=k)
            if k==0:
                from PIL import Image
                Image.fromarray(combined).save(output/'first_policy_view.png')
            chunks.append(action.copy());records.append(dict(frame=k,state=proprio.copy()))
            state.update(action=action,chunk_start=k,query=k+16)
            trace.write(json.dumps(dict(frame=k,sim_time_s=scene.sim_time_s,policy=meta),default=to_jsonable)+'\n');trace.flush()
        def on_frame(frame):
            k=frame['frame_index']-start_frame
            state['k']=k
            if k>=0:
                m=robot.hand_state();hist['dfx'][k]=np.r_[m['left'],m['right']].astype(np.float32)
            if k>=0 and k==state['query']:query(k,frame)
        env.on_frame.append(on_frame)
        # Preserve runtime/trace evidence; infrastructure errors never become failures.
        report['status']='running'
        write(result_file,report)
        while True:
            k=max(0,state['k'])
            if state['action'] is not None:
                row=state['action'][min(15,max(0,k-state['chunk_start']))]
                hist['token'][k]=np.asarray(row[:64],np.float32)
                send_token(row[:64]);robot.set_hands(left=np.clip(row[64:70],0,1),right=np.clip(row[70:76],0,1))
            else:send_token(token0)
            try:env.control_period(1)
            except ExpertFailure as error:
                report.update(status='completed',success=False,stop_reason=str(error));break
            except EpisodeTimeout as error:
                report.update(status='completed',success=False,stop_reason=str(error));break
            q=env.quality_summary();cfg=env.config['success']
            force=(env.contact_impulses or {}).get('mean_force_n',{})
            hand_groups=[f'{s}_{p}' for s in ('left','right') for p in ('thumb','index','middle','ring','pinky','palm')]
            both_contact=all(any(force.get(f'{s}_{p}',0)>0 for p in ('thumb','index','middle','ring','pinky','palm')) for s in ('left','right'))
            metrics['hands_pushed'] |= bool(both_contact and q['trolley_forward_speed_mps']>0)
            cmd=robot.hand_cmd()
            metrics['closed_seen'] |= bool(all(np.any(np.asarray(cmd[s])[:5]<1.) for s in ('left','right')))
            destination=abs(q['alignment_error_m'])<=cfg['distance_tolerance_m']
            stopped=q['trolley_speed_mps']<=cfg['stopped_speed_mps']
            measured_open=all(np.max(np.abs(np.asarray(robot.hand_q_rad()[s])[1:]))<=OPEN_TOLERANCE_RAD for s in ('left','right'))
            contact_free=all(key in force and np.isfinite(force[key]) and force[key]==0 for key in hand_groups)
            metrics['released_at_box'] |= bool(metrics['hands_pushed'] and metrics['closed_seen'] and destination and stopped and measured_open and contact_free)
            checks=dict(alongside_box=destination,reference_clear=not q['alignment_reference_contact'],
                straight=q['lateral_displacement_m']<=cfg['lateral_tolerance_m'],stopped=stopped,
                released_at_box=metrics['released_at_box'] and measured_open and contact_free,
                active_hands_pushed=metrics['hands_pushed'],hands_only=not q['nonhand_robot_contact'],
                props_unmoved=all(v==0 for v in q['prop_displacement_m'].values()) and all(v<=np.finfo(np.float32).eps for v in q['prop_rotation_rad'].values()),
                standing=bool(env.reward.standing()))
            report['physical_checks']=checks
            if state['k'] % 150 == 0: print('POLICY_PROGRESS',state['k'],scene.sim_time_s,q['forward_displacement_m'],flush=True)
            # the release predicate no longer gates success; it is still recorded.
            if all(v for name,v in checks.items() if name not in OPTIONAL_CHECKS):report.update(status='completed',success=True,stop_reason='success');break
    except PreviewStop:
        report.update(status='preview', success=None)
    except BaseException as error:
        report.update(status='infrastructure_error',success=None,error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
        print(report['traceback'],flush=True)
    finally:
        gc.enable()
        if env is not None and env.scene is not None and env._initial is not None:
            report.update(quality=env.quality_summary(),scripted_reward=bool(env.run_reward()),
                scripted_reward_detail=env.reward.summary(),sim_time_s=env.scene.sim_time_s,notices=env.notices)
        report.update(wall_s={'total':time.monotonic()-started},queries=len(chunks),measurement_flags=metrics)
        write(result_file,report)
        if recorder is not None:
            try:recorder.finish(report)
            except Exception as error:
                recorder.detach()
                report.update(status='infrastructure_error',success=None,finalization_error=str(error))
        for obj in (writer,cameras,env,policy):
            if obj is not None:
                try:obj.close()
                except Exception as error:report.setdefault('cleanup_errors',[]).append(str(error))
        trace.close()
        if chunks:np.savez_compressed(output/'policy_arrays.npz',chunks=np.stack(chunks),query_frames=[r['frame'] for r in records],states=np.stack([r['state'] for r in records]))
        write(result_file,report)
        print(json.dumps(report,default=to_jsonable),flush=True)
    return 0 if report['status'] in ('completed', 'preview') else 1


if __name__=='__main__':
    bootstrap()
    raise SystemExit(main())
