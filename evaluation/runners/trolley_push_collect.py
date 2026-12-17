"""Collect trolley candidates with the shared loop and complete hybrid-control evidence.

seed.txt counts automatic QA passes, not visually qualified demonstrations.
Qualification remains a separate recorded-state and video review in reviews/.
All task control stays in the production TaskEnv/controller.
"""
import argparse
from copy import deepcopy
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

from humanoid_newton.cli.hb import real_robot_block
from humanoid_newton.collect.loop import load_collect_config, run, run_dir_for
from humanoid_newton.collect.recorder import to_jsonable
from humanoid_newton.env.registry import load_task_config
from humanoid_newton.runtime.project_catalog import asset_file
from trolley_push_demo import TrolleyPrototype, snapshot_native_geometry, snapshot_sources


CONTRACT = 'g1_inspire_reference_pd_swing_trolley_v1'


def write_json(path, value):
    path.write_text(json.dumps(value, default=to_jsonable, indent=2)+'\n')


class RecordedTrolley(TrolleyPrototype):
    def __init__(self, config, settings, root, profile):
        super().__init__(config, settings)
        self.collection_root, self.profile = Path(root), profile
        self._motor_stream = None
        self._instrumented = False

    def setup(self):
        result = super().setup()
        if self.profile['physics'].get('contact_impulse_sensor') and getattr(
                self.scene.manager,'_contact_impulse_runtime',None) is None:
            raise RuntimeError('Configured native contact impulse sensor was not initialized')
        if not self._instrumented:
            original = self.robot.view.write_named_controls

            def recorded_write(values):
                # Copy the exact named efforts submitted to the canonical writer.
                # No added physics/control call, filtering, clipping or array mutation.
                if self._motor_stream is not None:
                    row = dict(physics_step=self.scene.physics_step, sim_time_s=self.scene.sim_time_s,
                               stage=self.stage, named_motor_effort_nm=dict(values))
                    self._motor_stream.write(json.dumps(row, default=to_jsonable)+'\n')
                return original(values)

            self.robot.view.write_named_controls = recorded_write
            self._instrumented = True
        return result

    def reset(self, seed, levels=()):
        if real_robot_block('trolley collection reset'):
            raise RuntimeError('Hardware controller active; collection stopped before reset')
        obs = super().reset(seed, levels)
        self.control_samples = []
        self._episode_path = self.collection_root/'episodes'/str(seed)
        with (self.collection_root/'evidence/.snapshot.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            ready = self.collection_root/'evidence/.native_snapshot_complete'
            if not ready.exists():
                snapshot_native_geometry(self, self.collection_root/'evidence', self.profile)
                ready.write_text('Complete native geometry and sensor noninterference snapshot\n')
        return obs

    def on_period(self):
        super().on_period()
        if self._initial is None:
            return
        row = self.control_samples[-1]
        robot = self.robot
        with robot.bridge.low_cmd_lock:
            native = {name: {key: float(getattr(c,key)) for key in ('q','dq','tau','kp','kd')}
                      for name,c in zip(robot.names,robot.bridge.low_cmd.motor_cmd)}
        row.update(action_contract=CONTRACT, planner_command=robot.held_command(),
                   native_sonic_motor_commands=native,
                   g1_debug=robot.latest_debug(),
                   arm_reference_applied=deepcopy(robot.arm_override.last),
                   arm_contact_force_reference=deepcopy(robot.arm_override.last_forces),
                   swing_clearance_applied=deepcopy(robot.swing_clearance.last),
                   inspire_cmd=robot.hand_cmd(), inspire_state=robot.hand_state(),
                   hand_q_rad={s:v.tolist() for s,v in robot.hand_q_rad().items()},
                   trolley_control=deepcopy(self.frame_control_evidence()))

    def frame_control_evidence(self):
        motion = self.trolley_motion
        return dict(object_hand_interaction_active=getattr(motion,'object_hand_interaction_active',False),
            velocity_push_active=getattr(motion,'velocity_push_active',False),
            release=getattr(motion,'release_evidence',None))

    def frame_state(self):
        state = super().frame_state()
        state.update(action_contract=CONTRACT, planner_command=self.robot.held_command())
        return state

    def play_expert(self):
        path = self._episode_path
        timing_start = self.timing_summary()
        self._motor_stream = (path/'motor_efforts_200hz.jsonl').open('w')
        try:
            return super().play_expert()
        finally:
            self._motor_stream.close()
            self._motor_stream = None
            with (path/'control_samples.jsonl').open('w') as stream:
                for row in self.control_samples:
                    stream.write(json.dumps(row, default=to_jsonable)+'\n')
            write_json(path/'trolley_result.json', dict(qualified=False, quality=self.quality_summary(),
                release_check=self.release_check(),
                release=getattr(self.trolley_motion,'release_evidence',None),
                ik=getattr(self.trolley_motion,'ik_evidence',{}),
                closure=getattr(self.trolley_motion,'closure_evidence',{}),
                cumulative_timing_before=timing_start,cumulative_timing_after=self.timing_summary(),
                natural_motion_review='pending'))
            write_json(path/'action_contract.json', dict(id=CONTRACT,
                native_policy_action_is_complete=False,
                control_reference_file='control_samples.jsonl',
                motor_effort_file='motor_efforts_200hz.jsonl',
                source_snapshot='../../evidence',
                interpretation='Native SONIC actions are retained with their original semantics. '
                    'Arm PD/J-transpose force and swing-leg offsets additionally modify body efforts. '
                    'The 50 Hz records carry post-period references; the 200 Hz file records the exact '
                    'named motor efforts submitted before each 5 ms physics step. Neither is a direct object force.',
                training_export='Pending explicit hybrid-action export; do not train on native last_action alone.'))
            review = self.collection_root/'reviews'/str(self.episode['seed'])
            review.mkdir(parents=True,exist_ok=True)
            links = {'episode':path, 'control_samples.jsonl':path/'control_samples.jsonl',
                     'result.json':path/'trolley_result.json'}
            evidence = self.collection_root/'evidence'
            for name in ('task_config.yaml','asset_manifest.json','native_contact_geometry.json',
                         'native_model_shapes.json','physics_profile.json','trolley_source.usdc',
                         'contact_sensor_noninterference.json'):
                links[name] = evidence/name
            for name,target in links.items():
                link = review/name
                if not link.is_symlink():
                    link.symlink_to(target.resolve(),target_is_directory=target.is_dir())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-root',type=Path,default=Path('data'))
    parser.add_argument('--episodes',type=int,default=None,help='Automatic-QA candidate target, not qualification count')
    parser.add_argument('--max-attempts',type=int,default=None)
    parser.add_argument('--seed-start',type=int,default=None)
    parser.add_argument('--shard',default=None,help='Existing collection-loop I/N partition; isolate each process with hb/bwrap')
    args = parser.parse_args()
    if real_robot_block('trolley collection'):
        return 75
    config = load_collect_config('trolley_scan_small')
    task = load_task_config('trolley_push')
    root = run_dir_for('trolley_push',config['name'],args.out_root)
    evidence = root/'evidence'
    evidence.mkdir(parents=True,exist_ok=True)
    # Refuse to mix source versions when resuming; keep a new run for a code change.
    sources = [Path(p) for p in ('configs/tasks/trolley_push.yaml',
        'docs/expert_dataset_playbook.md',
        'configs/collect/trolley_scan_small.yaml','src/humanoid_newton/expert/trolley.py',
        'src/humanoid_newton/expert/trolley_arms.py','src/humanoid_newton/env/robot.py',
        'src/humanoid_newton/expert/hand_frames.py','src/humanoid_newton/expert/locomotion.py',
        'src/humanoid_newton/expert/hands.py',
        'whole_body_controller/gear_sonic/utils/mujoco_sim/unitree_sdk2py_bridge.py',
        'src/humanoid_newton/rendering/robot_cameras.py',
        'src/humanoid_newton/engine/arm_reference.py','src/humanoid_newton/engine/swing_clearance.py',
        'src/humanoid_newton/tasks/trolley_push.py','src/humanoid_newton/tasks/trolley_push_check.py',
        'assets/robots/g1/asset.json',
        'src/humanoid_newton/engine/contact_impulses.py','src/humanoid_newton/env/task_env.py',
        'src/humanoid_newton/env/scene.py',
        'src/humanoid_newton/engine/manager.py','evaluation/runners/trolley_push_demo.py',
        str(asset_file('robot:g1','inspire_controller_mjcf')),__file__)]
    hashes = {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    manifest = evidence/'collection_sources.json'
    with (evidence/'.snapshot.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if manifest.exists():
            if json.loads(manifest.read_text())!=hashes:
                raise RuntimeError('Collection sources changed: use a fresh out-root to preserve provenance')
            profile = json.loads((evidence/'physics_profile.json').read_text())
        else:
            profile = snapshot_sources(evidence,task)
            for source in sources:
                destination = evidence/'collection_sources'/source.name
                destination.parent.mkdir(exist_ok=True)
                shutil.copyfile(source,destination)
                if hashlib.sha256(destination.read_bytes()).hexdigest()!=hashes[str(source)]:
                    raise RuntimeError(f'Source changed while snapshotting: {source}')
            write_json(manifest,hashes)
    logs = root/'logs'/f'{datetime.now():%Y%m%d_%H%M%S}_{os.getpid()}'
    logs.mkdir(parents=True,exist_ok=True)
    write_json(logs/'collection_launch.json',dict(argv=sys.argv,pid=os.getpid(),
        seed_start=args.seed_start,shard=args.shard,
        environment={key:os.environ.get(key) for key in
            ('PXR_WORK_THREAD_LIMIT','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS')}))
    settings = {k:v for k,v in config.items() if k not in ('path','sha256')}
    settings.update(out_dir=str(logs),mode='collect',arm_control='reference_pd')
    if args.shard is not None:
        from humanoid_newton.collect.loop import parse_shard
        settings['shard'] = list(parse_shard(args.shard))
    env = RecordedTrolley(task,settings,root,profile)
    run('trolley_push','trolley_scan_small',episodes=args.episodes,max_attempts=args.max_attempts,
        seed_start=args.seed_start,shard=args.shard,out_root=args.out_root,env=env)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
