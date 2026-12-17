"""Record and audit the registered trolley expert; no task control lives here."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import shutil
import yaml

import numpy as np
from scipy.spatial.transform import Rotation

from humanoid_newton.cli.hb import real_robot_block
from humanoid_newton.collect.recorder import EpisodeRecorder, to_jsonable
from humanoid_newton.collect.rollouts import append_rollout
from humanoid_newton.env.registry import load_task_config
from humanoid_newton.env.task_env import ExpertFailure
from humanoid_newton.runtime.project_catalog import asset_metadata, asset_file, load_project_task
from humanoid_newton.tasks.trolley_push import trolley_push


class TrolleyPrototype(trolley_push):
    def on_period(self):
        super().on_period()
        if self._initial is None:
            return
        snapshot = asdict(self.contacts)
        labels = self.scene.labels
        selected = [i for i,p in enumerate(snapshot['pairs']) if any(
            b >= 0 and ('/objects/trolley/' in labels[b] or labels[b].endswith('_ankle_roll_link'))
            for b in (p['body_a'],p['body_b']))]
        snapshot['source_count'] = len(snapshot['pairs'])
        for key,value in list(snapshot.items()):
            if isinstance(value,(list,tuple)):
                snapshot[key] = [value[i] for i in selected]
        if not hasattr(self,'control_samples'):
            self.control_samples = []
        self.control_samples.append(dict(sim_time_s=self.scene.sim_time_s,stage=self.stage,
            planner_mode=self.robot.held_command()['mode'],
            contact_impulses=self.contact_impulses,
            body_q=self.scene.body_q().tolist(),contacts=snapshot))


    def frame_state(self):
        result = super().frame_state()
        result['contacts'] = asdict(self.contacts)
        if self._initial is not None:
            result['trolley_quality'] = self.quality_summary()
        result['trolley_control'] = dict(
            docking=getattr(self.trolley_motion,'docking_evidence',None),
            object_hand_interaction_active=getattr(self.trolley_motion,'object_hand_interaction_active',False),
            bias_frozen=getattr(self.trolley_motion,'bias_frozen',False),
            velocity_push_active=getattr(self.trolley_motion,'velocity_push_active',False),
            push_force_reference_n=getattr(self.trolley_motion,'push_force_reference',None),
            release=getattr(self.trolley_motion,'release_evidence',None))
        result['trolley_control']['steering'] = getattr(self.trolley_motion,'steering_evidence',None)
        result['trolley_control']['pose_guidance'] = getattr(self.trolley_motion,'pose_guidance_evidence',None)
        return result



def snapshot_sources(output, config):
    (output/'task_config.yaml').write_text(yaml.safe_dump(config,sort_keys=False))
    for source in (Path(__file__),Path(__file__).with_name('trolley_push_motion.py'),
                   Path('src/humanoid_newton/expert/trolley.py'),
                   Path('src/humanoid_newton/expert/trolley_arms.py'),
                   Path('src/humanoid_newton/expert/hand_frames.py'),
                   Path('src/humanoid_newton/expert/locomotion.py'),
                   Path('src/humanoid_newton/env/robot.py'),
                   Path('src/humanoid_newton/tasks/trolley_push.py')):
        shutil.copyfile(source,output/source.name)
    shutil.copyfile(asset_file('model:sonic:v1.1','deployment_parameters'),output/'policy_parameters.hpp')
    (output/'sonic_policy_manifest.json').write_text(json.dumps(
        asset_metadata('model:sonic:v1.1'),indent=2)+'\n')
    (output/'robot_manifest.json').write_text(json.dumps(asset_metadata('robot:g1'),indent=2)+'\n')
    shutil.copyfile(asset_file('robot:g1','inspire_controller_mjcf'),output/'robot_source.xml')
    trolley_config = next(item for item in config['layout']['add_instances']
                          if item['name'] == 'trolley')
    trolley_asset = asset_metadata(trolley_config['asset_id'])
    (output/'asset_manifest.json').write_text(json.dumps(trolley_asset,indent=2)+'\n')
    trolley_source = asset_file(trolley_config['asset_id'],'newton_usd')
    shutil.copyfile(trolley_source,output/('trolley_source'+trolley_source.suffix))
    reference_name = config['expert'].get('alignment_reference')
    if reference_name:
        from humanoid_newton.assets.dependencies import inspect_dependencies
        from humanoid_newton.runtime.project_catalog import REPO_ROOT
        reference = next(item for item in config['layout']['add_fixed_objects']
                         if item['name']==reference_name)
        dependencies = inspect_dependencies((asset_file(reference['asset_id'],'newton_usd'),),
                                            repo_root=REPO_ROOT)
        if not dependencies.complete:
            raise ValueError('Alignment-reference dependency inspection is incomplete')
        reference_sources = dict(
            instance=reference,asset=asset_metadata(reference['asset_id']),
            files=[dict(source=row.path,sha256=hashlib.sha256((REPO_ROOT/row.path).read_bytes()).hexdigest())
                   for row in dependencies.files])
        (output/'alignment_reference_sources.json').write_text(json.dumps(reference_sources,indent=2)+'\n')
    for key in ('builder','scan_fit'):
        if key in trolley_asset['files']:
            source = asset_file(trolley_config['asset_id'],key)
            shutil.copyfile(source,output/source.name)
    for relative in ('engine/contact_impulses.py','engine/manager.py','env/scene.py',
                     'engine/swing_clearance.py','env/task_env.py','runtime/project_scene.py'):
        source = Path('src/humanoid_newton')/relative
        destination = output/'backend_sources'/relative
        destination.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(source,destination)
    profile,_ = load_project_task(config['physics_profile'])
    (output/'physics_profile.json').write_text(json.dumps(profile,indent=2)+'\n')
    return profile


def snapshot_native_geometry(env, output, profile):
    import newton
    model = env.scene.model
    body_ids = model.shape_body.numpy()
    flags = model.shape_flags.numpy()
    transforms,scales = model.shape_transform.numpy(),model.shape_scale.numpy()
    kinds = model.shape_type.numpy()
    margins,gaps = model.shape_margin.numpy(),model.shape_gap.numpy()
    (output/'native_model_shapes.json').write_text(json.dumps([
        dict(shape=i,label=str(label),body=int(body_ids[i]),kind=int(kinds[i]),
             transform=transforms[i].tolist(),scale=scales[i].tolist(),
             margin_m=float(margins[i]),detection_gap_m=float(gaps[i]))
        for i,label in enumerate(model.shape_label)],indent=2)+'\n')
    geometry = []
    for i,body in enumerate(body_ids):
        if body < 0 or not flags[i]&int(newton.ShapeFlags.COLLIDE_SHAPES):
            continue
        label = env.scene.labels[int(body)]
        if not any(f'/g1/{s}_hand_' in label for s in ('left','right')) and not label.endswith('/objects/trolley/Frame'):
            continue
        source = model.shape_source[i]
        vertices = getattr(source,'vertices',None) if source is not None else None
        primitive = None
        if kinds[i] == newton.GeoType.CYLINDER:
            radius,half_height = map(float,scales[i,:2])
            angles = np.arange(128)*2.*np.pi/128
            circle = radius*np.c_[np.cos(angles),np.sin(angles)]
            points = np.vstack([np.c_[circle,np.full(128,z)] for z in (-half_height,half_height)])
            primitive = dict(kind='analytic_cylinder',radius_m=radius,half_height_m=half_height,
                transform_body=transforms[i].tolist(),display_proxy_sections=128,
                maximum_radial_proxy_error_m=radius*(1.-np.cos(np.pi/128)))
        elif kinds[i] == newton.GeoType.BOX:
            points = np.array([[x,y,z] for x in (-scales[i,0],scales[i,0])
                               for y in (-scales[i,1],scales[i,1])
                               for z in (-scales[i,2],scales[i,2])])
            primitive = dict(kind='analytic_box',half_extents_m=scales[i].tolist(),
                             transform_body=transforms[i].tolist())
        elif vertices is None:
            raise RuntimeError('Contact geometry audit requires the registered native mesh shapes')
        else:
            points = np.asarray(vertices)*scales[i]
        points = Rotation.from_quat(transforms[i,3:]).apply(points)+transforms[i,:3]
        geometry.append(dict(body=int(body),label=label,shape_label=str(model.shape_label[i]),
                             native_shape_type=int(kinds[i]),native_primitive=primitive,
                             native_shape_id=i,margin_m=float(margins[i]),detection_gap_m=float(gaps[i]),
                             vertices_body_m=points.tolist()))
    (output/'native_contact_geometry.json').write_text(json.dumps(geometry)+'\n')
    env.native_contact_geometry = geometry
    sensor = getattr(env.scene.manager,'_contact_impulse_runtime',None)
    if sensor is not None:
        state = env.scene.manager.get_state_0()
        solver = env.scene.manager._solver
        live = env.scene.manager.get_contacts()
        arrays = {name:getattr(state,name) for name in ('joint_q','joint_qd','body_q','body_qd')}
        arrays.update({'contacts.'+name:getattr(live,name) for name in
            ('rigid_contact_count','rigid_contact_shape0','rigid_contact_shape1',
             'rigid_contact_point0','rigid_contact_point1','rigid_contact_normal','force')})
        arrays.update({'mujoco.'+name:getattr(solver.mjw_data,name) for name in ('qpos','qvel')})
        arrays['mujoco.efc_force'] = solver.mjw_data.efc.force
        before = {name:array.numpy().copy() for name,array in arrays.items()}
        sensor.reset()
        sensor.sample(state,env.scene.dt_s/profile['physics']['num_substeps'])
        unchanged = {name:value.tobytes()==arrays[name].numpy().tobytes() for name,value in before.items()}
        sensor.reset()  # Discard this read-only diagnostic, outside an action period.
        (output/'contact_sensor_noninterference.json').write_text(json.dumps(
            dict(all_bit_identical=all(unchanged.values()),arrays=unchanged,
                 scope='One sensor-only conversion/integration; no physics step; diagnostic integrals discarded'),indent=2)+'\n')
        if not all(unchanged.values()):
            raise RuntimeError('Contact sensor modified live physics arrays')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if real_robot_block('trolley prototype'):
        return 75
    args.output.mkdir(parents=True,exist_ok=False)
    profile = snapshot_sources(args.output, load_task_config('trolley_push'))
    env = TrolleyPrototype(load_task_config('trolley_push'),
                          dict(output_dir=str(args.output), arm_control='reference_pd'))
    recorder = EpisodeRecorder(args.output/'episode', task_id='trolley_push', config_name='prototype', seed=0)
    report = dict(qualified=False)
    try:
        env.setup()
        if profile['physics'].get('contact_impulse_sensor') and getattr(
                env.scene.manager,'_contact_impulse_runtime',None) is None:
            raise RuntimeError('Configured native contact impulse sensor was not initialized')
        env.reset(0)
        snapshot_native_geometry(env, args.output, profile)
        recorder.begin(env)
        try:
            env.play_expert()
            report['expert'] = 'completed'
        except ExpertFailure as exc:
            report['expert'] = str(exc)
        except Exception as exc:
            report['expert'] = f'Runtime error: {type(exc).__name__}: {exc}'
            raise
        report.update(quality=env.quality_summary(), success=env.run_reward(), reward=env.reward.summary(),
                      ik=getattr(env.trolley_motion, 'ik_evidence', {}), closure=getattr(env.trolley_motion,'closure_evidence',{}),
                      sim_time_s=env.scene.sim_time_s)
    finally:
        if env._initial is not None:
            report.update(quality=env.quality_summary(),sim_time_s=env.scene.sim_time_s,
                          ik=getattr(env.trolley_motion,'ik_evidence',{}),closure=getattr(env.trolley_motion,'closure_evidence',{}))
        recorder.detach()
        if recorder.frames:
            recorder.finish(dict(success=report.get('success', False), stop_reason=report.get('expert', 'error')))
        env.close()
        args.output.mkdir(parents=True, exist_ok=True)
        with (args.output/'control_samples.jsonl').open('w') as stream:
            for sample in getattr(env,'control_samples',[]):
                stream.write(json.dumps(sample,default=to_jsonable)+'\n')
        (args.output/'result.json').write_text(json.dumps(report, default=to_jsonable, indent=2)+'\n')
        append_rollout('trolley_push', args.output.name, 'evaluation/runners/trolley_push_demo.py', '0 / none',
                       report.get('expert', 'runtime error'), args.output)
    print(json.dumps(report, default=to_jsonable, indent=2))


if __name__ == '__main__':
    raise SystemExit(main())
