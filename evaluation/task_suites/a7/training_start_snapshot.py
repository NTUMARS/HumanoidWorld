from pathlib import Path
import json
import numpy as np

DATA_FIELDS = ('time','qpos','qvel','act','history','qacc_warmstart','ctrl','qfrc_applied',
               'xfrc_applied','eq_active','mocap_pos','mocap_quat','qacc','act_dot','userdata',
               'tree_asleep','sensordata')
STATE_FIELDS = ('joint_q','joint_qd','body_q','body_qd','joint_f','body_f')
CONTROL_FIELDS = ('joint_f','joint_act','joint_target_pos','joint_target_vel')

def components(view):
    manager=view.manager
    return {
        'mjw': (view.solver.mjw_data, DATA_FIELDS),
        'state0': (manager.get_state_0(), STATE_FIELDS),
        'state1': (manager.get_state_1(), STATE_FIELDS),
        'control': (manager.get_control(), CONTROL_FIELDS),
        'model': (view.solver.mjw_model, ('jnt_range',)),
    }

def save_boundary(output, view, step):
    import warp as wp
    wp.synchronize()
    arrays={}
    for group,(owner,fields) in components(view).items():
        for name in fields:
            value=getattr(owner,name,None)
            if hasattr(value,'numpy'):
                arrays[group+'__'+name]=value.numpy().copy()
    assert {'mjw__qacc_warmstart','mjw__history','mjw__time'} <= arrays.keys()
    out=Path(output)
    np.savez_compressed(out/'training_start_native.npz', **arrays)
    (out/'training_start_native.json').write_text(json.dumps(
        {'physics_step':step,'fields':sorted(arrays),'inspire_locks':getattr(view,'_inspire_locks',{}),
         'inspire_joints':getattr(view,'_inspire_lock_joints',{}),
         'owner':'B4 recorded at the fifth stable observation before the first task action'},indent=2)+'\n')

def restore_boundary(output, view, scene):
    import warp as wp
    meta=json.loads((output/'training_start_native.json').read_text())
    owners=components(view)
    with np.load(output/'training_start_native.npz',allow_pickle=False) as saved:
        if sorted(saved.files)!=meta['fields']:
            raise ValueError('Solver checkpoint fields changed')
        for key in saved.files:
            group, name=key.split('__')
            dst=getattr(owners[group][0],name)
            dst.assign(saved[key])
    view._inspire_locks=dict(meta['inspire_locks'])
    view._inspire_lock_joints=dict(meta['inspire_joints'])
    wp.synchronize()
    scene.physics_step=meta['physics_step']
    scene.sim_time_s=scene.physics_step*scene.dt_s
    scene.invalidate()
