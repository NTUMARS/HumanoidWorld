"""Explicit source-pose initialization for an expert replay diagnostic only."""
import numpy as np


def restore_initial(env,frames):
    from scipy.spatial.transform import Rotation
    q=np.asarray(frames[0]['joint_q_full'],float)
    if len(q)!=len(env.scene.host('joint_q')):raise ValueError('Source/live joint layouts differ')
    qd=np.zeros_like(env.scene.host('joint_qd'))
    starts=env.scene.model.joint_q_start.numpy();dstarts=env.scene.model.joint_qd_start.numpy()
    dt=frames[1]['sim_time_s']-frames[0]['sim_time_s']
    if abs(dt-.02)>1e-9:raise ValueError('Native50Hz source required')
    q1=np.asarray(frames[1]['joint_q_full']);q2=np.asarray(frames[2]['joint_q_full'])
    for j in range(len(starts)-1):
        s,e=int(starts[j]),int(starts[j+1]);d,f=int(dstarts[j]),int(dstarts[j+1])
        if e-s==1 and f-d==1:qd[d]=(-3*q[s]+4*q1[s]-q2[s])/(2*dt)
        elif e-s==7 and f-d==6:
            qd[d:d+3]=(-3*q[s:s+3]+4*q1[s:s+3]-q2[s:s+3])/(2*dt)
            r0=Rotation.from_quat(q[s+3:s+7]);r1=Rotation.from_quat(q1[s+3:s+7]);r2=Rotation.from_quat(q2[s+3:s+7])
            qd[d+3:f]=2*(r1*r0.inv()).as_rotvec()/dt-(r2*r0.inv()).as_rotvec()/(2*dt)
        elif e>s or f>d:raise ValueError(f'Unsupported source joint layout {(e-s,f-d)}')
    env.scene.write_joint_state(q,qd);env.robot.reseed(preserve_hands=True)
    actual=env.scene.host('joint_q')
    assert np.allclose(actual,q,atol=1e-7,rtol=1e-7)
    env.reward.reset()
    return dict(restored_positions=True,position_max_abs_error=float(np.abs(actual-q).max()),
        velocity_source='Second-order finite differences of original native50Hz frames; exact solver/SONIC hidden state was not recorded',
        estimated_velocity=True,state_changes_after_initialization=False)
